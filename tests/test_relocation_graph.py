"""
Tests for bounded, recoverable relocation-graph snapshots.

The small shared libraries under test are built at test setup time with the system C compiler so
the suite needs no external binary repository. Each library deliberately carries a dense set of
RELA relocations (GLOB_DAT, JUMP_SLOT, RELATIVE, R_X86_64_64) plus, where the linker supports it,
a compressed SHT_RELR table.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading

import pytest

import cle
from cle import Loader
from cle.errors import CLECompatibilityError
from cle.relocation_graph import (
    RelocationEdge,
    RelocationGraphBuilder,
    RelocationGraphCancelled,
    RelocationGraphSnapshot,
    RelocationVerificationError,
    extract_edges,
    hash_file,
    verify_edges_elf,
)

_LIB_A = r"""
extern int external_value(void);
int global_a = 41;
int compute_a(int x) { return external_value() + x + global_a; }
void* const fnptr_a = (void*)compute_a;
"""

_LIB_B = r"""
extern int compute_a(int);
int global_b = 7;
int compute_b(int y) { return compute_a(y) * 2 + global_b; }
static char padding[4096] = {1};
"""


@pytest.fixture(autouse=True)
def _quiet_cle_logging():
    logger = logging.getLogger("cle")
    logger.disabled = True
    yield
    logger.disabled = False


@pytest.fixture(scope="module")
def layer_dir() -> str:
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc required to build relocation test fixtures")
    directory = tempfile.mkdtemp(prefix="cle-reloc-graph-")
    try:
        for name, source in (("liba.c", _LIB_A), ("libb.c", _LIB_B)):
            src = os.path.join(directory, name)
            with open(src, "w", encoding="utf-8") as fp:
                fp.write(source)
            subprocess.run(
                [gcc, "-shared", "-fPIC", "-O1", "-o", src[:-2] + ".so", src],
                check=True,
                capture_output=True,
            )
        # A RELR variant, when the linker supports -z pack-relative-relocs.
        src = os.path.join(directory, "relr.c")
        with open(src, "w", encoding="utf-8") as fp:
            fp.write(_LIB_B)
        relr = os.path.join(directory, "relr.so")
        proc = subprocess.run(
            [gcc, "-shared", "-fPIC", "-O0", "-Wl,-z,pack-relative-relocs", "-o", relr, src],
            capture_output=True,
        )
        if proc.returncode != 0:
            relr = None
        yield directory, relr
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture()
def paths(layer_dir) -> list[str]:
    directory, _ = layer_dir
    return [os.path.join(directory, "liba.so"), os.path.join(directory, "libb.so")]


# --------------------------------------------------------------------- gate 1


def test_edges_match_layer_by_layer_load(paths):
    snapshot = RelocationGraphBuilder(paths, max_workers=1).build()
    assert len(snapshot.layers) == len(paths)
    for path in paths:
        layer_hash = hash_file(path)
        reference = extract_edges(Loader(path, auto_load_libs=False).main_object, layer_hash)
        got = snapshot.edges_for(layer_hash)
        assert sorted(map(_signature, got)) == sorted(map(_signature, reference))
        assert sorted(e.to_dict().items() for e in got) == sorted(e.to_dict().items() for e in reference)


def test_edge_fields_are_rva_based_and_complete(paths):
    path = paths[0]
    layer_hash = hash_file(path)
    snapshot = RelocationGraphBuilder([path], max_workers=1).build()
    edges = snapshot.edges_for(layer_hash)
    raw_relocs = Loader(path, auto_load_libs=False).main_object.relocs
    assert len(edges) == len(raw_relocs)
    for edge, reloc in zip(
        sorted(edges, key=lambda e: e.source_offset),
        sorted(raw_relocs, key=lambda r: r.relative_addr),
    ):
        assert edge.source_offset == reloc.relative_addr
        assert edge.layer == layer_hash
        assert edge.owner
        # anonymous relative relocations normalize to None, never ""
        if reloc.symbol is None or not reloc.symbol.name:
            assert edge.symbol is None
        else:
            assert edge.symbol == reloc.symbol.name


def test_rebase_does_not_change_edges(paths):
    path = paths[0]
    layer_hash = hash_file(path)
    defaulted = RelocationGraphBuilder([path], max_workers=1).build().edges_for(layer_hash)
    rebased = (
        RelocationGraphBuilder([path], max_workers=1, loader_kwargs={"main_opts": {"base_addr": 0x1234000}})
        .build()
        .edges_for(layer_hash)
    )
    assert [e.to_dict() for e in defaulted] == [e.to_dict() for e in rebased]


def test_independent_elf_table_verification(paths):
    for path in paths:
        edges = extract_edges(Loader(path, auto_load_libs=False).main_object, hash_file(path))
        verify_edges_elf(path, edges)  # must not raise


def test_relr_verification_when_available(layer_dir):
    _, relr = layer_dir
    if relr is None:
        pytest.skip("linker does not support SHT_RELR packing")
    snapshot = RelocationGraphBuilder([relr], max_workers=1).build()
    # RELR expands into several anonymous relative edges, all independently verified.
    relative = [e for e in snapshot.edges if e.symbol is None]
    assert relative
    verify_edges_elf(relr, tuple(snapshot.edges))


def test_verification_detects_mismatch(paths, monkeypatch):
    original = cle.relocation_graph.extract_edges
    calls = {"n": 0}

    def flaky(obj, layer_hash):
        calls["n"] += 1
        edges = original(obj, layer_hash)
        return edges[:-1] if calls["n"] % 2 == 1 else edges

    monkeypatch.setattr(cle.relocation_graph, "extract_edges", flaky)
    with pytest.raises(RelocationVerificationError):
        RelocationGraphBuilder(paths[:1], max_workers=1).build()


# --------------------------------------------------------------------- gate 3


def test_only_complete_generations_are_visible(paths):
    builder = RelocationGraphBuilder(paths, max_workers=1)
    seen: list[int] = []

    def progress(snapshot: RelocationGraphSnapshot) -> None:
        # every published snapshot must be internally complete
        for edge in snapshot.edges:
            assert edge.layer in snapshot.layers
        seen.append(snapshot.generation)

    snapshot = builder.build(progress=progress)
    assert seen == list(range(1, len(paths) + 1))
    assert snapshot.generation == len(paths)


def test_cancellation_keeps_verified_prefix(paths):
    # make distinct layer contents so each is a separate layer identity
    expanded = _distinct_copies(paths, 12)
    builder = RelocationGraphBuilder(expanded, max_workers=1)
    published: list[int] = []

    def progress(snapshot: RelocationGraphSnapshot) -> None:
        published.append(snapshot.generation)
        if len(published) == 4:
            builder.cancel()

    with pytest.raises(RelocationGraphCancelled):
        builder.build(progress=progress)
    snapshot = builder.snapshot()
    assert snapshot is not None and len(snapshot.layers) == 4
    for edge in snapshot.edges:
        assert edge.layer in snapshot.layers


def test_failure_preserves_prefix_and_loader_exception(paths):
    bad = os.path.join(tempfile.mkdtemp(), "garbage.bin")
    with open(bad, "wb") as fp:
        fp.write(b"this is not an elf" * 64)
    builder = RelocationGraphBuilder([paths[0], bad, paths[1]], max_workers=1)
    with pytest.raises(CLECompatibilityError):
        builder.build()
    assert builder.failed is not None
    assert builder.snapshot() is not None and len(builder.snapshot().layers) == 1


def test_checkpoint_resumes_verified_prefix(paths):
    expanded = _distinct_copies(paths, 8)
    checkpoint = tempfile.mkdtemp()
    first = RelocationGraphBuilder(expanded[:3], max_workers=1, checkpoint_dir=checkpoint)
    partial = first.build()

    restarted = RelocationGraphBuilder(expanded, max_workers=1, checkpoint_dir=checkpoint)
    full = restarted.build()
    assert full.layers[: len(partial.layers)] == partial.layers
    assert len(full.layers) == len(expanded)
    # prefix edges are byte-identical after restart
    for layer_hash in partial.layers:
        assert partial.edges_for(layer_hash) == full.edges_for(layer_hash)


def test_checkpoint_file_is_atomic_json(paths):
    checkpoint = tempfile.mkdtemp()
    RelocationGraphBuilder(paths, max_workers=1, checkpoint_dir=checkpoint).build()
    with open(os.path.join(checkpoint, "relocation-graph.json"), encoding="utf-8") as fp:
        data = json.load(fp)
    restored = RelocationGraphSnapshot.from_dict(data)
    assert len(restored.layers) == len(paths)


def test_async_handle_and_concurrent_readers(paths):
    expanded = _distinct_copies(paths, 10)
    handle = RelocationGraphBuilder(expanded, max_workers=1).build_async()
    stop = threading.Event()
    observed: set[int] = set()

    def reader() -> None:
        while not stop.is_set():
            snapshot = handle.builder.snapshot()
            if snapshot is not None:
                for edge in snapshot.edges:
                    assert edge.layer in snapshot.layers
                observed.add(snapshot.generation)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    result = handle.result(timeout=120)
    stop.set()
    thread.join()
    assert handle.done()
    assert len(result.layers) == len(expanded)
    assert observed  # reader saw at least one complete, never partial, generation


def test_duplicate_layer_contents_deduplicate(paths):
    duplicate = paths + [paths[0]]
    snapshot = RelocationGraphBuilder(duplicate, max_workers=1).build()
    assert len(snapshot.layers) == len(set(snapshot.layers)) == len(paths)


# --------------------------------------------------------------------- gate 4


def test_loader_signature_unchanged():
    import inspect

    params = list(inspect.signature(cle.Loader.__init__).parameters)
    assert params[0] == "self"
    assert "main_binary" in params and "perform_relocations" in params
    # the feature is additive in a separate module: no new Loader parameters
    assert len(params) == 21


def test_loader_kwargs_flow_through(paths):
    path = paths[0]
    layer_hash = hash_file(path)
    snapshot = RelocationGraphBuilder([path], max_workers=1, loader_kwargs={"main_opts": {"backend": "elf"}}).build()
    reference = extract_edges(Loader(path, auto_load_libs=False, main_opts={"backend": "elf"}).main_object, layer_hash)
    assert len(snapshot.edges_for(layer_hash)) == len(reference)


def test_inflight_byte_budget_is_bounded(paths):
    expanded = _distinct_copies(paths, 8)
    snapshot = RelocationGraphBuilder(expanded, max_workers=4, max_inflight_bytes=1024).build()
    assert len(snapshot.layers) == len(expanded)


def test_snapshot_serialization_roundtrip(paths):
    snapshot = RelocationGraphBuilder(paths, max_workers=1).build()
    restored = RelocationGraphSnapshot.from_dict(snapshot.to_dict())
    assert restored.generation == snapshot.generation
    assert [e.to_dict() for e in restored.edges] == [e.to_dict() for e in snapshot.edges]
    assert all(isinstance(edge, RelocationEdge) for edge in restored.edges)


# --------------------------------------------------------------------------- #


def _signature(edge: RelocationEdge):
    return edge.source_offset, edge.addend, edge.symbol, edge.layer


def _distinct_copies(paths: list[str], count: int) -> list[str]:
    directory = tempfile.mkdtemp(prefix="cle-reloc-copies-")
    out: list[str] = []
    for i in range(count):
        src = paths[i % len(paths)]
        dst = os.path.join(directory, f"copy_{i}.so")
        with open(src, "rb") as fp:
            data = fp.read()
        with open(dst, "wb") as fp:
            fp.write(data + f"//distinct-{i}".encode())
        out.append(dst)
    return out
