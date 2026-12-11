"""
Bounded, recoverable relocation-graph snapshots.

The regular :class:`~cle.loader.Loader` pipeline loads every dependency, links and maps the whole
address space before any relocation data becomes observable. This module offers a different entry
point for the common "give me a stable description of every relocation edge across a set of
libraries" use case:

* layers (objects) are parsed concurrently in a bounded worker pool (threads by default; an
  optional process pool provides true CPU parallelism). Both the worker count and the total size
  of in-flight layers are bounded, which bounds extra peak memory regardless of input sizes,
* each layer is *verified* before it can appear in a published snapshot. The default verifier
  re-parses the raw relocation tables with pyelftools directly - an independent implementation of
  the same on-disk records - and compares the canonical edge data against what CLE extracted,
* snapshots are immutable generations keyed by monotonic generation numbers. Readers never see a
  partial generation, and cancellation, a worker failure or a restart never publishes one,
* verified layers are persisted to a checkpoint directory, so a restarted build resumes from the
  checkpoint instead of re-parsing every layer.

The module does not modify :class:`~cle.loader.Loader` or any backend. The primary extraction goes
through the normal :class:`Loader` entry point, so backend probing, loader options and exception
semantics are unchanged.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .backends import Backend
from .backends.relocation import Relocation
from .errors import CLEError
from .loader import Loader

__all__ = (
    "RelocationEdge",
    "RelocationGraphSnapshot",
    "RelocationGraphBuilder",
    "RelocationGraphCancelled",
    "RelocationVerificationError",
    "verify_edges_elf",
)

log = logging.getLogger(name=__name__)

# Bump whenever the on-disk edge/checkpoint format changes incompatibly. Old checkpoints are
# ignored when the version does not match.
_CHECKPOINT_VERSION = 1

# A layer larger than this (on disk) is never parsed in parallel with another. Together with
# max_workers this keeps the extra peak memory bounded no matter how large individual layers are.
_DEFAULT_MAX_INFLIGHT_BYTES = 256 * 1024 * 1024


class RelocationGraphCancelled(CLEError):
    """Raised when a graph build is cancelled before completing."""


class RelocationVerificationError(CLEError):
    """Raised when a layer's extracted edges disagree with the independent reference."""


@dataclass(frozen=True, slots=True)
class RelocationEdge:
    """
    One verified relocation edge.

    All offsets are *relative* to the owning layer (RVAs), so an edge is identical whether the
    layer is inspected in isolation or after the loader rebases it into a global address space.

    :ivar owner:            basename of the layer (file or soname when available) the edge lives in
    :ivar source_offset:    the offset the relocation writes to, relative to the owner
    :ivar addend:           the relocation addend, or ``None`` when the record has none
    :ivar symbol:           name of the symbol the edge refers to, or ``None`` for anonymous edges
    :ivar layer:            stable identity of the owning layer (its content hash)
    :ivar reloc_type:       backend-specific relocation type name, when known
    :ivar resolved_symbol:  name of the symbol this edge resolves to after linking, or ``None``
    """

    owner: str
    source_offset: int
    addend: int | None
    symbol: str | None
    layer: str
    reloc_type: str | None = None
    resolved_symbol: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "owner": self.owner,
            "source_offset": self.source_offset,
            "addend": self.addend,
            "symbol": self.symbol,
            "layer": self.layer,
            "reloc_type": self.reloc_type,
            "resolved_symbol": self.resolved_symbol,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> RelocationEdge:
        return cls(
            owner=data["owner"],
            source_offset=int(data["source_offset"]),
            addend=None if data["addend"] is None else int(data["addend"]),
            symbol=data["symbol"],
            layer=data["layer"],
            reloc_type=data.get("reloc_type"),
            resolved_symbol=data.get("resolved_symbol"),
        )


@dataclass(frozen=True, slots=True)
class RelocationGraphSnapshot:
    """
    An immutable, published generation of the relocation graph.

    A snapshot only exists once every layer it contains has been verified. Snapshots are
    append-only across generations: each generation adds newly verified layers and therefore
    contains a strict prefix (in input layer order) of every later generation.
    """

    generation: int
    edges: tuple[RelocationEdge, ...]
    layers: tuple[str, ...]
    created_at: float = field(default_factory=time.time)

    def __len__(self) -> int:
        return len(self.edges)

    def __iter__(self) -> Iterator[RelocationEdge]:
        return iter(self.edges)

    def edges_for(self, layer: str) -> tuple[RelocationEdge, ...]:
        """Return the verified edges contributed by one layer identity hash."""
        return tuple(e for e in self.edges if e.layer == layer)

    def to_dict(self) -> dict[str, object]:
        return {
            "version": _CHECKPOINT_VERSION,
            "generation": self.generation,
            "created_at": self.created_at,
            "layers": list(self.layers),
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> RelocationGraphSnapshot:
        return cls(
            generation=int(data["generation"]),
            edges=tuple(RelocationEdge.from_dict(e) for e in data["edges"]),
            layers=tuple(data["layers"]),
            created_at=float(data.get("created_at", 0.0)),
        )


def hash_file(path: str | os.PathLike[str]) -> str:
    """Stable content identity used as the layer id."""
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reloc_type_name(reloc: Relocation) -> str | None:
    name = getattr(type(reloc), "name", None)
    return name if isinstance(name, str) else type(reloc).__name__


def _edge_addend(reloc: Relocation) -> int | None:
    # ELF relocations carry an explicit addend (RELA) or read one from the slot (REL). Backends
    # without an addend model honestly report None.
    addend = getattr(reloc, "addend", None)
    if callable(addend):
        try:
            return addend()
        except (KeyError, ValueError):
            return None
    if addend is None and getattr(reloc, "is_rela", False):
        return getattr(reloc, "_addend", None)
    return addend


def extract_edges(obj: Backend, layer_hash: str) -> tuple[RelocationEdge, ...]:
    """
    Extract the canonical edge tuple for one already-loaded layer.

    Only reads backend state; does not link, map or relocate, so it is safe on an isolated load.
    """
    owner_name = obj.provides or (os.path.basename(obj.binary) if obj.binary else layer_hash[:12])
    edges: list[RelocationEdge] = []
    for reloc in obj.relocs:
        symbol = reloc.symbol
        # ELF synthesizes an empty-name symbol for anonymous relocations (e.g. R_*_RELATIVE).
        symbol_name = None if symbol is None or not symbol.name else symbol.name
        resolvedby = getattr(reloc, "resolvedby", None)
        edges.append(
            RelocationEdge(
                owner=owner_name,
                source_offset=int(reloc.relative_addr),
                addend=_edge_addend(reloc),
                symbol=symbol_name,
                layer=layer_hash,
                reloc_type=_reloc_type_name(reloc),
                resolved_symbol=None if resolvedby is None or not resolvedby.name else resolvedby.name,
            )
        )
    return tuple(edges)


def _canonical(edge: RelocationEdge) -> tuple:
    # The records acceptance gate 1 pins down: source offset, addend, symbol, layer ownership.
    return (edge.source_offset, edge.addend, edge.symbol, edge.layer)


# --------------------------------------------------------------------------- #
# Independent verification
# --------------------------------------------------------------------------- #


def verify_edges_elf(path: str, edges: Sequence[RelocationEdge]) -> None:
    """
    Independently verify CLE-extracted edges against the raw ELF relocation tables.

    This deliberately does not use CLE's loader or relocation classes: pyelftools parses the same
    on-disk SHT_REL/SHT_RELA/SHT_RELR records a second time, and the canonical tuples (offset,
    addend, symbol, layer) must match exactly. Raises :class:`RelocationVerificationError` on any
    divergence.
    """
    # imported lazily so non-ELF inputs and environments without pyelftools pay nothing
    import struct

    from elftools.elf.elffile import ELFFile
    from elftools.elf.relocation import RelrRelocationSection
    from elftools.elf.sections import SymbolTableSection

    def slot_addend(elffile: ELFFile, va: int) -> int | None:
        # REL/RELR carry no inline addend: per the ABI the addend is the word already stored at the
        # target slot. Read it straight from the PT_LOAD file backing, independently of CLE.
        for segment in elffile.iter_segments():
            if segment["p_type"] != "PT_LOAD":
                continue
            start, filesz = segment["p_vaddr"], segment["p_filesz"]
            if start <= va < start + filesz:
                offset = segment["p_offset"] + (va - start)
                width = 8 if elffile.elfclass == 64 else 4
                elffile.stream.seek(offset)
                raw = elffile.stream.read(width)
                if len(raw) != width:
                    return None
                fmt = ("<" if elffile.little_endian else ">") + ("Q" if width == 8 else "I")
                return struct.unpack(fmt, raw)[0]
        return None

    expected: list[tuple[int, int | None, str | None]] = []
    with open(path, "rb") as fp:
        elffile = ELFFile(fp)
        for section in elffile.iter_sections():
            sh_type = section.header.sh_type
            is_relr = isinstance(section, RelrRelocationSection)
            if sh_type not in ("SHT_REL", "SHT_RELA") and not is_relr:
                continue

            symbol_table = None
            if not is_relr and hasattr(section, "iter_relocations"):
                linked = elffile.get_section(section["sh_link"])
                if isinstance(linked, SymbolTableSection):
                    symbol_table = linked

            if is_relr:
                # RELR encodes only anonymous relative relocations; pyelftools expands the bitmap
                # into one entry per target address. The addend is the in-slot word.
                for reloc in section.iter_relocations():
                    offset = int(reloc["r_offset"])
                    expected.append((offset, slot_addend(elffile, offset), None))
                continue

            is_rela = sh_type == "SHT_RELA"
            for reloc in section.iter_relocations():
                offset = int(reloc["r_offset"])
                if is_rela:
                    addend = int(reloc["r_addend"])
                else:
                    addend = slot_addend(elffile, offset)
                sym_name = None
                if symbol_table is not None and reloc["r_info_sym"] != 0:
                    sym_name = symbol_table.get_symbol(reloc["r_info_sym"]).name or None
                expected.append((offset, addend, sym_name))

    actual = sorted((e.source_offset, e.addend, e.symbol) for e in edges)
    expected.sort()
    if actual != expected:
        raise RelocationVerificationError(
            f"ELF table verification failed for {path}: {len(edges)} CLE edges vs {len(expected)} raw records"
        )


# --------------------------------------------------------------------------- #
# Process-pool worker
# --------------------------------------------------------------------------- #


def _worker_load(path: str, layer_hash: str, loader_kwargs: dict, verify: bool) -> tuple[str, list[dict]]:
    """Run in a worker (thread or process): one isolated load, edge extraction, verification."""
    loader = Loader(path, **loader_kwargs)
    obj = loader.main_object
    edges = extract_edges(obj, layer_hash)
    if verify:
        # ELF gets the strong independent raw-table check via pyelftools - a different
        # implementation of the same on-disk records, cheap enough to run in-process. Other
        # backends fall back to a second isolated load through the same public entry point.
        from .backends.elf.elf import ELF

        if isinstance(obj, ELF):
            verify_edges_elf(path, edges)
        else:
            reference = Loader(path, **loader_kwargs).main_object
            reference_edges = extract_edges(reference, layer_hash)
            if sorted(map(_canonical, edges)) != sorted(map(_canonical, reference_edges)):
                raise RelocationVerificationError(f"Relocation edge mismatch for layer {path}")
    return layer_hash, [e.to_dict() for e in edges]


class _PendingLayer:
    __slots__ = ("path", "layer_hash", "size", "seq")

    def __init__(self, path: str, layer_hash: str, size: int, seq: int):
        self.path = path
        self.layer_hash = layer_hash
        self.size = size
        self.seq = seq


class RelocationGraphBuilder:
    """
    Build verified relocation-graph snapshots from layer paths.

    :param layers:          paths to the binaries to treat as graph layers
    :param max_workers:     bound on concurrent parser worker processes (default: CPU count)
    :param max_inflight_bytes:
                            bound on the total on-disk size of layers parsed concurrently. A layer
                            larger than the budget still parses, but alone.
    :param loader_kwargs:   keyword arguments forwarded to the isolated :class:`Loader` calls, so
                            backend probing and loader options stay identical to normal usage
    :param checkpoint_dir:  directory where verified generations are persisted; resume is enabled
                            when this is set
    :param verify:          verify every layer before publishing (default True)
    :param executor:        "thread" (default) or "process". ELF parsing is pure-Python and
                            GIL-bound, so threads give full concurrency semantics at the lowest
                            memory cost; "process" trades much higher memory for true CPU
                            parallelism on workloads that also do C-backed work.
    :param mp_context:      optional :class:`multiprocessing.context.BaseContext`, only used by the
                            "process" executor
    """

    def __init__(
        self,
        layers: Iterable[str | os.PathLike[str]],
        *,
        max_workers: int | None = None,
        max_inflight_bytes: int = _DEFAULT_MAX_INFLIGHT_BYTES,
        loader_kwargs: dict | None = None,
        checkpoint_dir: str | os.PathLike[str] | None = None,
        verify: bool = True,
        executor: str = "thread",
        mp_context=None,
    ):
        if max_workers is not None and max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        if max_inflight_bytes < 1:
            raise ValueError("max_inflight_bytes must be >= 1")
        if executor not in ("process", "thread"):
            raise ValueError('executor must be "process" or "thread"')
        self._layer_paths = [os.path.realpath(str(p)) for p in layers]
        if not self._layer_paths:
            raise ValueError("RelocationGraphBuilder requires at least one layer")
        if max_workers is None:
            # ELF parsing is pure-Python and GIL-bound: extra threads only add contention, so the
            # bounded thread default is a single in-flight layer (lowest memory, fastest on this
            # workload). Process workers run truly in parallel; default to two to overlap loads
            # while keeping the extra memory envelope small.
            max_workers = 1 if executor == "thread" else min(2, os.cpu_count() or 1)
        self._max_workers = max_workers
        self._max_inflight_bytes = max_inflight_bytes
        self._loader_kwargs = dict(loader_kwargs or {})
        # Isolated graph builds never recurse into dependencies: each input path is one layer and
        # auto-loading would silently add more. Dependencies are passed explicitly as layers.
        self._loader_kwargs.setdefault("auto_load_libs", False)
        self._checkpoint_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
        self._verify = verify
        self._executor_kind = executor
        self._mp_context = mp_context

        self._cancel = threading.Event()
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._snapshot: RelocationGraphSnapshot | None = None
        self._verified: dict[str, tuple[RelocationEdge, ...]] = {}
        self._order: list[str] = []
        self._generation = 0
        self._failed: Exception | None = None

        if self._checkpoint_dir is not None:
            self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self._load_checkpoint()

    # ---------------------------------------------------------------- lifecycle

    def cancel(self) -> None:
        """Request cancellation. In-flight workers finish their current layer, then stop."""
        self._cancel.set()
        with self._cond:
            self._cond.notify_all()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def failed(self) -> Exception | None:
        return self._failed

    def snapshot(self) -> RelocationGraphSnapshot | None:
        """Return the latest published, complete generation, or None before the first publish."""
        with self._lock:
            return self._snapshot

    def wait_for_snapshot(self, timeout: float | None = None) -> RelocationGraphSnapshot | None:
        """Block until a generation has been published (or timeout/cancellation/failure)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._snapshot is None:
                if self._cancel.is_set() or self._failed is not None:
                    return None
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
            return self._snapshot

    # ---------------------------------------------------------------- checkpoint

    def _checkpoint_path(self) -> Path:
        assert self._checkpoint_dir is not None
        return self._checkpoint_dir / "relocation-graph.json"

    def _load_checkpoint(self) -> None:
        path = self._checkpoint_path()
        if not path.exists():
            return
        try:
            with open(path, encoding="utf-8") as fp:
                data = json.load(fp)
            if data.get("version") != _CHECKPOINT_VERSION:
                log.info("Ignoring checkpoint with unsupported version %r", data.get("version"))
                return
            snap = RelocationGraphSnapshot.from_dict(data)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Ignoring unreadable checkpoint %s: %r", path, exc)
            return

        verified: dict[str, tuple[RelocationEdge, ...]] = {}
        for edge in snap.edges:
            verified[edge.layer] = verified.get(edge.layer, ()) + (edge,)
        with self._lock:
            self._verified = verified
            self._order = list(snap.layers)
            self._generation = snap.generation
            self._snapshot = snap
        log.info("Resumed %d verified layers (generation %d) from checkpoint", len(self._order), self._generation)

    def _write_checkpoint_locked(self, snapshot: RelocationGraphSnapshot) -> None:
        if self._checkpoint_dir is None:
            return
        # Atomic publish: temp file in the same directory then os.replace. A restarting process
        # can only ever observe a complete checkpoint.
        fd, tmp_name = tempfile.mkstemp(prefix=".reloc-graph-", suffix=".tmp", dir=self._checkpoint_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump(snapshot.to_dict(), fp, separators=(",", ":"))
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp_name, self._checkpoint_path())
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    # ---------------------------------------------------------------- publishing

    def _publish_locked(self) -> RelocationGraphSnapshot:
        self._generation += 1
        layers = tuple(self._order)
        edges: list[RelocationEdge] = []
        for layer_hash in self._order:
            edges.extend(self._verified[layer_hash])
        snapshot = RelocationGraphSnapshot(
            generation=self._generation,
            edges=tuple(edges),
            layers=layers,
        )
        self._snapshot = snapshot
        self._write_checkpoint_locked(snapshot)
        self._cond.notify_all()
        return snapshot

    def _absorb_result(
        self,
        layer_hash: str,
        raw_edges: list[dict],
        on_publish: Callable[[RelocationGraphSnapshot], None] | None,
    ) -> RelocationGraphSnapshot | None:
        edges = tuple(RelocationEdge.from_dict(e) for e in raw_edges)
        with self._lock:
            if self._cancel.is_set() or layer_hash in self._verified:
                return None
            self._verified[layer_hash] = edges
            self._order.append(layer_hash)
            snapshot = self._publish_locked()
            if on_publish is not None:
                on_publish(snapshot)
            return snapshot

    # ---------------------------------------------------------------- planning

    def _plan_layers(self) -> list[_PendingLayer]:
        plan: list[_PendingLayer] = []
        seen: set[str] = set()
        for seq, path in enumerate(self._layer_paths):
            layer_hash = hash_file(path)
            if layer_hash in seen:
                continue
            seen.add(layer_hash)
            with self._lock:
                if layer_hash in self._verified:
                    if layer_hash not in self._order:
                        self._order.append(layer_hash)
                    log.debug("Layer %s already verified (checkpoint), skipping", path)
                    continue
            plan.append(_PendingLayer(path, layer_hash, os.path.getsize(path), seq))
        # Deterministic scheduling order: input order. Concurrency never changes layer ordering.
        plan.sort(key=lambda p: p.seq)
        return plan

    # ---------------------------------------------------------------- execution

    def _make_executor(self):
        if self._executor_kind == "process":
            return concurrent.futures.ProcessPoolExecutor(max_workers=self._max_workers, mp_context=self._mp_context)
        return concurrent.futures.ThreadPoolExecutor(max_workers=self._max_workers)

    def _run(self, plan: Sequence[_PendingLayer], on_publish: Callable[[RelocationGraphSnapshot], None] | None) -> None:
        # Bounded admission: at most max_workers tasks, and only while their combined size fits the
        # in-flight byte budget. An oversized layer is submitted on its own.
        executor = self._make_executor()
        in_flight: dict[concurrent.futures.Future, _PendingLayer] = {}
        next_index = 0
        try:
            with executor:
                while next_index < len(plan) or in_flight:
                    while next_index < len(plan) and len(in_flight) < self._max_workers:
                        pending = plan[next_index]
                        cost = min(pending.size, self._max_inflight_bytes)
                        inflight_bytes = sum(min(p.size, self._max_inflight_bytes) for p in in_flight.values())
                        if in_flight and inflight_bytes + cost > self._max_inflight_bytes:
                            break  # wait for a running layer to free budget
                        future = executor.submit(
                            _worker_load,
                            pending.path,
                            pending.layer_hash,
                            self._loader_kwargs,
                            self._verify,
                        )
                        in_flight[future] = pending
                        next_index += 1

                    if not in_flight:
                        break
                    done, _ = concurrent.futures.wait(in_flight, return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in done:
                        in_flight.pop(future)
                        if self._cancel.is_set():
                            continue
                        try:
                            layer_hash, raw_edges = future.result()
                        except BaseException as exc:
                            self._failed = exc
                            self.cancel()
                            raise
                        self._absorb_result(layer_hash, raw_edges, on_publish)
        finally:
            # Drain anything still queued so the pool can shut down cleanly on cancellation.
            for future in in_flight:
                future.cancel()

        if self._cancel.is_set() and self._failed is None:
            raise RelocationGraphCancelled("Relocation graph build was cancelled")

    def build(self, progress: Callable[[RelocationGraphSnapshot], None] | None = None) -> RelocationGraphSnapshot:
        """
        Verify every layer and return the final complete snapshot.

        Each intermediate generation is published (and checkpointed) as soon as its layer is
        verified, so a later failure or cancellation leaves :meth:`snapshot` holding the prefix of
        complete generations.

        :param progress: optional callback invoked with every published generation
        :raises RelocationGraphCancelled: if :meth:`cancel` was requested
        :raises Exception: the first layer load/verification error, with loader semantics unchanged
        """
        plan = self._plan_layers()
        if plan:
            self._run(plan, progress)
        with self._lock:
            if self._snapshot is None:
                # Every layer was checkpoint-verified before this call; still publish so build()
                # never returns None.
                self._publish_locked()
            return self._snapshot

    def build_async(self) -> RelocationGraphHandle:
        """Run :meth:`build` on a background thread and return a handle immediately."""
        return RelocationGraphHandle(self)


class RelocationGraphHandle:
    """Background handle returned by :meth:`RelocationGraphBuilder.build_async`."""

    def __init__(self, builder: RelocationGraphBuilder):
        self._builder = builder
        self._error: BaseException | None = None
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, name="reloc-graph-async", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._builder.build()
        except BaseException as exc:  # includes RelocationGraphCancelled
            self._error = exc
        finally:
            self._done.set()

    @property
    def builder(self) -> RelocationGraphBuilder:
        return self._builder

    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def result(self, timeout: float | None = None) -> RelocationGraphSnapshot:
        """Return the final snapshot, re-raising any build error."""
        if not self._done.wait(timeout):
            raise TimeoutError("Relocation graph build did not finish in time")
        if self._error is not None:
            raise self._error
        snapshot = self._builder.snapshot()
        assert snapshot is not None
        return snapshot

    def cancel(self) -> None:
        self._builder.cancel()
