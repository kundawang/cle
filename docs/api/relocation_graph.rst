Relocation Graph Snapshots
==========================

When many libraries must be inspected for their relocations, the regular :class:`~cle.Loader`
pipeline only exposes relocation data after every dependency has been loaded, linked and mapped.
The relocation-graph builder instead publishes immutable, verified *generations* of the relocation
edges while the layers are still being processed, with bounded concurrency and memory and the
ability to resume from a checkpoint after cancellation, failure or restart.

A layer is only ever published once its edges have been verified against an independent parse of
the on-disk relocation tables, so a reader can never observe a partial generation.

.. code-block:: python

    from cle.relocation_graph import RelocationGraphBuilder

    builder = RelocationGraphBuilder(
        ["libfoo.so", "libbar.so"],
        max_workers=1,
        checkpoint_dir="./reloc-checkpoint",
    )
    snapshot = builder.build()
    for edge in snapshot:
        print(edge.owner, hex(edge.source_offset), edge.addend, edge.symbol)

The build can run in the background and be cancelled; the verified prefix stays available through
:meth:`~cle.relocation_graph.RelocationGraphBuilder.snapshot` and is resumed on the next run.

.. code-block:: python

    handle = RelocationGraphBuilder(layers).build_async()
    snapshot = handle.result()

.. automodule:: cle.relocation_graph
   :members:
   :special-members: __init__, __len__, __iter__
