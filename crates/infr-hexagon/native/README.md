The unmodified `ggml-b12549.h` is the public header from llama.cpp tag b12549,
used by the pinned optional Hexagon runtime. MIT license, copyright Georgi
Gerganov and contributors; see `LICENSE-llama.cpp.txt`.

The C++ bridge uses this header for checked view metadata and alias validation.
`ggml-b12549-graph.h` is an MIT-licensed excerpt of the same pinned runtime's
internal graph layout. Experimental command preparation validates the runtime
commit and public graph queries before touching its UID. An unknown runtime
keeps the original lowering. Rust retains opaque handles; allocation and
computation continue through dynamically loaded public C functions.
