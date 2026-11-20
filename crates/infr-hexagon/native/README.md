The unmodified `ggml-b12549.h` is the public header from llama.cpp tag b12549,
used by the pinned optional Hexagon runtime. MIT license, copyright Georgi
Gerganov and contributors; see `LICENSE-llama.cpp.txt`.

The C++ bridge uses this header only for checked view metadata retargeting.
Rust retains opaque handles. Runtime operations, allocation and computation
continue through dynamically loaded public C functions.
