// Workgroup size is independent of subgroup width. Portable reductions use the Vulkan
// compute minimum (128 invocations); the existing tuned builds retain 256 invocations.
#ifdef PORTABLE_SUBGROUP
#ifndef PORTABLE_NTHREAD
#define PORTABLE_NTHREAD 128
#endif
#if PORTABLE_NTHREAD < 1 || PORTABLE_NTHREAD > 128 || (PORTABLE_NTHREAD & (PORTABLE_NTHREAD - 1)) != 0
#error PORTABLE_NTHREAD must be a power of two no larger than 128
#endif
#define WG_THREADS PORTABLE_NTHREAD
#else
#define WG_THREADS 256
#endif
