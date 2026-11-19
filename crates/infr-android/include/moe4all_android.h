#ifndef MOE4ALL_ANDROID_FOUNDATION_H
#define MOE4ALL_ANDROID_FOUNDATION_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define M4A_ANDROID_FOUNDATION_ABI_VERSION 1
typedef struct M4aAndroidBuffer { uint8_t *data; size_t len; } M4aAndroidBuffer;
uint32_t m4a_android_abi_version(void);
/* Run on a worker thread. Initialize output={NULL,0}; result is UTF-8 with explicit length.
 * 0=success, -1=request error (JSON result), -2=internal error, -3=invalid buffer contract.
 * No CLI, signal handling, process exit or environment changes. APP operations may
 * start background model loading/inference and a user-requested API server; uploads are host-owned. */
int32_t m4a_android_call(const uint8_t *input, size_t input_len, M4aAndroidBuffer *output);
void m4a_android_buffer_release(M4aAndroidBuffer *output);
#ifdef __cplusplus
}
#endif
#endif
