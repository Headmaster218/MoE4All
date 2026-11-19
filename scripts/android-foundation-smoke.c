/* Internal ADB acceptance driver, not an Android user-facing entry point.
 * clang --target=aarch64-linux-android28 -Wl,-z,max-page-size=16384
 *   -I crates/infr-android/include scripts/android-foundation-smoke.c -ldl -o smoke
 */
#include "moe4all_android.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) return 64;
    FILE *input = fopen(argv[2], "rb");
    if (!input) return 65;
    unsigned char *bytes = malloc(512 * 1024 + 1);
    if (!bytes) { fclose(input); return 66; }
    size_t length = fread(bytes, 1, 512 * 1024 + 1, input);
    fclose(input);
    if (!length || length > 512 * 1024) { free(bytes); return 67; }
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) { fprintf(stderr, "%s\n", dlerror()); free(bytes); return 68; }
    uint32_t (*version)(void) = dlsym(library, "m4a_android_abi_version");
    int32_t (*call)(const uint8_t *, size_t, M4aAndroidBuffer *) = dlsym(library, "m4a_android_call");
    void (*release)(M4aAndroidBuffer *) = dlsym(library, "m4a_android_buffer_release");
    if (!version || !call || !release || version() != M4A_ANDROID_FOUNDATION_ABI_VERSION) return 69;
    unsigned long count = argc == 4 ? strtoul(argv[3], NULL, 10) : 1;
    if (!count || count > 10000) return 70;
    int status = 0;
    for (unsigned long i = 0; i < count; ++i) {
        M4aAndroidBuffer output = {NULL, 0};
        status = call(bytes, length, &output);
        if (i + 1 == count && output.data) {
            fwrite(output.data, 1, output.len, stdout);
            fputc('\n', stdout);
        }
        release(&output);
        release(&output);
        if (output.data || output.len) return 71;
    }
    free(bytes);
    dlclose(library);
    return status == 0 ? 0 : 1;
}
