#include <stdint.h>
#include <stddef.h>
#include <immintrin.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT int check_rdrand_support(void) {
    unsigned int eax, ebx, ecx, edx;
    __asm__ __volatile__(
        "cpuid"
        : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
        : "a"(1), "c"(0)
    );
    return (ecx >> 30) & 1;
}

EXPORT int fill_rdrand_u32(uint32_t *buf, size_t count) {
    if (!buf) {
        return -1;
    }
    for (size_t i = 0; i < count; ++i) {
        unsigned int val = 0;
        int ok = 0;
        for (int attempt = 0; attempt < 10; ++attempt) {
            if (_rdrand32_step(&val)) {
                ok = 1;
                break;
            }
        }
        if (!ok) {
            return -2;
        }
        buf[i] = (uint32_t)val;
    }
    return 0;
}
