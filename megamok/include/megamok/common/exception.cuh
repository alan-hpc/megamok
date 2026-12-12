#pragma once

#include <cuda/std/cstdint>
#include <megamok/common/compile.cuh>

#ifdef __CLION_IDE__

CUTLASS_HOST_DEVICE void host_device_printf(const char* format, ...)
{
    asm volatile("trap;");
}

#    define printf host_device_printf
#endif

#ifndef MEGAMOK_DEVICE_ASSERT
#    define MEGAMOK_DEVICE_ASSERT(cond)                                                        \
        do                                                                                     \
        {                                                                                      \
            if (not(cond))                                                                     \
            {                                                                                  \
                printf("Assertion failed: %s:%d, condition: %s\n", __FILE__, __LINE__, #cond); \
                asm("trap;");                                                                  \
            }                                                                                  \
        } while (0)
#endif

#ifndef MEGAMOK_TRAP_ONLY_DEVICE_ASSERT
#    define MEGAMOK_TRAP_ONLY_DEVICE_ASSERT(cond) \
        do                                        \
        {                                         \
            if (not(cond))                        \
                asm("trap;");                     \
        } while (0)
#endif

#ifndef MEGAMOK_STATIC_ASSERT
#    define MEGAMOK_STATIC_ASSERT(cond, ...) static_assert(cond, __VA_ARGS__)
#endif

#ifndef MEGAMOK_UNIFIED_ASSERT
#    ifdef MEGAMOK_IN_CUDA_COMPILATION
#        define MEGAMOK_UNIFIED_ASSERT(cond) MEGAMOK_DEVICE_ASSERT(cond)
#    else
#        define MEGAMOK_UNIFIED_ASSERT(cond) MEGAMOK_HOST_ASSERT(cond)
#    endif
#endif
