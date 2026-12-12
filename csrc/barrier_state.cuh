#pragma once

#include <cstdint>

namespace utils::barrier_all {

// Modular comparison: callers must keep the counter within 2^31 of the target.
// Serial collective calls satisfy this: peers can be at most one barrier ahead.
#if defined(__CUDACC__)
__host__ __device__
#endif
    constexpr bool
    target_reached(uint32_t value, uint32_t target)
{
    return (value - target) < (uint32_t{1} << 31);
}

}   // namespace utils::barrier_all
