#pragma once

#include <cstdint>

#ifndef MEGAMOK_USE_SCHEDULER_WARP
#define MEGAMOK_USE_SCHEDULER_WARP 0
#endif

#ifndef MEGAMOK_USE_ELASTIC_SM
#define MEGAMOK_USE_ELASTIC_SM 0
#endif

#if MEGAMOK_USE_ELASTIC_SM != 0 && MEGAMOK_USE_ELASTIC_SM != 1
#error "MEGAMOK_USE_ELASTIC_SM must be 0 or 1"
#endif

#define MEGAMOK_STAGED_FORWARD (MEGAMOK_USE_SCHEDULER_WARP == 2 || MEGAMOK_USE_ELASTIC_SM)

namespace megamok::sched {

enum class ForwardLaunchPhase : uint32_t { Dispatch, Compute, ComputeL1, ComputeL2, Push, Reduce };

} // namespace megamok::sched
