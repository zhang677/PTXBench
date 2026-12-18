#include <cstdint>
#include "utils/utils.h"

// NCU's inst_executed counts a warp reaching the instruction even when
// its predicate is false on every lane. Only the second metric uses the guard.
extern "C" __device__ __noinline__ void record_site(int guard, uint64_t address) {
    const unsigned active = __activemask();
    const unsigned enabled = __ballot_sync(active, guard);
    if (get_laneid() == __ffs(active) - 1) {
        auto *counts = reinterpret_cast<unsigned long long *>(address);
        atomicAdd(counts, 1ULL);
        atomicAdd(counts + 1, static_cast<unsigned long long>(__popc(enabled)));
    }
}
