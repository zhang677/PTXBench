#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <regex>
#include <string>
#include <vector>

#include "nvbit_tool.h"
#include "nvbit.h"
#include "utils/utils.h"

namespace {
struct Site {
    uint64_t pc;
    std::string sass;
    size_t slot;
};

// Allocate before the launch callback so no allocation recursively invokes CUDA.
constexpr size_t capacity = 131072;
__managed__ unsigned long long counters[capacity][2];
size_t next_slot = 0;
std::map<CUfunction, std::vector<Site>> sites;
std::map<CUfunction, std::vector<CUfunction>> functions;
std::recursive_mutex launch_lock;
unsigned launch = 0;

void instrument(CUcontext ctx, CUfunction kernel) {
    if (functions.count(kernel)) return;
    auto &group = functions[kernel];
    group.push_back(kernel);
    for (auto fn : nvbit_get_related_functions(ctx, kernel)) {
        if (fn != kernel) group.push_back(fn);
    }

    // The host inserts the same base-opcode pattern used for NCU rows.
    static const std::regex selected(R"(__MATCHED_OPCODE__)");
    for (auto fn : group) {
        if (sites.count(fn)) continue;
        auto &rows = sites[fn];
        const uint64_t base = nvbit_get_func_addr(ctx, fn);
        for (auto *ins : nvbit_get_instrs(ctx, fn)) {
            std::string op = ins->getOpcode();
            op.resize(op.find('.') == std::string::npos ? op.size() : op.find('.'));
            if (op != "EXIT" && !std::regex_match(op, selected)) continue;
            if (next_slot >= capacity) {
                fprintf(stderr, "NVBit instruction counter capacity exceeded\n");
                abort();
            }
            size_t slot = next_slot++;
            rows.push_back({base + ins->getOffset(), ins->getSass(), slot});
            nvbit_insert_call(ins, "record_site", IPOINT_BEFORE);
            nvbit_add_call_arg_guard_pred_val(ins);
            nvbit_add_call_arg_const_val64(ins, reinterpret_cast<uint64_t>(counters[slot]));
        }
    }
}
}  // namespace

void nvbit_at_init() {
    setenv("CUDA_MANAGED_FORCE_DEVICE_ALLOC", "1", 1);
}

void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid,
                         const char *, void *params, CUresult *) {
    if (!getenv("PTXBENCH_MEASURE")) return;
    CUfunction kernel;
    if (cbid == API_CUDA_cuLaunchKernel || cbid == API_CUDA_cuLaunchKernel_ptsz) {
        kernel = static_cast<cuLaunchKernel_params *>(params)->f;
    } else if (cbid == API_CUDA_cuLaunchKernelEx || cbid == API_CUDA_cuLaunchKernelEx_ptsz) {
        kernel = static_cast<cuLaunchKernelEx_params *>(params)->f;
    } else {
        return;
    }

    if (!is_exit) {
        launch_lock.lock();
        instrument(ctx, kernel);
        for (auto fn : functions.at(kernel)) {
            for (const auto &row : sites.at(fn))
                counters[row.slot][0] = counters[row.slot][1] = 0;
        }
        nvbit_enable_instrumented(ctx, kernel, true);
        return;
    }

    CUDA_SAFECALL(cudaDeviceSynchronize());
    printf("NVBIT KERNEL %u %s\n", launch, nvbit_get_func_name(ctx, kernel));
    size_t count = 0;
    for (auto fn : functions.at(kernel)) {
        for (const auto &row : sites.at(fn)) {
            const auto *c = counters[row.slot];
            printf("0x%llx %s %llu %llu\n", static_cast<unsigned long long>(row.pc),
                   row.sass.c_str(), c[0], c[1]);
            ++count;
        }
    }
    printf("NVBIT END %u %zu\n", launch++, count);
    fflush(stdout);
    launch_lock.unlock();
}
