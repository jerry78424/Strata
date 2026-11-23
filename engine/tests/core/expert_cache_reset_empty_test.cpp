// RESET_PROFILE's cache primitive: reset_empty puts the cache back the way it stood just before the profile fill -
// the residency table empty, the admission cursors at their start (the same pairs re-admitted give the same slots
// as the first fill - the between-request refill is the start-up fill, so this is the check that says so), and a
// sealed or not-open cache refuses. Needs a CUDA device (exits 77 without one); the not-open refusal runs either
// way, the sealed one needs an opened cache and so runs on the device box.
#include "strata/core/expert_cache.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

int main() {
    std::string err;
    {   // not open: refuse rather than fill a table that was never allocated
        strata::core::ExpertCache cold;
        if (cold.reset_empty(err)) { std::fprintf(stderr, "reset_empty on a not-open cache returned true\n"); return 1; }
        if (err.find("not open") == std::string::npos) { std::fprintf(stderr, "not-open refusal said: %s\n", err.c_str()); return 1; }
    }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    for (int sized = 0; sized < 2; ++sized)
        for (int per_layer = 0; per_layer < 2; ++per_layer) {
            const char* what = sized ? (per_layer ? "sized/per-layer" : "sized")
                                     : (per_layer ? "uniform/per-layer" : "uniform");
            strata::core::ExpertCache cache;
            const bool ok = sized ? cache.open_sized(std::vector<int64_t>(6, 1024), 3, 4, err)
                                  : cache.open(6, 3, 4, 1024, err);
            if (!ok) { std::fprintf(stderr, "%s: open: %s\n", what, err.c_str()); return 1; }
            cache.set_per_layer_admission(per_layer != 0);
            std::vector<int32_t> first;
            for (int64_t e = 0; e < 4; ++e)
                for (int64_t l = 0; l < 3; ++l) first.push_back(cache.admit(l, e));
            if (cache.resident() <= 0) { std::fprintf(stderr, "%s: nothing admitted\n", what); return 1; }
            if (!cache.reset_empty(err)) { std::fprintf(stderr, "%s: reset_empty: %s\n", what, err.c_str()); return 1; }
            if (cache.resident() != 0) {
                std::fprintf(stderr, "%s: resident is %lld after reset, want 0\n", what, (long long) cache.resident());
                return 1;
            }
            for (int64_t e = 0; e < 4; ++e)
                for (int64_t l = 0; l < 3; ++l)
                    if (cache.slot_of(l, e) != strata::core::kNotResident) {
                        std::fprintf(stderr, "%s: (%lld,%lld) still claims slot %d after reset\n",
                                     what, (long long) l, (long long) e, cache.slot_of(l, e));
                        return 1;
                    }
            // the cursors reseeded to their start, not carried over: the same sequence admits to the same slots
            size_t i = 0;
            for (int64_t e = 0; e < 4; ++e)
                for (int64_t l = 0; l < 3; ++l) {
                    const int32_t slot = cache.admit(l, e);
                    if (slot != first[i++]) {
                        std::fprintf(stderr, "%s: (%lld,%lld) re-admitted to slot %d, the first fill gave %d\n",
                                     what, (long long) l, (long long) e, slot, first[i - 1]);
                        return 1;
                    }
                }
        }
    {   // sealed (STRATA_EXPERT_NIBBLE): a slot written after the seal is the silent failure this class exists to
        // prevent, so the reset that readies the table for a refill refuses too
        strata::core::ExpertCache cache;
        if (!cache.open(2, 1, 2, 64, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
        cache.seal();
        if (cache.reset_empty(err)) { std::fprintf(stderr, "reset_empty on a sealed cache returned true\n"); return 1; }
        if (err.find("sealed") == std::string::npos) { std::fprintf(stderr, "sealed refusal said: %s\n", err.c_str()); return 1; }
    }
    std::puts("expert cache reset_empty: empty, cursor reseed, sealed and not-open refusals passed");
    return 0;
}
