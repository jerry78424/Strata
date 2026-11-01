// include/strata/kernels/cvec_tap.hpp - the activation tap's launch bundle (extraction, CUDA-only).
//
// The tap rides the flag-2 (measure) prefill read and stores three pools of the post-write residual h without
// touching any output bit: the matched row (t_base+t == measure_t), a running sum over every row the BATCHED
// prefill reads (rows 0..n-2 - the final prompt token's row belongs to the verify windows: the tap stores only
// under flag 2 while armed, so window kernels running inside an armed request DO add - which is why the emit
// gate rejects prompts that touched the windows (cvec_win_used); the per-pool row count is the honest record
// of what was summed) with its
// per-(layer, stream) row count (the mean-over-positions recipe), and the same sum over only the suffix window
// (rows >= suf_t0, the decision tail; with the usual suf_t0 = n-16 that is the 15 rows [n-16, n-2]).  One
// nullable pointer per launch instead of six loose parameters: the kernel takes it by value, a default-constructed
// CvecTap is the tap-off state, and the fields' nulls keep the per-pool gating independent (a store target that
// was never allocated simply stays off).  Owned by the cvec tap (see cvec.hpp); the prefill kernel only
// dereferences it under flag 2.
#pragma once

#include <cstdint>

namespace strata::kernels {

struct CvecTap {
    float* dump = nullptr;      // matched row's h, n_layers x hc x n_embd
    float* dsum = nullptr;      // running sum of h over every prefill row, same layout
    float* dcnt = nullptr;      // per-(layer, stream) row count for dsum, n_layers x hc
    float* dsuf = nullptr;      // running sum over rows t_base+t >= suf_t0 only, same layout
    float* dsuf_cnt = nullptr;  // per-(layer, stream) row count for dsuf
    int64_t suf_t0 = -1;        // absolute suffix-window start row; -1 = window off
};

}  // namespace strata::kernels
