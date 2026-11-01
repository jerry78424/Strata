// include/strata/kernels/cvec.hpp - a control vector on the residual stream: the engine's side of llama.cpp's
// `llama_adapter_cvec` with the `--cvec-mode` / `--cvec-dir` extension of the `experimental-speed-projection`
// package (its `02-cvec-projection-mode.patch`, and `01-qwen4exp-cvec-hooks.patch` for WHERE it applies).
//
// After layer l's FFN write - llama.cpp's `build_cvec(res_hc, il)` right after the layer's second
// `build_hc_combine` - every one of the hc residual streams h of every token becomes
//
//   project:  h <- h - s_l (h . v_l) v_l        v_l = d / |d|, s_l = |d|, d = the scaled direction
//   add:      h <- h + d                        llama.cpp's stock additive control vector
//
// for l in [first, last].  `d` is the GGUF's `direction.<src>` times the file's scale (summed over files), with
// src = l (per-layer) or one fixed layer (single:L, project mode only), exactly as llama.cpp's loader places it;
// layer 0 has no direction.  Off unless a vector is loaded (--control-vector-scaled); a loaded one is switched
// per request through a device flag, so the captured graphs are the same either way.  With the flag off the
// result is bit-identical to the engine without a vector: the kernel then only applies the pending residual
// write, with the fused read's own arithmetic.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "strata/kernels/cvec_tap.hpp"

namespace strata::kernels {

struct Cvec {
    const float* dir = nullptr;   ///< device, n_layers * n_embd: project = the unit v_l, add = d_l; zero rows elsewhere
    const float* s = nullptr;     ///< device, n_layers: project = s_l, add = 1; 0 = the layer is not steered
    const int* on = nullptr;      ///< device int: 0 = this request runs the stock model, 1 = steer, 2 = measure
    float* measure = nullptr;     ///< device, n_layers * hc: flag 2 records the measured token's s_l (h . v_l) here, subtracting nothing
    int64_t measure_t = -1;       ///< host: the absolute token row flag 2 records (-1 = none; captured graphs bake this)
    int mode = 0;                 ///< 0 = project, 1 = add
    int first = 0, last = -1;     ///< the steered layers, inclusive
    int64_t n_embd = 0, hc = 0;
    bool loaded() const { return dir != nullptr; }
    /// Layer l's FFN write is followed by the vector (with a real direction there).  Decided at load time, never
    /// per request: it changes where the residual write happens, so the graphs depend on it.
    bool covers(int64_t l) const { return loaded() && l >= first && l <= last && l < (int64_t) steered.size() && steered[(size_t) l]; }
    std::vector<bool> steered;    ///< host copy of s_l != 0
};

/// The loaded vector (empty until `cvec_upload`).
const Cvec& cvec();

/// Upload a vector built by the loader: `dir` is n_layers * n_embd, `s` n_layers (see `Cvec`).  Starts ON.
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err);

/// A layer split: put the loaded vector's tables on the CURRENT device too (cvec_apply uses the tables of the device
/// it runs on).  No-op without a vector or when this device has them already.
bool cvec_replicate(std::string& err);

/// The per-request switch, on every device that holds the vector.  Synchronizes them when it changes, so call it
/// between requests.  0 = stock, 1 = steer, 2 = measure (the conditional gate's prefill pass: the kernel computes
/// the same dots but stores them instead of subtracting; only project mode measures).
void cvec_set_enabled(int flag);
bool cvec_enabled();

/// The measure pass: `reset` zeroes the dots (call it with `set_enabled(2)` at the request's start),
/// `set_target` names the absolute token row whose dots are recorded (`-1` = none; captured graphs bake it, so
/// it must be -1 while decode graphs are captured), `read` pulls the current device's n_layers * hc floats
/// (the `s_l (h . v_l)` of row `target` per stream; a slot never measured reads back 0).
void cvec_measure_reset();
void cvec_measure_set_target(int64_t t);
bool cvec_measure_read(std::vector<float>& out);
/// The CURRENT device's dot buffer under flag 2, else nullptr: the fused prefill twin must store through this,
/// not the Cvec field, so a layer split writes into the device running the kernel.
float* cvec_measure_ptr();

/// The activation tap (extraction), two regimes at once.  (a) `dump`: the matched row (t_base+t == measure_t, the
/// gate's n-2 readout) FULL post-write residual h per (layer, stream, dim) - every layer, regardless of the loaded
/// vector's s (the tap is a measurement, not a steering side effect).  (b) `dsum`/`dcnt`: the running SUM of the
/// post-write h over every row the BATCHED prefill reads (rows 0..n-2 - the final prompt token's row belongs to
/// the verify windows: the tap stores only under flag 2 while armed, so window kernels that run inside an armed
/// request DO add to the pools - which is why the emit gate rejects any request whose prompt touched the windows
/// (cvec_win_used, generate.cpp); the per-pool row count is the honest record of what was summed) per
/// (layer, stream, dim) plus the
/// per-(layer, stream) row count - the mean-over-positions recipe (the llama.cpp cvector-generator 'mean'
/// method); `read` divides and returns both.
/// Off unless `cvec_dump_enable(true)`; arming never mutates the loaded range or the device s table - the
/// launch opening lives in the host gates (`covers(l) || cvec_dump_tap()`, prefill.cpp), so there is no armed
/// state a failed copy could strand.  A graph captured while armed bakes the stores, so arming stays outside
/// every capture by flow (request thread, between requests, batch>1 refused, decode graphs captured after the
/// seam disabled the tap, STRATA_PIPELINE_SWITCH refused - its window graphs capture while armed) and the
/// win-used gate rejects prompts that reached windows.  `reset` zeroes the buffers (call at the request's start with `set_enabled(2)`), `read` pulls the CURRENT device's buffers
/// (an all-zero mean means the rows were never reached), the ptrs are the fused twin's store targets, and
/// `coverage` counts the layers whose row-count is non-zero on this device (a layer split reads back zero - the
/// CVECDUMP line reports it so unmeasured cannot masquerade as measured-zero).
void cvec_dump_reset();
void cvec_dump_enable(bool on);
int cvec_dump_coverage();
/// The current device's tap store targets as one launch bundle (null unless armed under flag 2 - a graph
/// captured outside flag 2 bakes no store); the prefill launcher passes it straight to the kernel, which
/// stores on the kernel's device (a layer split).
const CvecTap* cvec_dump_tap();
bool cvec_dump_read(std::vector<float>& mean_out, std::vector<float>& n2_out);

/// (c) `dsuf`/`dsuf_cnt`: the same running sum but gated to rows `t_base + t >= cvec_dump_set_suffix()`'s t0 - the
/// suffix window (the decision tail; with the usual t0 = n-16 that is the 15 rows [n-16, n-2], since row n-1 -
/// the one the first content token is predicted from - belongs to the verify windows and is never tapped), so the
/// template/BOS rows do not dilute the mean.  `reset` disables the window (t0 = -1); the request arms it to n-K.
void cvec_dump_set_suffix(int64_t t0);
bool cvec_dump_read_suf(std::vector<float>& suf_out);
/// Row-count integrity of the mean pool: min/max over ALL (layer, stream) counters on the current device. A resume
/// (prefix reused) shrinks the fresh rows; an unequal max/min or a zero min says the dump is NOT the full prompt mean.
void cvec_dump_rowstats(int& min_out, int& max_out);

/// The whole CVECDUMP capture: read the three pools, gate them (reached / non-zero / not resumed), sanitize the
/// tag, write <dir>/<tag>.f32 + @n2.f32 + @s16.f32 and print the CVECDUMP line the collection driver parses.
/// `dir` is the caller's STRATA_CVEC_DUMP (may be null: report ok=0, no files); `tag_in` empty -> dump-<n>.
void cvec_dump_emit(const char* dir, const std::string& tag_in, long long n, long long resume, bool win_used);
/// The short CVECDUMP line for a dump request the engine turned off (no STRATA_CVEC_DUMP, or --batch>1):
/// printed by the same emitter as the full line, so both shapes share one tag sanitizer. reason is caller text
/// (e.g. "tap-inactive", "tap-inactive-steered").
void cvec_dump_emit_inactive(const std::string& tag, const char* reason);

/// The CURRENT device's tables (dir n_layers x n_embd, s n_layers, the request flag), for a caller that applies the
/// vector inside its own kernel (the prompt path's STRATA_CVEC_FUSE).  False without a vector on this device.
bool cvec_tables(const float** dir, const float** s, const int** on);

/// Layer `layer`'s vector on T tokens' residual stacks (`R + t * r_ld`, hc streams of n_embd).  With `write`, the
/// pending FFN write `R += bo * 2 sigmoid(inj / hc)` (the fused read's arithmetic) is applied first, for callers
/// whose writes are folded into the next layer's read; without it, R must already hold the layer's output.
/// `t_base` is the absolute token row of launch row 0 (the measure pass's row match; launch-relative for callers
/// whose buffer is already the window).
void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream, int64_t t_base = 0);

}  // namespace strata::kernels
