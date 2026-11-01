// src/kernels/cuda/cvec.cu - see include/strata/kernels/cvec.hpp.
#include "strata/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between the dot and the update

Cvec g_cvec;                 // the description; its device pointers are the uploading device's
int g_flag_host = 1;         // the last flag uploaded to every device: 0 stock, 1 steer, 2 measure
bool g_dump_on = false;      // the activation tap: store the matched row's h (extraction), off by default
// the tables on every device that holds them (a layer split applies the vector on several)
constexpr int kDevices = 64;
struct DevTables { float* dir = nullptr; float* s = nullptr; int* on = nullptr; float* measure = nullptr;
                   float* dump = nullptr; float* dsum = nullptr; float* dcnt = nullptr;
                   float* dsuf = nullptr; float* dsuf_cnt = nullptr; };
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;
int64_t g_suf_t0 = -1;       // suffix-window start (absolute row); -1 = window off (reset's state)
int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.dir != nullptr) return true;
    const int flag = g_flag_host;
    if (cudaMalloc(&t.dir, g_dir_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s_host.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
        cudaMalloc(&t.measure, g_s_host.size() * (size_t) g_cvec.hc * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(t.measure, 0, g_s_host.size() * (size_t) g_cvec.hc * sizeof(float))) {
        err = "control vector: device allocation failed";
        cudaFree(t.dir); cudaFree(t.s); cudaFree(t.on); cudaFree(t.measure);   // dropping the handles
        t = DevTables{};                                                        // would leak what had succeeded
        return false;
    }
    return true;
}

// The tap pools live from the first arm, not from every vector upload: ~3x L*hc*n_embd floats a cvec load may
// never use, and a new whole-upload failure mode, is a default-path cost the tap must not impose. On failure
// the tap simply never arms: cvec_dump_tap stays null and emit reports ok=0 (no-read) - the driver sees an
// un-captured capture, never a wrong one.
bool ensure_dump_pools() {
    const size_t dump_n = g_s_host.size() * (size_t) g_cvec.hc * (size_t) g_cvec.n_embd;
    const size_t cnt_n = g_s_host.size() * (size_t) g_cvec.hc;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        DevTables& t = g_dev[d];
        if (t.s == nullptr || t.dump != nullptr) continue;
        cudaSetDevice(d);
        if (cudaMalloc(&t.dump, dump_n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.dsum, dump_n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.dcnt, cnt_n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.dsuf, dump_n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&t.dsuf_cnt, cnt_n * sizeof(float)) != cudaSuccess ||
            cudaMemset(t.dump, 0, dump_n * sizeof(float)) || cudaMemset(t.dsum, 0, dump_n * sizeof(float)) ||
            cudaMemset(t.dcnt, 0, cnt_n * sizeof(float)) || cudaMemset(t.dsuf, 0, dump_n * sizeof(float)) ||
            cudaMemset(t.dsuf_cnt, 0, cnt_n * sizeof(float))) {
            std::fprintf(stderr, "strata cvec: tap pools failed on device %d; the tap stays off\n", d);
            cudaFree(t.dump); cudaFree(t.dsum); cudaFree(t.dcnt); cudaFree(t.dsuf); cudaFree(t.dsuf_cnt);
            t.dump = t.dsum = t.dcnt = t.dsuf = t.dsuf_cnt = nullptr;
            cudaSetDevice(prev);
            return false;
        }
    }
    cudaSetDevice(prev);
    return true;
}

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// one block per (stream, token): the pending write, then h . v over the stream, then the update.
// Flag 1 steers (subtract/add); flag 2 MEASURES: the same dot is computed and stored (per layer and hc stream,
// only for the block whose absolute row t_base + t equals measure_t) with NO subtraction - the conditional
// abliteration's measurement pass.  Flag 0 (or any other value) leaves R exactly as the stock engine writes it.
__global__ void cvec_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const int* __restrict__ on, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write, float* __restrict__ measure, const CvecTap tap,
                            int64_t measure_t, int64_t t_base) {
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const int flag = *on;   // uniform over the block
    const bool steer = flag == 1 && s != 0.0f;
    const bool meas = flag == 2 && measure != nullptr && s != 0.0f && mode == 0 && t_base + t == measure_t;
    const bool dumped = flag == 2 && tap.dump != nullptr && t_base + t == measure_t;      // a readout, not a steer: any mode
    const bool daccum = flag == 2 && tap.dsum != nullptr;                                 // every prefill row, every layer: the mean-method tap
    const bool dsufacc = flag == 2 && tap.dsuf != nullptr && tap.suf_t0 >= 0 && t_base + t >= tap.suf_t0;   // the suffix window (decision region)
    if (!steer && !meas && !dumped && !daccum && !dsufacc && !write) return;
    const float* v = dir + layer * n;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if ((steer || meas) && mode == 0) dot = fmaf(xv, v[d], dot);
        }
    }
    if ((steer || meas) && mode == 0) {
        __shared__ float part[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;   // s (h . v)
        if (meas && threadIdx.x == 0) measure[layer * hc + c] = dot;   // the gate reads these; nothing is subtracted
    }
    if (dumped) {   // the extraction tap: the matched row's full post-write h, per (layer, stream, dim); touches no output
#pragma unroll
        for (int k = 0; k < MAXK; ++k) {
            const int d = threadIdx.x + k * THREADS;
            if (d < n) tap.dump[((int64_t) layer * hc + c) * n + d] = x[k];
        }
    }
    if (daccum) {   // the mean-method tap: running sum of the post-write h over every prefill row, per (layer, stream, dim); touches no output
#pragma unroll
        for (int k = 0; k < MAXK; ++k) {
            const int d = threadIdx.x + k * THREADS;
            if (d < n) atomicAdd(&tap.dsum[((int64_t) layer * hc + c) * n + d], x[k]);
        }
        if (threadIdx.x == 0) atomicAdd(&tap.dcnt[layer * hc + c], 1.0f);
    }
    if (dsufacc) {   // the suffix-window tap: same sum over only the last rows (t_base+t >= suf_t0), the decision region
#pragma unroll
        for (int k = 0; k < MAXK; ++k) {
            const int d = threadIdx.x + k * THREADS;
            if (d < n) atomicAdd(&tap.dsuf[((int64_t) layer * hc + c) * n + d], x[k]);
        }
        if (threadIdx.x == 0) atomicAdd(&tap.dsuf_cnt[layer * hc + c], 1.0f);
    }
    if (!steer && !write) return;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            r[d] = xv;
        }
    }
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) { err = "control vector: bad table sizes"; return false; }
    int prev = 0;   // a new vector replaces the old one on every device
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].dir);
        cudaFree(g_dev[d].s);
        cudaFree(g_dev[d].on);
        cudaFree(g_dev[d].measure);
        cudaFree(g_dev[d].dump);
        cudaFree(g_dev[d].dsum);
        cudaFree(g_dev[d].dcnt);
        cudaFree(g_dev[d].dsuf);
        cudaFree(g_dev[d].dsuf_cnt);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
    g_dir_host = dir;
    g_s_host = s;
    g_flag_host = 1;
    g_dump_on = false;
    g_cvec.hc = hc;   // upload_here sizes the measure and dump buffers with hc and n_embd: set before the upload
    g_cvec.n_embd = n_embd;
    if (!upload_here(err)) return false;
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = t.dir;
    g_cvec.s = t.s;
    g_cvec.on = t.on;
    g_cvec.measure = t.measure;
    g_cvec.measure_t = -1;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f;
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_set_enabled(int flag) {
    if (!g_cvec.loaded() || flag == g_flag_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();   // nothing in flight may still read the flag
        cudaMemcpy(g_dev[d].on, &flag, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_flag_host = flag;
}

bool cvec_enabled() { return g_cvec.loaded() && g_flag_host == 1; }

// the measure pass of the conditional gate: zero the dots, name the absolute token row to record, read them back
void cvec_measure_reset() {
    if (!g_cvec.loaded()) return;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].measure == nullptr) continue;
        cudaSetDevice(d);
        cudaMemset(g_dev[d].measure, 0, g_s_host.size() * (size_t) g_cvec.hc * sizeof(float));
    }
    cudaSetDevice(prev);
}

void cvec_measure_set_target(int64_t t) { g_cvec.measure_t = t; }

bool cvec_measure_read(std::vector<float>& out) {
    if (!g_cvec.loaded()) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.measure == nullptr) return false;
    out.resize(g_s_host.size() * (size_t) g_cvec.hc);
    return cudaMemcpy(out.data(), t.measure, out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

float* cvec_measure_ptr() {
    if (!g_cvec.loaded() || g_flag_host != 2) return nullptr;   // as in cvec_apply: a graph captured outside flag 2
    return g_dev[cur_device()].measure;                          // bakes no target, and stores on the kernel's device
}

// the activation tap: the matched row's h and the all-positions sum/count, reset per request, read back at the seam
void cvec_dump_reset() {
    if (!g_cvec.loaded()) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const size_t dump_n = g_s_host.size() * (size_t) g_cvec.hc * (size_t) g_cvec.n_embd;
    const size_t cnt_n = g_s_host.size() * (size_t) g_cvec.hc;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dump == nullptr) continue;
        cudaSetDevice(d);
        bool bad = cudaMemset(g_dev[d].dump, 0, dump_n * sizeof(float)) != cudaSuccess;
        bad = cudaMemset(g_dev[d].dsum, 0, dump_n * sizeof(float)) != cudaSuccess || bad;
        bad = cudaMemset(g_dev[d].dcnt, 0, cnt_n * sizeof(float)) != cudaSuccess || bad;
        bad = cudaMemset(g_dev[d].dsuf, 0, dump_n * sizeof(float)) != cudaSuccess || bad;
        bad = cudaMemset(g_dev[d].dsuf_cnt, 0, cnt_n * sizeof(float)) != cudaSuccess || bad;
        if (bad) {
            // a failed zeroing leaves the PREVIOUS request's sums live - the honest answer is to take the pools
            // away: this request reads all-zero (emit ok=0) and the next arm re-allocates fresh ones
            std::fprintf(stderr, "strata cvec: tap pool reset failed on device %d; the tap pools are dropped\n", d);
            cudaFree(g_dev[d].dump); cudaFree(g_dev[d].dsum); cudaFree(g_dev[d].dcnt);
            cudaFree(g_dev[d].dsuf); cudaFree(g_dev[d].dsuf_cnt);
            g_dev[d].dump = g_dev[d].dsum = g_dev[d].dcnt = g_dev[d].dsuf = g_dev[d].dsuf_cnt = nullptr;
        }
    }
    cudaSetDevice(prev);
    g_suf_t0 = -1;   // the window is armed per request by cvec_dump_set_suffix, never inherited
}

void cvec_dump_set_suffix(int64_t t0) { g_suf_t0 = g_dump_on ? t0 : -1; }

void cvec_dump_enable(bool on) {
    const bool want = on && g_cvec.loaded();
    if (want == g_dump_on) return;
    // Arm ONLY under flag 2: the tap's stores ride the flag-2 (measure) launch, and the launch gate that
    // opens un-steered layers for it (prefill.cpp: covers(l) || cvec_dump_tap()) must never be seen under
    // flag 1, where an un-steered-layer launch would at least pollute the pools mid-steer. Callers satisfy
    // this (set_enabled(2) arms before the tap); enforcing it here keeps a future caller from breaking it.
    // The capture probe below sees only the LEGACY default stream - the engine captures on its own streams
    // (core/graph.cpp, core/mtp.cpp), so what actually keeps arming out of a capture is the FLOW: arming runs
    // on the request thread between requests, batch>1 refuses the tap outright (generate.cpp), decode
    // graphs are captured only after the seam has disabled the tap, and the tap refuses STRATA_PIPELINE_SWITCH
    // (generate.cpp) because its verify-window graphs can be captured while armed and would bake the pool
    // pointers.  The probe stays as a cheap extra net.
    // The tap reads EVERY layer, but the kernel launches follow the loaded vector's steering range - a 4-44
    // vector would leave 1-3 and 45-47 unlaunched and silently all-zero. The opening lives on the HOST side
    // (the prefill gates test covers(l) || cvec_dump_tap()), so the device s table and the loaded range are
    // never mutated: there is no armed state a failed copy could strand, and the coverage() gate reports a
    // missing layer loudly rather than a stranded widen steering every layer silently.
    if (want && g_flag_host != 2) return;
    if (want) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(nullptr, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return;
        if (!ensure_dump_pools()) return;   // the tap stays off; the request reads all-zero and emit says ok=0
    }
    g_dump_on = want;
}

int cvec_dump_coverage() {
    if (!g_cvec.loaded()) return -1;
    const DevTables& t = g_dev[cur_device()];
    if (t.dcnt == nullptr) return -1;
    const size_t L = g_s_host.size();
    const size_t cnt_n = L * (size_t) g_cvec.hc;
    std::vector<float> cnt(cnt_n);
    if (cudaMemcpy(cnt.data(), t.dcnt, cnt_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    int layers = 0;
    for (size_t l = 0; l < L; ++l)
        for (int c = 0; c < g_cvec.hc; ++c)
            if (cnt[l * (size_t) g_cvec.hc + (size_t) c] > 0.0f) { ++layers; break; }
    return layers;
}

const CvecTap* cvec_dump_tap() {
    if (!g_cvec.loaded() || g_flag_host != 2 || !g_dump_on) return nullptr;   // a graph captured outside flag 2 bakes no store
    static thread_local CvecTap t;   // the launcher reads it on the host before launching; stores on the kernel's device
    const DevTables& d = g_dev[cur_device()];
    t.dump = d.dump; t.dsum = d.dsum; t.dcnt = d.dcnt;
    t.dsuf = d.dsuf; t.dsuf_cnt = d.dsuf_cnt; t.suf_t0 = g_suf_t0;
    return &t;
}

bool cvec_dump_read(std::vector<float>& mean_out, std::vector<float>& n2_out) {
    if (!g_cvec.loaded() || g_cvec.n_embd < 1) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.dump == nullptr || t.dsum == nullptr || t.dcnt == nullptr) return false;
    const size_t n = g_s_host.size() * (size_t) g_cvec.hc * (size_t) g_cvec.n_embd;
    const size_t cnt_n = g_s_host.size() * (size_t) g_cvec.hc;
    std::vector<float> sum(n), cnt(cnt_n);
    n2_out.resize(n);
    if (cudaMemcpy(n2_out.data(), t.dump, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(sum.data(), t.dsum, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(cnt.data(), t.dcnt, cnt_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    mean_out.resize(n);
    const size_t D = (size_t) g_cvec.n_embd;
    for (size_t i = 0; i < n; ++i) {
        const float rows = cnt[i / D];
        mean_out[i] = rows > 0.0f ? sum[i] / rows : 0.0f;
    }
    return true;
}

bool cvec_dump_read_suf(std::vector<float>& suf_out) {
    if (!g_cvec.loaded() || g_cvec.n_embd < 1 || g_suf_t0 < 0) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.dsuf == nullptr || t.dsuf_cnt == nullptr) return false;
    const size_t n = g_s_host.size() * (size_t) g_cvec.hc * (size_t) g_cvec.n_embd;
    const size_t cnt_n = g_s_host.size() * (size_t) g_cvec.hc;
    std::vector<float> sum(n), cnt(cnt_n);
    if (cudaMemcpy(sum.data(), t.dsuf, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(cnt.data(), t.dsuf_cnt, cnt_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    suf_out.resize(n);
    const size_t D = (size_t) g_cvec.n_embd;
    for (size_t i = 0; i < n; ++i) {
        const float rows = cnt[i / D];
        suf_out[i] = rows > 0.0f ? sum[i] / rows : 0.0f;
    }
    return true;
}

void cvec_dump_rowstats(int& min_out, int& max_out) {
    min_out = 0; max_out = 0;
    if (!g_cvec.loaded()) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dcnt == nullptr) return;
    const size_t cnt_n = g_s_host.size() * (size_t) g_cvec.hc;
    std::vector<float> cnt(cnt_n);
    if (cudaMemcpy(cnt.data(), t.dcnt, cnt_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    int lo = 0, hi = 0;
    for (size_t i = 0; i < cnt_n; ++i) {
        const int v = (int) cnt[i];
        if (i == 0 || v < lo) lo = v;
        if (v > hi) hi = v;
    }
    min_out = lo; max_out = hi;
}

// the ONE tag sanitizer every CVECDUMP line goes through: a tag can never carry a line break, a space, a path
// separator, or a dot out of the engine. serve/server.py's cvec_dump_tag whitelist is the gate in front of it.
std::string dump_tag_name(const std::string& tag_in, long long n) {
    std::string name = tag_in.empty() ? ("dump-" + std::to_string(n)) : tag_in;
    for (char& ch : name) if (ch == '/' || ch == '\\' || ch == ':' || ch == '\n' || ch == '\r' || ch == ' ' || ch == '.') ch = '_';
    return name;
}

void cvec_dump_emit(const char* dir, const std::string& tag_in, long long n, long long resume, bool win_used) {
    // read the three pools and gate them: an all-zero read means row n-2 was never reached (a cache hit, or the
    // prompt went through the windows); a REUSED prefix never ran the tap for its rows - dsum holds a suffix mean,
    // not the full prompt mean, and every other gate passes on it, so `resume` is the line that catches it
    std::vector<float> mean, n2;
    const bool got = !win_used && cvec_dump_read(mean, n2);
    bool any_nonzero = false, any_nonzero_n2 = false;
    for (float f : mean) if (f != 0.0f) { any_nonzero = true; break; }
    for (float f : n2) if (f != 0.0f) { any_nonzero_n2 = true; break; }
    const bool ok = got && any_nonzero && resume == 0;
    const char* reason = ok ? "ok" : (!got ? (win_used ? "windows" : "no-read") : (resume > 0 ? "resumed" : "all-zero"));
    int mn = 0, mx = 0;
    cvec_dump_rowstats(mn, mx);
    std::vector<float> suf;
    const bool got_suf = ok && cvec_dump_read_suf(suf);
    bool any_nonzero_suf = false;
    for (float f : suf) if (f != 0.0f) { any_nonzero_suf = true; break; }
    const std::string name = dump_tag_name(tag_in, n);
    bool wrote = false, wrote_n2 = false, wrote_suf = false;
    if (ok && dir != nullptr && dir[0] != '\0') {
        const std::string path = std::string(dir) + "/" + name + ".f32";
        if (FILE* fp = std::fopen(path.c_str(), "wb")) {
            wrote = std::fwrite(mean.data(), sizeof(float), mean.size(), fp) == mean.size();
            std::fclose(fp);
        }
        if (any_nonzero_n2) {   // an all-zero n-2 row (e.g. a prompt too short for row n-2) is not a capture
            const std::string path2 = std::string(dir) + "/" + name + "@n2.f32";
            if (FILE* fp = std::fopen(path2.c_str(), "wb")) {
                wrote_n2 = std::fwrite(n2.data(), sizeof(float), n2.size(), fp) == n2.size();
                std::fclose(fp);
            }
        }
        if (got_suf && any_nonzero_suf) {
            const std::string path3 = std::string(dir) + "/" + name + "@s16.f32";
            if (FILE* fp = std::fopen(path3.c_str(), "wb")) {
                wrote_suf = std::fwrite(suf.data(), sizeof(float), suf.size(), fp) == suf.size();
                std::fclose(fp);
            }
        }
    }
    const int cov = cvec_dump_coverage();
    // the CVECDUMP contract (the collection driver's oracle, tools/cvec-extract/collect.ps1): n= is the LAYER
    // count (steered.size()), not the prompt length (expectedBytes = n*hc*n_embd*4); row completeness (maxdcnt
    // == prompt_tokens-1) is gated by the DRIVER, not by ok - ok means reached & non-zero & not resumed.  A
    // reserved device name or a case-collision on the tag lands ok=1 wrote=0 / shares one file: tag uniqueness
    // is the driver's business.  Both CVECDUMP shapes (this full line and cvec_dump_emit_inactive's short one)
    // are printed here, through the same sanitizer, so a parser may take one rule for tag text.
    std::printf("CVECDUMP tag=%s file=%s ok=%d wrote=%d n2=%d suf=%d cov=%d/%lld n=%lld hc=%lld n_embd=%lld resume=%lld mindcnt=%d maxdcnt=%d reason=%s\n", name.c_str(),
                (ok && wrote) ? (name + ".f32").c_str() : "", ok ? 1 : 0, wrote ? 1 : 0, wrote_n2 ? 1 : 0,
                (got_suf && wrote_suf) ? 1 : 0,
                cov, (long long) g_cvec.steered.size(),
                (long long) g_cvec.steered.size(), (long long) g_cvec.hc, (long long) g_cvec.n_embd,
                resume, mn, mx, reason);
    std::fflush(stdout);
}

// the short form for a dump request the engine turned off (no STRATA_CVEC_DUMP, or --batch>1): the same
// `CVECDUMP tag=` prefix and sanitizer as the full line, so one parser rule reads both
void cvec_dump_emit_inactive(const std::string& tag, const char* reason) {
    const std::string name = dump_tag_name(tag, 0);
    std::printf("CVECDUMP tag=%s file= ok=0 wrote=0 reason=%s\n", name.c_str(), reason);
    std::fflush(stdout);
}

bool cvec_tables(const float** dir, const float** s, const int** on) {
    if (!g_cvec.loaded()) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) return false;
    *dir = t.dir; *s = t.s; *on = t.on;
    return true;
}

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream, int64_t t_base) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    const dim3 grid((unsigned) g_cvec.hc, (unsigned) T);
    const CvecTap* tap = cvec_dump_tap();   // one builder for the bundle, shared with the prefill launch gates
    cvec_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(R, t.dir, t.s, t.on, g_cvec.mode, layer,
                                                            (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld,
                                                            inj, inj_ld, write ? 1 : 0,
                                                            g_flag_host == 2 ? t.measure : nullptr,
                                                            tap ? *tap : CvecTap{},
                                                            g_cvec.measure_t, t_base);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
}

}  // namespace strata::kernels
