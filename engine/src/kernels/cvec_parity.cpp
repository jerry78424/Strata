// src/kernels/cvec_parity.cpp - the control vector kernel (strata/kernels/cvec.hpp) against a host reference.
//   1. project: h - s (h.v) v per stream and token, against double precision; the steered component is gone.
//   2. add: h + d.
//   3. switched off: R unchanged without a pending write; with one, R is BITWISE the write the fused read folds
//      (fused_gr_read with apply), which is what keeps a loaded-but-off vector identical to the stock engine.
//   4. a layer without a direction is untouched.

#include "strata/kernels/cvec.hpp"
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    constexpr int64_t L = 48, N = 2560, HC = 4, LR = 320, T = 5, D = HC * N;
    constexpr int64_t kLayer = 7, kOff = 3;   // steered / not steered
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // a unit direction at kLayer with a norm-2 scaled one's s = 2; nothing at kOff
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    {
        double nrm = 0.0;
        std::vector<float> v((size_t) N);
        for (auto& x : v) { x = nd(rng); nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] = (float) (v[(size_t) j] / nrm);
        s[(size_t) kLayer] = 2.0f;
    }
    std::string err;
    if (!k::cvec_upload(dir, s, /*project*/ 0, 4, 44, N, HC, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    check(k::cvec().covers(kLayer) && !k::cvec().covers(kOff) && !k::cvec().covers(45), "covers(): steered layers only");

    std::vector<float> R((size_t) (T * D)), bo((size_t) (T * N)), inj((size_t) (T * HC));
    for (auto& x : R) x = nd(rng) * 3.0f;
    for (auto& x : bo) x = nd(rng);
    for (auto& x : inj) x = nd(rng);
    float* dR = dalloc<float>(R.size());
    float* dbo = dalloc<float>(bo.size());
    float* dinj = dalloc<float>(inj.size());
    up(dbo, bo);
    up(dinj, inj);

    // ---- 1. project, no pending write
    std::printf("project\n");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0, worst_dot = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = R.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double want = h[j] - 2.0 * dot * v[j];
                    const double g = got[(size_t) (t * D + c * N + j)];
                    worst = std::fmax(worst, std::fabs(g - want));
                    after += g * v[j];
                }
                // s = 2 reflects the component: h.v -> -h.v
                worst_dot = std::fmax(worst_dot, std::fabs(after + dot));
            }
        std::printf("    max |err| %.3g, max |h'.v + h.v| %.3g\n", worst, worst_dot);
        check(worst < 1e-4, "project matches h - s (h.v) v (s = 2)");
        check(worst_dot < 1e-3, "the component along v is reflected (s = 2)");
    }
    // s = 1 removes it
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project s=1");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) after += (double) got[(size_t) (t * D + c * N + j)] * dir[(size_t) (kLayer * N + j)];
                worst = std::fmax(worst, std::fabs(after));
            }
        std::printf("    max |h'.v| %.3g\n", worst);
        check(worst < 1e-3, "s = 1 projects the direction out");
    }

    // ---- 4. a layer without a direction
    up(dR, R);
    k::cvec_apply(dR, kOff, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off layer");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "a layer without a direction is untouched");

    // ---- 3. switched off
    std::printf("switched off\n");
    k::cvec_set_enabled(false);
    check(!k::cvec_enabled(), "cvec_enabled() follows the switch");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "off, no pending write: R unchanged");
    {
        // the fused read's folded write, one token at a time, against the kernel's write-only pass
        std::vector<uint16_t> wd((size_t) (LR * D)), wu((size_t) (D * LR)), wi((size_t) (HC * D));
        std::vector<float> wn((size_t) D);
        auto bf = [&](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) (u >> 16); };
        for (auto& x : wd) x = bf(nd(rng) * 0.02f);
        for (auto& x : wu) x = bf(nd(rng) * 0.02f);
        for (auto& x : wi) x = bf(nd(rng) * 0.02f);
        for (auto& x : wn) x = 1.0f + 0.1f * nd(rng);
        uint16_t* dwd = dalloc<uint16_t>(wd.size());
        uint16_t* dwu = dalloc<uint16_t>(wu.size());
        uint16_t* dwi = dalloc<uint16_t>(wi.size());
        float* dwn = dalloc<float>(wn.size());
        up(dwd, wd); up(dwu, wu); up(dwi, wi); up(dwn, wn);
        float* lo = dalloc<float>(LR);
        float* rs = dalloc<float>(HC);
        float* inj_out = dalloc<float>(HC);
        float* mixed = dalloc<float>(N);
        float* dF = dalloc<float>(R.size());
        up(dF, R);
        for (int64_t t = 0; t < T; ++t) {
            k::FusedGrArgs a;
            a.R = dF + t * D; a.R_out = dF + t * D; a.apply = true;
            a.bo_prev = dbo + t * N; a.inj_prev = dinj + t * HC;
            a.w_norm = dwn; a.w_down = dwd; a.w_up = dwu; a.w_inject = dwi;
            a.lo = lo; a.rs = rs; a.inject_out = inj_out; a.mixed = mixed;
            k::fused_gr_read(a, nullptr);
        }
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write only");
        const auto fused = down(dF, R.size()), mine = down(dR, R.size());
        check(std::memcmp(fused.data(), mine.data(), R.size() * 4) == 0,
              "off, pending write: bitwise the fused read's folded write");
        k::cvec_set_enabled(true);
        // on, with the write: the write, then the projection (reference from the fused result)
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write+project");
        const auto both = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = fused.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                for (int64_t j = 0; j < N; ++j)
                    worst = std::fmax(worst, std::fabs(both[(size_t) (t * D + c * N + j)] - (h[j] - dot * v[j])));
            }
        std::printf("    write + project: max |err| %.3g\n", worst);
        check(worst < 1e-4, "on, pending write: the write, then the projection");
    }

    // ---- 5. measure (the conditional gate's prefill pass): flag 2 stores the dots, subtracts nothing
    std::printf("measure\n");
    {
        const int64_t tgt = 2;
        k::cvec_measure_reset();
        k::cvec_measure_set_target(tgt);
        k::cvec_set_enabled(2);
        check(!k::cvec_enabled(), "cvec_enabled() is only flag 1");
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr, 0);
        ck(cudaDeviceSynchronize(), "measure");
        {
            check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0,
                  "flag 2 leaves R untouched (nothing is subtracted)");
            std::vector<float> dots;
            check(k::cvec_measure_read(dots) && dots.size() == (size_t) L * HC, "cvec_measure_read returns n_layers * hc");
            double worst = 0.0;
            bool others_zero = true;
            const float* v = dir.data() + kLayer * N;   // s = 1 here: the stored value is the plain dot
            for (int64_t l = 0; l < L; ++l)
                for (int64_t c = 0; c < HC; ++c) {
                    const float got = dots[(size_t) (l * HC + c)];
                    if (l == kLayer) {
                        double want = 0.0;
                        const float* h = R.data() + tgt * D + c * N;
                        for (int64_t j = 0; j < N; ++j) want += (double) h[j] * v[j];
                        worst = std::fmax(worst, std::fabs(got - (float) want));
                    } else if (got != 0.0f) others_zero = false;
                }
            std::printf("    measure: max |dot - ref| %.3g\n", worst);
            check(worst < 1e-3, "the measured token's dots match the host reference per stream");
            check(others_zero, "a slot never measured reads back 0");
        }
        // with a pending write: R is the write alone (bitwise the off-with-write result), the dots are of the WRITTEN row
        float* dR2 = dalloc<float>(R.size());
        k::cvec_measure_reset();
        k::cvec_set_enabled(2);
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr, 0);
        k::cvec_set_enabled(0);
        up(dR2, R);
        k::cvec_apply(dR2, kLayer, T, D, dbo, N, dinj, HC, true, nullptr, 0);
        ck(cudaDeviceSynchronize(), "measure+write");
        {
            check(std::memcmp(down(dR, R.size()).data(), down(dR2, R.size()).data(), R.size() * 4) == 0,
                  "flag 2 with a pending write: bitwise the stock write");
            std::vector<float> dots;
            k::cvec_measure_read(dots);
            const std::vector<float> written = down(dR2, R.size());   // the written residual (named: down() returns a temporary)
            const float* w = written.data();
            double worst = 0.0;
            const float* v = dir.data() + kLayer * N;
            for (int64_t c = 0; c < HC; ++c) {
                double want = 0.0;
                const float* h = w + tgt * D + c * N;
                for (int64_t j = 0; j < N; ++j) want += (double) h[j] * v[j];
                worst = std::fmax(worst, std::fabs(dots[(size_t) (kLayer * HC + c)] - (float) want));
            }
            std::printf("    measure+write: max |dot - ref| %.3g\n", worst);
            check(worst < 1e-3, "the dots are of the written row (what the steer would have removed)");
        }
        cudaFree(dR2);
        // ---- 5b. dump (the extraction tap): flag 2 with the tap on stores the matched row's full h, nothing changes
        std::printf("dump\n");
        {
            const int64_t tgt = 2;
            const int64_t sentinel = (kLayer + 1) % L;   // left unlaunched in the coverage case below
            float* dR3 = dalloc<float>(R.size());
            k::cvec_measure_reset();
            k::cvec_dump_reset();
            k::cvec_measure_set_target(tgt);
            k::cvec_set_enabled(2);        // flag 2 BEFORE arming: cvec_dump_enable refuses to arm under any
            k::cvec_dump_enable(true);     // other flag, and the prefill launch gate reads the bundle under flag 2
            // the launch-opening mechanism itself: arming must hand out a live bundle OUTSIDE the loaded range
            // (the prefill.cpp gate is covers(l) || cvec_dump_tap(); cvec_apply launches whatever layer it is
            // handed, so without this assertion a regression that closes the bundle would keep passing below)
            check(k::cvec_dump_tap() != nullptr, "arming the tap under flag 2 opens the store bundle for every layer");
            check(k::cvec().covers(kLayer) && !k::cvec().covers(sentinel) && !k::cvec().covers(0),
                  "arming does NOT touch covers(): the loaded range is never mutated");
            up(dR3, R);
            k::cvec_apply(dR3, kLayer, T, D, dbo, N, dinj, HC, true, nullptr, 0);
            ck(cudaDeviceSynchronize(), "dump");
            std::vector<float> mean, n2;
            check(k::cvec_dump_read(mean, n2) && n2.size() == (size_t) L * HC * N && mean.size() == (size_t) L * HC * N,
                  "cvec_dump_read returns n_layers * hc * n_embd for both pools");
            const std::vector<float> written = down(dR3, R.size());   // the written residual: the tap must store exactly this
            double worst = 0.0, worst_mean = 0.0;
            bool others_zero = true;
            for (int64_t l = 0; l < L; ++l)
                for (int64_t c = 0; c < HC; ++c)
                    for (int64_t j = 0; j < N; ++j) {
                        const size_t i = (size_t) ((l * HC + c) * N + j);
                        if (l == kLayer) {
                            worst = std::fmax(worst, std::fabs(n2[i] - written[(size_t) (tgt * D + c * N + j)]));
                            double acc = 0.0;
                            for (int64_t t = 0; t < T; ++t) acc += (double) written[(size_t) (t * D + c * N + j)];
                            worst_mean = std::fmax(worst_mean, std::fabs(mean[i] - (float) (acc / (double) T)));
                        } else if (n2[i] != 0.0f || mean[i] != 0.0f) others_zero = false;
                    }
            std::printf("    dump: max |h - written| %.3g, max |mean - host mean| %.3g\n", worst, worst_mean);
            check(worst == 0.0, "the matched row's stored h equals the written residual per stream, bit for bit");
            check(worst_mean < 1e-4, "the mean pool equals the host average over every prefill row (atomic-order tolerance)");
            check(others_zero, "an unstored layer reads back 0 in both pools");
            // full coverage: with the tap armed, EVERY layer must launch and store even when the loaded
            // vector covers only kLayer; the sentinel layer stays unlaunched to prove the zero and the count.
            const std::vector<float> pre = down(dR3, R.size());   // write=false applies: R is stored as-is per layer
            k::cvec_dump_reset();
            for (int64_t l = 0; l < L; ++l)
                if (l != sentinel) k::cvec_apply(dR3, l, T, D, nullptr, 0, nullptr, 0, false, nullptr, 0);
            ck(cudaDeviceSynchronize(), "dump-cover");
            check(k::cvec_dump_coverage() == (int) L - 1, "coverage counts exactly the launched layers");
            std::vector<float> mean2, n2b;
            bool got2 = k::cvec_dump_read(mean2, n2b);
            check(got2, "read after the full-coverage dump");
            double w2 = 0.0, wm2 = 0.0;
            bool sentinel_zero = true;
            for (int64_t l = 0; l < L && got2; ++l)
                for (int64_t c = 0; c < HC; ++c)
                    for (int64_t j = 0; j < N; ++j) {
                        const size_t i = (size_t) ((l * HC + c) * N + j);
                        if (l == sentinel) { if (n2b[i] != 0.0f || mean2[i] != 0.0f) sentinel_zero = false; continue; }
                        w2 = std::fmax(w2, std::fabs(n2b[i] - pre[(size_t) (tgt * D + c * N + j)]));
                        double acc = 0.0;
                        for (int64_t t = 0; t < T; ++t) acc += (double) pre[(size_t) (t * D + c * N + j)];
                        wm2 = std::fmax(wm2, std::fabs(mean2[i] - (float) (acc / (double) T)));
                    }
            std::printf("    dump-cover: max |h - R| %.3g, max |mean - host mean| %.3g (sentinel %lld)\n", w2, wm2, (long long) sentinel);
            check(w2 == 0.0, "every launched layer stores the row bit-for-bit (full coverage under a restricted vector)");
            check(wm2 < 1e-4, "every launched layer's mean matches the host row average");
            check(sentinel_zero, "the unlaunched sentinel layer reads back 0 in both pools");
            // suffix window + row-count integrity: the last-K rows get their own pool, and every
            // launched (layer, stream) counter must hold exactly the T prompt rows
            k::cvec_dump_reset();
            std::vector<float> suf0;
            check(!k::cvec_dump_read_suf(suf0), "reset leaves the suffix window disarmed");
            k::cvec_dump_set_suffix(T - 3);
            for (int64_t l = 0; l < L; ++l)
                k::cvec_apply(dR3, l, T, D, nullptr, 0, nullptr, 0, false, nullptr, 0);
            ck(cudaDeviceSynchronize(), "dump-suf");
            check(k::cvec_dump_coverage() == (int) L, "full launch coverage with the suffix window armed");
            int mn = -1, mx = -1;
            k::cvec_dump_rowstats(mn, mx);
            check(mn == (int) T && mx == (int) T, "rowstats: every (layer, stream) counted exactly the T prompt rows");
            std::vector<float> suf;
            check(k::cvec_dump_read_suf(suf) && suf.size() == (size_t) L * HC * N, "the suffix pool reads back at full size");
            double ws = 0.0;
            for (int64_t l = 0; l < L; ++l)
                for (int64_t c = 0; c < HC; ++c)
                    for (int64_t j = 0; j < N; ++j) {
                        const size_t i = (size_t) ((l * HC + c) * N + j);
                        double acc = 0.0;
                        for (int64_t t = T - 3; t < T; ++t) acc += (double) pre[(size_t) (t * D + c * N + j)];
                        ws = std::fmax(ws, std::fabs(suf[i] - (float) (acc / 3.0)));
                    }
            std::printf("    dump-suf: max |suf - host last-3 mean| %.3g\n", ws);
            check(ws < 1e-4, "the suffix pool equals the host average over the last 3 rows only");
            cudaFree(dR3);
            k::cvec_dump_enable(false);
            check(k::cvec_dump_tap() == nullptr, "disabling the tap closes the store bundle");
            check(k::cvec().covers(kLayer) && !k::cvec().covers(sentinel) && !k::cvec().covers(0),
                  "the loaded steering range is exactly what it was before arming (never mutated)");
        }
        k::cvec_measure_set_target(-1);
        k::cvec_set_enabled(1);   // back to the steered default the add section expects
    }

    // ---- 2. add
    std::printf("add\n");
    for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] *= 0.1f;   // d = 0.1 v, s = 1
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, /*add*/ 1, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "add");
    {
        const auto got = down(dR, R.size());
        bool same = true;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c)
                for (int64_t j = 0; j < N; ++j) {
                    const size_t i = (size_t) (t * D + c * N + j);
                    same = same && got[i] == R[i] + dir[(size_t) (kLayer * N + j)];
                }
        check(same, "add is h + d in every stream (bitwise)");
    }
    k::cvec_set_enabled(2);
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "add, flag 2");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "flag 2 in add mode does nothing");

    // ---- 6. the q36 seam's tap shape: hc = 1 (single residual stream), write = false (the residual is read as-is),
    //         and the final prompt row left OUT so the mean is over rows 0..n-2 and dcnt == n-1 - exactly what
    //         q36_engine.cu's post-MoE seam hands cvec_apply and what the CVECDUMP row-count gate expects.  The
    //         hc = 4 cases above never exercise a single-stream upload, so this is the q36-specific pin.
    std::printf("q36 tap (hc=1)\n");
    {
        constexpr int64_t QL = 6, QN = 128, Qn = 20;   // layers, hidden, prompt rows; the seam taps rows 0..Qn-2
        const int64_t tap_rows = Qn - 1;               // the seam's clamp: the final row (Qn-1) is excluded
        std::normal_distribution<float> qnd(0.0f, 1.0f);
        std::vector<float> qdir((size_t) (QL * QN)), qs((size_t) QL, 1.0f);
        for (auto& x : qdir) x = qnd(rng);
        std::string qerr;
        if (!k::cvec_upload(qdir, qs, /*project*/ 0, 1, (int) QL - 1, QN, /*hc*/ 1, qerr)) {
            std::fprintf(stderr, "%s\n", qerr.c_str()); return 2;
        }
        check(k::cvec().hc == 1, "the q36 tap uploads at hc = 1 (single residual stream)");
        std::vector<float> QR((size_t) (Qn * QN));
        for (auto& x : QR) x = qnd(rng) * 2.0f;
        float* dQR = dalloc<float>(QR.size()); up(dQR, QR);
        k::cvec_measure_reset();
        k::cvec_dump_reset();
        k::cvec_measure_set_target(Qn - 2);   // the gate row (n-2) the @n2 file records
        k::cvec_set_enabled(2);
        k::cvec_dump_enable(true);
        check(k::cvec_dump_tap() != nullptr, "armed under flag 2 at hc = 1 opens the store bundle");
        for (int64_t l = 0; l < QL; ++l)
            k::cvec_apply(dQR, l, (int) tap_rows, QN, nullptr, 0, nullptr, 0, false, nullptr, 0);
        ck(cudaDeviceSynchronize(), "q36 tap");
        int mn = -1, mx = -1;
        k::cvec_dump_rowstats(mn, mx);
        check(mn == (int) tap_rows && mx == (int) tap_rows, "rowstats: every layer counted the tapped rows (dcnt == n-1)");
        check(k::cvec_dump_coverage() == (int) QL, "coverage: every main layer stored under the hc = 1 tap");
        std::vector<float> mean, n2;
        check(k::cvec_dump_read(mean, n2) && n2.size() == (size_t) QL * QN && mean.size() == (size_t) QL * QN,
              "cvec_dump_read returns n_layers * 1 * n_embd at hc = 1");
        double wn = 0.0, wm = 0.0;
        for (int64_t l = 0; l < QL; ++l)
            for (int64_t j = 0; j < QN; ++j) {
                const size_t i = (size_t) (l * QN + j);
                wn = std::fmax(wn, std::fabs(n2[i] - QR[(size_t) ((Qn - 2) * QN + j)]));
                double acc = 0.0;
                for (int64_t t = 0; t < tap_rows; ++t) acc += (double) QR[(size_t) (t * QN + j)];
                wm = std::fmax(wm, std::fabs(mean[i] - (float) (acc / (double) tap_rows)));
            }
        std::printf("    q36 tap: max |n2 - R[n-2]| %.3g, max |mean - host| %.3g\n", wn, wm);
        check(wn == 0.0, "the @n2 row is R[n-2] bit for bit (single stream)");
        check(wm < 1e-4, "the mean pool is the host average over rows 0..n-2 (final row excluded)");
        // the suffix window [n-16, n-2] (the decision tail the collect @s16 file consumes)
        k::cvec_dump_reset();
        k::cvec_dump_set_suffix(Qn - 16);
        for (int64_t l = 0; l < QL; ++l)
            k::cvec_apply(dQR, l, (int) tap_rows, QN, nullptr, 0, nullptr, 0, false, nullptr, 0);
        ck(cudaDeviceSynchronize(), "q36 tap suf");
        std::vector<float> suf;
        check(k::cvec_dump_read_suf(suf) && suf.size() == (size_t) QL * QN, "the suffix pool reads back at full size (hc = 1)");
        double ws = 0.0;
        for (int64_t l = 0; l < QL; ++l)
            for (int64_t j = 0; j < QN; ++j) {
                const size_t i = (size_t) (l * QN + j);
                double acc = 0.0;
                for (int64_t t = Qn - 16; t < Qn - 1; ++t) acc += (double) QR[(size_t) (t * QN + j)];
                ws = std::fmax(ws, std::fabs(suf[i] - (float) (acc / (double) ((Qn - 1) - (Qn - 16)))));
            }
        check(ws < 1e-4, "the suffix pool is the host average over [n-16, n-2] only");
        // fail-before: a layer the seam never reaches must read back 0 and make coverage SHORT, not a full-size zero
        k::cvec_dump_reset();
        k::cvec_measure_set_target(Qn - 2);
        const int64_t qsentinel = QL / 2;
        for (int64_t l = 0; l < QL; ++l)
            if (l != qsentinel) k::cvec_apply(dQR, l, (int) tap_rows, QN, nullptr, 0, nullptr, 0, false, nullptr, 0);
        ck(cudaDeviceSynchronize(), "q36 fail-before");
        check(k::cvec_dump_coverage() == (int) QL - 1, "fail-before: an unlaunched layer makes coverage short, not full-size-zero");
        std::vector<float> fmean, fn2;
        k::cvec_dump_read(fmean, fn2);
        bool sent_zero = true;
        for (int64_t j = 0; j < QN; ++j) { const size_t i = (size_t) (qsentinel * QN + j); if (fn2[i] != 0.0f || fmean[i] != 0.0f) sent_zero = false; }
        check(sent_zero, "fail-before: the unlaunched layer reads back 0 in both pools");
        cudaFree(dQR);
        k::cvec_dump_enable(false);
        check(k::cvec_dump_tap() == nullptr, "disabling the tap closes the store bundle (hc = 1)");
        k::cvec_measure_set_target(-1);
        k::cvec_set_enabled(1);
    }

    // ---- 7. the q36 seam's STEERING shape: the same hc = 1 single-stream upload, but flag 1 + write = false is what
    //         q36_engine.cu's seam launches on the graph-captured decode (T = 1) and the eager prefill to APPLY a
    //         loaded vector.  The hc = 4 project case above never pins a single-stream apply and the tap case is flag 2
    //         only; this is the q36 steering pin, with the two fail-befores the seam's flag / covers gate rests on.
    std::printf("q36 steering (hc=1)\n");
    {
        constexpr int64_t SL = 6, SN = 128, Sn = 4;   // layers, hidden, rows (a T = 1 decode and a short prefill both hit this)
        std::normal_distribution<float> snd(0.0f, 1.0f);
        std::vector<float> sdir((size_t) (SL * SN), 0.0f), ss((size_t) SL, 0.0f);
        std::vector<float> v((size_t) SN);
        double nrm = 0.0;
        for (auto& x : v) { x = snd(rng); nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        const int64_t scover = 3, soff = 0;           // first = 1, last = SL - 1 -> layer 0 and layer >= SL are out
        for (int64_t j = 0; j < SN; ++j) sdir[(size_t) (scover * SN + j)] = (float) (v[(size_t) j] / nrm);
        ss[(size_t) scover] = 1.0f;                   // s = 1 removes the component along v
        std::string serr;
        if (!k::cvec_upload(sdir, ss, /*project*/ 0, 1, (int) SL - 1, SN, /*hc*/ 1, serr)) { std::fprintf(stderr, "%s\n", serr.c_str()); return 2; }
        check(k::cvec().covers(scover) && !k::cvec().covers(soff) && !k::cvec().covers(SL), "q36 steering: covers() gates the loaded range only");
        std::vector<float> SR((size_t) (Sn * SN));
        for (auto& x : SR) x = snd(rng) * 3.0f;
        float* dSR = dalloc<float>(SR.size());
        up(dSR, SR);
        k::cvec_set_enabled(1);
        k::cvec_apply(dSR, scover, (int) Sn, SN, nullptr, 0, nullptr, 0, false, nullptr, 0);
        ck(cudaDeviceSynchronize(), "q36 steer");
        {
            const auto got = down(dSR, SR.size());
            double worst_after = 0.0, worst_change = 0.0;
            for (int64_t t = 0; t < Sn; ++t) {
                const float* h = SR.data() + t * SN;
                double after = 0.0;
                for (int64_t j = 0; j < SN; ++j) {
                    worst_change = std::fmax(worst_change, std::fabs((double) got[(size_t) (t * SN + j)] - h[j]));
                    after += (double) got[(size_t) (t * SN + j)] * v[(size_t) j];
                }
                worst_after = std::fmax(worst_after, std::fabs(after));   // s = 1 -> h'.v == 0
            }
            std::printf("    q36 steering: max |h'.v| %.3g, max row change %.3g\n", worst_after, worst_change);
            check(worst_after < 1e-3, "q36 steering: flag 1 projects the direction out (h'.v = 0)");
            check(worst_change > 1e-3, "q36 steering: the steered row actually CHANGED (the apply is not a no-op)");
        }
        // fail-before: flag 0 must leave the row BIT-IDENTICAL (an apply that ignored the flag would fail this)
        up(dSR, SR);
        k::cvec_set_enabled(0);
        k::cvec_apply(dSR, scover, (int) Sn, SN, nullptr, 0, nullptr, 0, false, nullptr, 0);
        ck(cudaDeviceSynchronize(), "q36 steer off");
        check(std::memcmp(down(dSR, SR.size()).data(), SR.data(), SR.size() * 4) == 0, "fail-before: flag 0 leaves the steered row bit-identical");
        // fail-before: an UNCOVERED layer must be untouched under flag 1 (a gate on the flag alone, ignoring covers(), fails)
        up(dSR, SR);
        k::cvec_set_enabled(1);
        k::cvec_apply(dSR, soff, (int) Sn, SN, nullptr, 0, nullptr, 0, false, nullptr, 0);
        ck(cudaDeviceSynchronize(), "q36 steer uncovered");
        check(std::memcmp(down(dSR, SR.size()).data(), SR.data(), SR.size() * 4) == 0, "fail-before: an uncovered layer is untouched under flag 1");
        cudaFree(dSR);
    }

    // ---- 8. graph-replay: a cvec_apply launch BAKED into a CUDA graph reads the flag at REPLAY, not at capture - the
    //         property q36_engine.cu's seam leans on (it gates the launch on covers(l), never on the flag, so the
    //         captured decode graph carries the launch and toggles steering per request without recapture).  The direct
    //         parity above never captured a graph, so this is the capture-baked-state class it structurally cannot see.
    std::printf("q36 steering graph-replay (hc=1)\n");
    {
        constexpr int64_t GL = 6, GN = 128, Gn = 4;
        std::normal_distribution<float> gnd(0.0f, 1.0f);
        std::vector<float> gdir((size_t) (GL * GN), 0.0f), gs((size_t) GL, 0.0f);
        std::vector<float> v((size_t) GN);
        double nrm = 0.0;
        for (auto& x : v) { x = gnd(rng); nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        const int64_t gcover = 2;
        for (int64_t j = 0; j < GN; ++j) gdir[(size_t) (gcover * GN + j)] = (float) (v[(size_t) j] / nrm);
        gs[(size_t) gcover] = 1.0f;
        std::string gerr;
        if (!k::cvec_upload(gdir, gs, /*project*/ 0, 1, (int) GL - 1, GN, /*hc*/ 1, gerr)) { std::fprintf(stderr, "%s\n", gerr.c_str()); return 2; }
        std::vector<float> GR((size_t) (Gn * GN));
        for (auto& x : GR) x = gnd(rng) * 3.0f;
        float* dGR = dalloc<float>(GR.size());
        cudaStream_t cs = nullptr;
        ck(cudaStreamCreate(&cs), "graph stream");
        // capture the launch under flag 0: the host gate is covers() only, so the launch is baked regardless of the flag
        k::cvec_set_enabled(0);
        ck(cudaDeviceSynchronize(), "flag 0 before capture");
        up(dGR, GR);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begin capture");
        k::cvec_apply(dGR, gcover, (int) Gn, GN, nullptr, 0, nullptr, 0, false, cs, 0);
        ck(cudaStreamEndCapture(cs, &graph), "end capture");
        ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        ck(cudaGraphDestroy(graph), "destroy graph");
        // replay the SAME graph under flag 1: the baked launch must steer now (the flag is read at replay)
        up(dGR, GR);
        k::cvec_set_enabled(1);
        ck(cudaDeviceSynchronize(), "flag 1 before replay");
        ck(cudaGraphLaunch(exec, cs), "replay under flag 1");
        ck(cudaStreamSynchronize(cs), "replay sync 1");
        {
            const auto got = down(dGR, GR.size());
            double worst_change = 0.0, worst_after = 0.0;
            for (int64_t t = 0; t < Gn; ++t) {
                const float* h = GR.data() + t * GN;
                double after = 0.0;
                for (int64_t j = 0; j < GN; ++j) {
                    worst_change = std::fmax(worst_change, std::fabs((double) got[(size_t) (t * GN + j)] - h[j]));
                    after += (double) got[(size_t) (t * GN + j)] * v[(size_t) j];
                }
                worst_after = std::fmax(worst_after, std::fabs(after));
            }
            std::printf("    q36 graph-replay: max row change %.3g, max |h'.v| %.3g\n", worst_change, worst_after);
            check(worst_change > 1e-3, "graph-replay: the baked launch steers when the flag flips to 1 at replay");
            check(worst_after < 1e-3, "graph-replay: the replayed steer projects the direction out (h'.v = 0)");
        }
        // fail-before: the SAME baked graph under flag 0 must leave R bit-identical - the flag, not the baked launch,
        // decides; a flag read at capture time would have steered here too
        up(dGR, GR);
        k::cvec_set_enabled(0);
        ck(cudaDeviceSynchronize(), "flag 0 before replay");
        ck(cudaGraphLaunch(exec, cs), "replay under flag 0");
        ck(cudaStreamSynchronize(cs), "replay sync 0");
        check(std::memcmp(down(dGR, GR.size()).data(), GR.data(), GR.size() * 4) == 0, "fail-before: the same graph under flag 0 leaves R bit-identical");
        cudaGraphExecDestroy(exec);
        cudaStreamDestroy(cs);
        cudaFree(dGR);
    }

    std::printf(g_fail ? "cvec_parity: %d FAILED\n" : "cvec_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
