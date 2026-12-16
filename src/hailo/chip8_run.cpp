// Chip-rate circulant acquisition on the Hailo-8 at 8 MHz, on the decimated IF data of Pocket SDR
// (dec_dump: the samples that bench_sdr_acq searches), all 32 PRNs per search.
//   chip8_run <hef 32 PRNs, 4 phases> <dump file> <nseg> <out.txt> [threads] [reps]
// Grid as Pocket SDR: 21 bins (fds of the dump, around fi), 20 ms non-coherent, 8 sub-chip phases (1/8 chip,
// 8184 code-phase hypotheses against 8000 samples): the network computes 4 phases per frame, so a search is
// two frames (phases 0,2,4,6 and 1,3,5,7) submitted back to back.
// Output: one line per PRN and segment in the format of bench_sdr_acq -o (sig prn found cn0 bin code fd
// coff(ms) Pmax hash seg), found = C/N0 >= 34 dB-Hz (Pocket SDR THRES_CN0_L); timing on stderr.
// Preparation (default, paper since 2026-12-10) in the order of the method: remove the IF per sample, integrate over
// the chips of the 8 phases once, then wipe off each Doppler bin at the chip centres. CHIP_PREP=0 selects the earlier
// preparation (wipe-off of IF + Doppler per sample for every bin, then integration per bin; logs before 2026-12-10).
#include <arm_neon.h>
#include <hailo/hailort.hpp>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <algorithm>
#include <chrono>
#include <thread>
#include <vector>
using namespace hailort;
#define KD 20   // dwells stored per segment in the dump
static int K = KD;   // dwells searched (env CHIP_K, network compiled for K)
#define NB 21
#define NPH 4   // phases per frame
#define NS 8    // phases per search
#define NC 1023
#define L 93
#define W 11
static int P = 32;   // PRNs of the network, from its output size
static double now() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
struct Seg { double fs, fi; int N; std::vector<float> fds; std::vector<int8_t> iq; };
static bool read_seg(FILE *f, Seg &s) {
    double h[3]; int n;
    if (fread(h, 8, 3, f) != 3 || fread(&n, 4, 1, f) != 1) return false;
    s.fs = h[0]; s.fi = h[1]; s.N = (int)h[2]; s.fds.resize(n);
    if (fread(s.fds.data(), 4, n, f) != (size_t)n) return false;
    s.iq.resize((size_t)2 * s.N * KD);
    return fread(s.iq.data(), 1, s.iq.size(), f) == s.iq.size();
}
int main(int argc, char **argv) {
    if (argc < 5) return 2;
    if (getenv("CHIP_K")) K = atoi(getenv("CHIP_K"));
    const int nseg = atoi(argv[3]), nt = argc > 5 ? atoi(argv[5]) : 4, reps = argc > 6 ? atoi(argv[6]) : 1;
    auto vdev = VDevice::create().expect("vdevice"); auto im = vdev->create_infer_model(argv[1]).expect("model"); im->set_batch_size(1);
    auto in0 = im->input().expect("in"); hailo_quant_info_t qi = in0.get_quant_infos().front(); in0.set_format_type(HAILO_FORMAT_TYPE_UINT8);
    auto oo = im->output().expect("out"); oo.set_format_type(oo.format().type); hailo_quant_info_t qo = oo.get_quant_infos().front();
    const size_t isz = in0.get_frame_size(), osz = oo.get_frame_size(); const bool o16 = oo.format().type == HAILO_FORMAT_TYPE_UINT16;
    P = (int)(osz / ((size_t)NPH * NB * NC * (o16 ? 2 : 1)));
    if ((size_t)NPH * NB * K * 2 * NC != isz) { fprintf(stderr, "input size mismatch\n"); return 3; }
    auto cim = im->configure().expect("configure");
    auto alp = [](size_t n) { return (uint8_t *)aligned_alloc(16384, (n + 16383) / 16384 * 16384); };
    uint8_t *in[2] = {alp(isz), alp(isz)}, *out[2] = {alp(osz), alp(osz)};
    const int zp = (int)qi.qp_zp;
    FILE *f = fopen(argv[2], "rb"), *fo = fopen(argv[4], "w"); if (!f || !fo) return 4;
    std::vector<Seg> segs(nseg); for (int g = 0; g < nseg; g++) if (!read_seg(f, segs[g])) { fprintf(stderr, "short dump\n"); return 5; }
    fclose(f);
    const int N = segs[0].N; const double fs = segs[0].fs, cpc = (double)N / NC;   // samples per chip
    // chip boundaries of the 8 phases (fractional), carrier tables of the 21 bins
    std::vector<int> i0((size_t)NS * (NC + 1)); std::vector<float> fr((size_t)NS * (NC + 1));
    for (int s = 0; s < NS; s++) for (int m = 0; m <= NC; m++) { double a = (m + s / (double)NS) * cpc; i0[s * (NC + 1) + m] = (int)floor(a); fr[s * (NC + 1) + m] = (float)(a - floor(a)); }
    std::vector<float> ct((size_t)NB * N), st((size_t)NB * N); double tab_fi = 1e30;
    const bool v2 = !(getenv("CHIP_PREP") && atoi(getenv("CHIP_PREP")) == 0);   // default: method order (CHIP_PREP=0: old)
    std::vector<float> cf(N), sf(N), dc((size_t)NS * NB * NC), ds((size_t)NS * NB * NC);   // v2: IF per sample, Doppler at chip centres
    const float cscale = (float)(1.0 / sqrt(cpc));   // chip integrals keep the RMS of 32 of the samples
    std::vector<double> tp, th, tk, tt, tc;
    auto cpu = [] { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + t.tv_nsec * 1e-9; };
    for (int rep = 0; rep < reps; rep++)
    for (int g = 0; g < nseg; g++) {
        Seg &sg = segs[g];
        if (sg.fi != tab_fi) {
            for (int b = 0; b < NB; b++) for (int n = 0; n < N; n++) { double w = 2 * M_PI * (sg.fi + sg.fds[b]) * n / fs; ct[(size_t)b * N + n] = (float)cos(w); st[(size_t)b * N + n] = (float)sin(w); }
            for (int n = 0; n < N; n++) { double w = 2 * M_PI * sg.fi * n / fs; cf[n] = (float)cos(w); sf[n] = (float)sin(w); }
            for (int s = 0; s < NS; s++) for (int b = 0; b < NB; b++) for (int m = 0; m < NC; m++) {
                double c = (m + s / (double)NS + 0.5) * cpc - 0.5, w = 2 * M_PI * sg.fds[b] * c / fs;
                dc[((size_t)s * NB + b) * NC + m] = (float)cos(w); ds[((size_t)s * NB + b) * NC + m] = (float)sin(w); }
            tab_fi = sg.fi;
        }
        double t0 = now(), c0 = cpu();
        double e = 0; for (size_t i = 0; i < sg.iq.size(); i++) e += (double)sg.iq[i] * sg.iq[i];
        const float gain = (float)(32.0 / sqrt(e / sg.iq.size() + 1e-12));
        auto work = [&](int id) {
            std::vector<float> r(N), im_(N); std::vector<int16_t> yr(N + 8), yi(N + 8); std::vector<int32_t> pr(2 * N + 32), pi(2 * N + 32);
            std::vector<float> br(NC + 4), bi(NC + 4);
            for (int k = id; k < K; k += nt) {
                const int8_t *x = sg.iq.data() + (size_t)2 * N * k;
                for (int n = 0; n < N; n++) { r[n] = x[2 * n] * gain; im_[n] = x[2 * n + 1] * gain; }
                for (int b = 0; b < NB; b++) {
                    const float *c = ct.data() + (size_t)b * N, *sn = st.data() + (size_t)b * N;
                    int n = 0;
                    for (; n + 4 <= N; n += 4) {   // y = x e^{-j w n}
                        float32x4_t r0 = vld1q_f32(&r[n]), i0v = vld1q_f32(&im_[n]), c0 = vld1q_f32(c + n), s0 = vld1q_f32(sn + n);
                        float32x4_t a0 = vfmaq_f32(vmulq_f32(r0, c0), i0v, s0), d0 = vfmsq_f32(vmulq_f32(i0v, c0), r0, s0);
                        int16x4_t qa = vqmovn_s32(vcvtnq_s32_f32(a0)), qd = vqmovn_s32(vcvtnq_s32_f32(d0));
                        vst1_s16(&yr[n], vmax_s16(vmin_s16(qa, vdup_n_s16(127)), vdup_n_s16(-127)));
                        vst1_s16(&yi[n], vmax_s16(vmin_s16(qd, vdup_n_s16(127)), vdup_n_s16(-127)));
                    }
                    for (; n < N; n++) {
                        float a = r[n] * c[n] + im_[n] * sn[n], d = im_[n] * c[n] - r[n] * sn[n];
                        int qa = (int)lrintf(a), qd = (int)lrintf(d); yr[n] = std::max(-127, std::min(127, qa)); yi[n] = std::max(-127, std::min(127, qd));
                    }
                    int32_t ar = 0, ai = 0; pr[0] = pi[0] = 0;
                    for (int s = 0; s < N; s++) { ar += yr[s]; ai += yi[s]; pr[s + 1] = ar; pi[s + 1] = ai; }
                    for (int s = 1; s <= N + 16; s++) { pr[N + s] = pr[N] + pr[s]; pi[N + s] = pi[N] + pi[s]; }
                    for (int s = 0; s < NS; s++) {
                        const int pass = s % 2, ph = s / 2;
                        uint8_t *q0 = in[pass] + ((((size_t)ph * NB + b) * K + k) * 2) * NC, *q1 = q0 + NC;
                        const int *I0 = i0.data() + (size_t)s * (NC + 1); const float *F = fr.data() + (size_t)s * (NC + 1);
                        for (int j = 0; j <= NC; j++) { const int a = I0[j], am = a % N; br[j] = (float)pr[a] + F[j] * yr[am]; bi[j] = (float)pi[a] + F[j] * yi[am]; }
                        for (int j = 0; j < NC; j++) {
                            int vr = (int)lrintf(cscale * (br[j + 1] - br[j])), vi = (int)lrintf(cscale * (bi[j + 1] - bi[j]));
                            vr = vr > 127 ? 127 : (vr < -127 ? -127 : vr); vi = vi > 127 ? 127 : (vi < -127 ? -127 : vi);
                            q0[j] = (uint8_t)(vr + zp); q1[j] = (uint8_t)(vi + zp);
                        }
                    }
                }
            }
        };
        auto work2 = [&](int id) {
            std::vector<int16_t> yr(N + 8), yi(N + 8); std::vector<int32_t> pr(2 * N + 32), pi(2 * N + 32);
            std::vector<float> br(NC + 4), bi(NC + 4), zr(NC + 8, 0.f), zi(NC + 8, 0.f);
            const float32x4_t g4 = vdupq_n_f32(gain);
            for (int k = id; k < K; k += nt) {
                const int8_t *x = sg.iq.data() + (size_t)2 * N * k;
                int n = 0;
                for (; n + 4 <= N; n += 4) {   // IF removal per sample: y = g x e^{-j w_IF n}, int16
                    int8x8_t xv = vld1_s8(x + 2 * n); int16x8_t x16 = vmovl_s8(xv);
                    int16x4x2_t de = vuzp_s16(vget_low_s16(x16), vget_high_s16(x16));
                    float32x4_t r0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(de.val[0])), g4), i0v = vmulq_f32(vcvtq_f32_s32(vmovl_s16(de.val[1])), g4);
                    float32x4_t c0 = vld1q_f32(&cf[n]), s0 = vld1q_f32(&sf[n]);
                    float32x4_t a0 = vfmaq_f32(vmulq_f32(r0, c0), i0v, s0), d0 = vfmsq_f32(vmulq_f32(i0v, c0), r0, s0);
                    vst1_s16(&yr[n], vqmovn_s32(vcvtnq_s32_f32(a0))); vst1_s16(&yi[n], vqmovn_s32(vcvtnq_s32_f32(d0)));
                }
                for (; n < N; n++) {
                    float r = x[2 * n] * gain, i = x[2 * n + 1] * gain;
                    yr[n] = (int16_t)lrintf(r * cf[n] + i * sf[n]); yi[n] = (int16_t)lrintf(i * cf[n] - r * sf[n]);
                }
                int32_t ar = 0, ai = 0; pr[0] = pi[0] = 0;   // prefix sums, once per dwell
                for (int s = 0; s < N; s++) { ar += yr[s]; ai += yi[s]; pr[s + 1] = ar; pi[s + 1] = ai; }
                for (int s = 1; s <= N + 16; s++) { pr[N + s] = pr[N] + pr[s]; pi[N + s] = pi[N] + pi[s]; }
                for (int s = 0; s < NS; s++) {
                    const int pass = s % 2, ph = s / 2;
                    const int *I0 = i0.data() + (size_t)s * (NC + 1); const float *F = fr.data() + (size_t)s * (NC + 1);
                    for (int j = 0; j <= NC; j++) { const int a = I0[j], am = a % N; br[j] = (float)pr[a] + F[j] * yr[am]; bi[j] = (float)pi[a] + F[j] * yi[am]; }
                    for (int j = 0; j < NC; j++) { zr[j] = cscale * (br[j + 1] - br[j]); zi[j] = cscale * (bi[j + 1] - bi[j]); }
                    for (int b = 0; b < NB; b++) {   // Doppler wipe-off at the chip centres
                        uint8_t *q0 = in[pass] + ((((size_t)ph * NB + b) * K + k) * 2) * NC, *q1 = q0 + NC;
                        const float *C = dc.data() + ((size_t)s * NB + b) * NC, *Sn = ds.data() + ((size_t)s * NB + b) * NC;
                        const int32x4_t lo = vdupq_n_s32(-127), hi = vdupq_n_s32(127), z4 = vdupq_n_s32(zp);
                        int j = 0;
                        for (; j + 8 <= NC; j += 8) {
                            int16x4_t hr[2], hm[2];
                            for (int h = 0; h < 2; h++) {
                                float32x4_t a = vld1q_f32(&zr[j + 4 * h]), bq = vld1q_f32(&zi[j + 4 * h]), c = vld1q_f32(C + j + 4 * h), sn = vld1q_f32(Sn + j + 4 * h);
                                float32x4_t vr = vfmaq_f32(vmulq_f32(a, c), bq, sn), vi = vfmsq_f32(vmulq_f32(bq, c), a, sn);
                                int32x4_t ir = vaddq_s32(vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vr), hi), lo), z4);
                                int32x4_t ii = vaddq_s32(vmaxq_s32(vminq_s32(vcvtnq_s32_f32(vi), hi), lo), z4);
                                hr[h] = vmovn_s32(ir); hm[h] = vmovn_s32(ii);
                            }
                            vst1_u8(q0 + j, vqmovun_s16(vcombine_s16(hr[0], hr[1]))); vst1_u8(q1 + j, vqmovun_s16(vcombine_s16(hm[0], hm[1])));
                        }
                        for (; j < NC; j++) {
                            int vr = (int)lrintf(zr[j] * C[j] + zi[j] * Sn[j]), vi = (int)lrintf(zi[j] * C[j] - zr[j] * Sn[j]);
                            vr = vr > 127 ? 127 : (vr < -127 ? -127 : vr); vi = vi > 127 ? 127 : (vi < -127 ? -127 : vi);
                            q0[j] = (uint8_t)(vr + zp); q1[j] = (uint8_t)(vi + zp);
                        }
                    }
                }
            }
        };
        if (v2) { std::vector<std::thread> v; for (int q = 1; q < nt; q++) v.emplace_back(work2, q); work2(0); for (auto &t : v) t.join(); }
        else { std::vector<std::thread> v; for (int q = 1; q < nt; q++) v.emplace_back(work, q); work(0); for (auto &t : v) t.join(); }
        double t1 = now();
        auto b0 = cim.create_bindings().expect("bind"); b0.input()->set_buffer(MemoryView(in[0], isz)); b0.output()->set_buffer(MemoryView(out[0], osz));
        auto b1 = cim.create_bindings().expect("bind"); b1.input()->set_buffer(MemoryView(in[1], isz)); b1.output()->set_buffer(MemoryView(out[1], osz));
        auto j0 = cim.run_async(std::vector<ConfiguredInferModel::Bindings>{b0}).expect("run");
        auto j1 = cim.run_async(std::vector<ConfiguredInferModel::Bindings>{b1}).expect("run");
        if (j0.wait(std::chrono::milliseconds(60000)) != HAILO_SUCCESS || j1.wait(std::chrono::milliseconds(60000)) != HAILO_SUCCESS) return 6;
        double t2 = now();
        struct res { float cn0, pw; int bin, tau; }; std::vector<res> R(P); const int C = P * L, rw = NPH * NB;
        auto pk = [&](int id) {
            for (int p = id; p < P; p += nt) {
                float mx = -1; double sum = 0; int bt = 0, bb = 0, bs = 0;
                for (int pass = 0; pass < 2; pass++)
                    for (int rr = 0; rr < rw; rr++) for (int w = 0; w < W; w++) {
                        const uint8_t *q8 = out[pass] + ((size_t)rr * W + w) * C * (o16 ? 2 : 1) + (size_t)p * L * (o16 ? 2 : 1);
                        for (int s = 0; s < L; s++) { float v = o16 ? ((const uint16_t *)q8)[s] : q8[s]; sum += v; if (v > mx) { mx = v; bt = w * L + s; bb = rr % NB; bs = 2 * (rr / NB) + pass; } }
                    }
                const double cnt = 2.0 * rw * NC, mean = sum / cnt - qo.qp_zp, pw = mx - qo.qp_zp;
                const int tau = (int)(llround((bt + bs / (double)NS) * cpc - 0.5) % N);
                R[p] = {(float)(10 * log10(std::max((pw - mean) / mean, 1e-9) * 1000)), (float)pw, bb, (tau + N) % N};
            }
        };
        { std::vector<std::thread> v; for (int q = 1; q < nt; q++) v.emplace_back(pk, q); pk(0); for (auto &t : v) t.join(); }
        double t3 = now(); tc.push_back((cpu() - c0) * 1e3);
        if (rep == 0)
            for (int p = 0; p < P; p++)
                fprintf(fo, "%-6s %3d %d %5.1f %4d %6d %9.2f %.7f %.6e %016llx %d\n", "L1CA", p + 1, R[p].cn0 >= 34.0 ? 1 : 0, R[p].cn0,
                        R[p].bin, R[p].tau, sg.fds[R[p].bin], R[p].tau / fs * 1e3, R[p].pw, 0ULL, g);
        tp.push_back((t1 - t0) * 1e3); th.push_back((t2 - t1) * 1e3); tk.push_back((t3 - t2) * 1e3); tt.push_back((t3 - t0) * 1e3);
    }
    fclose(fo);
    auto mean = [](const std::vector<double> &v) { double s = 0; for (double x : v) s += x; return s / v.size(); };
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    fprintf(stderr, "CPU time per search: mean %.2f ms\n", mean(tc));
    fprintf(stderr, "%d PRNs per search, %zu searches: prepare %.2f, Hailo (2 frames) %.2f, peak %.2f, total mean %.2f median %.2f ms = %.3f ms/PRN (mean)\n",
            P, tt.size(), mean(tp), mean(th), mean(tk), mean(tt), med(tt), mean(tt) / P);
    return 0;
}
