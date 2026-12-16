// Monte Carlo on the Hailo-8: the int16 signals of gnss_hmx_eval roc (GNSS_EVAL_DUMP, 8 MHz, no IF) searched by the
// chip-rate network (32 PRNs, 4 phases per frame, two frames for 8 phases, 21 bins of 500 Hz from -5000 Hz).
// Preparation as chip8_run (chip sums of the 8 phases once, Doppler at the chip centres, int8), statistic Lambda1 =
// peak / largest power of the same bin more than one chip (circular) from the peak, from the 8-bit power grids.
//   mc_hailo <hef> <dump> <K> <cn0_lo> <cn0_hi> <trials> <out.csv>
#include <hailo/hailort.hpp>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <vector>
using namespace hailort;
#define NB 21
#define NPH 4
#define NS 8
#define NC 1023
#define L 93
#define W 11
#define N 8000
int main(int argc, char **argv) {
    if (argc < 8) return 2;
    const int K = atoi(argv[3]); const double lo = atof(argv[4]), hi = atof(argv[5]); const int T = atoi(argv[6]);
    auto vdev = VDevice::create().expect("vdevice"); auto im = vdev->create_infer_model(argv[1]).expect("model"); im->set_batch_size(1);
    auto in0 = im->input().expect("in"); hailo_quant_info_t qi = in0.get_quant_infos().front(); in0.set_format_type(HAILO_FORMAT_TYPE_UINT8);
    auto oo = im->output().expect("out"); oo.set_format_type(oo.format().type); hailo_quant_info_t qo = oo.get_quant_infos().front();
    const size_t isz = in0.get_frame_size(), osz = oo.get_frame_size(); const bool o16 = oo.format().type == HAILO_FORMAT_TYPE_UINT16;
    const int P = (int)(osz / ((size_t)NPH * NB * NC * (o16 ? 2 : 1)));
    if ((size_t)NPH * NB * K * 2 * NC != isz) { fprintf(stderr, "input size mismatch\n"); return 3; }
    auto cim = im->configure().expect("configure");
    auto alp = [](size_t n) { return (uint8_t *)aligned_alloc(16384, (n + 16383) / 16384 * 16384); };
    uint8_t *in[2] = {alp(isz), alp(isz)}, *out[2] = {alp(osz), alp(osz)};
    const int zp = (int)qi.qp_zp; const double fs = N * 1000.0, cpc = (double)N / NC, cscale = 1.0 / sqrt(cpc);
    std::vector<int> i0((NS) * (NC + 1)); std::vector<double> fr(NS * (NC + 1));
    for (int s = 0; s < NS; s++) for (int m = 0; m <= NC; m++) { double a = (m + s / (double)NS) * cpc; i0[s * (NC + 1) + m] = (int)floor(a); fr[s * (NC + 1) + m] = a - floor(a); }
    std::vector<double> dc(NS * NB * NC), ds(NS * NB * NC);
    for (int s = 0; s < NS; s++) for (int b = 0; b < NB; b++) for (int m = 0; m < NC; m++) {
        double c = (m + s / (double)NS + 0.5) * cpc - 0.5, w = 2 * M_PI * (-5000.0 + 500.0 * b) * c / fs;
        dc[(s * NB + b) * NC + m] = cos(w); ds[(s * NB + b) * NC + m] = sin(w); }
    FILE *f = fopen(argv[2], "rb"), *fo = fopen(argv[7], "w"); if (!f || !fo) return 4;
    fprintf(fo, "K,cn0,trial,prn,backend,stat,bin,tau\n");
    std::vector<int16_t> iq((size_t)2 * N * K); std::vector<double> pr(2 * N + 2), pi(2 * N + 2), zr(NC), zi(NC);
    std::vector<float> G((size_t)NB * NS * NC);
    double tsum = 0; long ns = 0;
    for (double cn0 = lo; cn0 <= hi + 1e-9; cn0 += 1.0)
    for (int tr = 0; tr < T; tr++) {
        if (fread(iq.data(), 2, iq.size(), f) != iq.size()) { fprintf(stderr, "short dump\n"); return 5; }
        auto t0 = std::chrono::steady_clock::now();
        double e = 0; for (size_t i = 0; i < iq.size(); i++) e += (double)iq[i] * iq[i];
        const double gain = 32.0 / sqrt(e / iq.size() + 1e-12);
        for (int k = 0; k < K; k++) {
            const int16_t *x = iq.data() + (size_t)2 * N * k;
            pr[0] = pi[0] = 0; for (int n = 0; n < N; n++) { pr[n + 1] = pr[n] + x[2 * n] * gain; pi[n + 1] = pi[n] + x[2 * n + 1] * gain; }
            for (int n = 1; n <= N; n++) { pr[N + n] = pr[N] + pr[n]; pi[N + n] = pi[N] + pi[n]; }
            for (int s = 0; s < NS; s++) {
                const int pass = s % 2, ph = s / 2;
                double br0 = 0, bi0 = 0;
                for (int j = 0; j <= NC; j++) {
                    const int a = i0[s * (NC + 1) + j], am = a % N; const double F = fr[s * (NC + 1) + j];
                    const double br = pr[a] + F * x[2 * am] * gain, bi = pi[a] + F * x[2 * am + 1] * gain;
                    if (j > 0) { zr[j - 1] = cscale * (br - br0); zi[j - 1] = cscale * (bi - bi0); }
                    br0 = br; bi0 = bi; }
                for (int b = 0; b < NB; b++) {
                    uint8_t *q0 = in[pass] + ((((size_t)ph * NB + b) * K + k) * 2) * NC, *q1 = q0 + NC;
                    const double *C = dc.data() + ((size_t)s * NB + b) * NC, *Sn = ds.data() + ((size_t)s * NB + b) * NC;
                    for (int j = 0; j < NC; j++) {
                        int vr = (int)lrint(zr[j] * C[j] + zi[j] * Sn[j]), vi = (int)lrint(zi[j] * C[j] - zr[j] * Sn[j]);
                        vr = std::max(-127, std::min(127, vr)); vi = std::max(-127, std::min(127, vi));
                        q0[j] = (uint8_t)(vr + zp); q1[j] = (uint8_t)(vi + zp); } } } }
        auto b0 = cim.create_bindings().expect("bind"); b0.input()->set_buffer(MemoryView(in[0], isz)); b0.output()->set_buffer(MemoryView(out[0], osz));
        auto b1 = cim.create_bindings().expect("bind"); b1.input()->set_buffer(MemoryView(in[1], isz)); b1.output()->set_buffer(MemoryView(out[1], osz));
        auto j0 = cim.run_async(std::vector<ConfiguredInferModel::Bindings>{b0}).expect("run");
        auto j1 = cim.run_async(std::vector<ConfiguredInferModel::Bindings>{b1}).expect("run");
        if (j0.wait(std::chrono::milliseconds(60000)) != HAILO_SUCCESS || j1.wait(std::chrono::milliseconds(60000)) != HAILO_SUCCESS) return 6;
        const int C = P * L, rw = NPH * NB;
        for (int p = 0; p < P; p++) {
            for (int pass = 0; pass < 2; pass++)
                for (int rr = 0; rr < rw; rr++) for (int w = 0; w < W; w++) {
                    const uint8_t *q8 = out[pass] + ((size_t)rr * W + w) * C * (o16 ? 2 : 1) + (size_t)p * L * (o16 ? 2 : 1);
                    for (int s = 0; s < L; s++) {
                        float v = (o16 ? ((const uint16_t *)q8)[s] : q8[s]) - (float)qo.qp_zp;
                        const int b = rr % NB, sph = 2 * (rr / NB) + pass, kk = w * L + s;
                        G[((size_t)b * NS + sph) * NC + kk] = v; } }
            size_t im_ = std::max_element(G.begin(), G.end()) - G.begin();
            const float pk = G[im_]; const int bb = (int)(im_ / (NS * NC)), sp = (int)((im_ / NC) % NS), kp = (int)(im_ % NC);
            const double d0 = kp + sp / (double)NS; float sec = 0;
            for (int s = 0; s < NS; s++) for (int kk = 0; kk < NC; kk++) {
                double dd = fabs(kk + s / (double)NS - d0); dd = std::min(dd, NC - dd);
                if (dd > 1.0) sec = std::max(sec, G[((size_t)bb * NS + s) * NC + kk]); }
            const double stat = sec > 0 ? pk / sec : 1e6;
            const int tau = (int)(llround(d0 * cpc - 0.5) % N);
            fprintf(fo, "%d,%.1f,%d,%d,hailo,%.5f,%d,%d\n", K, cn0, tr, p + 1, stat, bb, (tau + N) % N);
        }
        tsum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); ns++;
    }
    fprintf(stderr, "%ld searches, %.1f ms per search\n", ns, tsum / ns);
    fclose(fo); return 0;
}
