/* Chip-rate HMX search on the decimated samples of PocketSDR-NPU (Pocket evaluation protocol, 8 MHz).
 *
 *   chip8_hmx <dump file of dec_dump> <nseg> <out.txt> [reps]
 *
 * The dump holds per segment: double fs, double fi, double N, int nfds, float fds[nfds], and the int8 I/Q of
 * 20 N samples, i.e. exactly what bench_sdr_acq reads and decimates for one signal. Per segment and search
 * (timed): the IF fi is removed on the CPU (int16 output), one FastRPC call searches PRNs 1..32 over the bins
 * fds (kernel built with CHIP_N = N, 8 sub-chip phases in two passes), and the C/N0 of every PRN is computed
 * as in chip8_run (Hailo): 10 log10((P_peak - P_mean) / P_mean / T), P_mean over all bins, phases and chips.
 * Output: one line per PRN and segment in the format of bench_sdr_acq -o (found = C/N0 >= 34 dB-Hz).
 * stderr: wall time per search (first search of each segment, and the mean of the repeats).
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <arm_neon.h>

#include "AEEStdErr.h"
#include "remote.h"

#include "gnss_hmx.h"
#include "gnss_hmx_types.h"

#define K 20
#define NPT 8
#define NCH 1023
#define THRES 34.0

typedef struct {
    double fs, fi;
    int N, nfds;
    float *fds;
    int8_t *iq;
} seg_t;

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

/* y = x e^{-j 2 pi fi n / fs} (table ct + j st, scaled by 64), int16, 8 samples per step (NEON) */
static void wipe_if(const int8_t *x, const float *ct, const float *st, int16_t *y, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8)
        {
            const int8x8x2_t v = vld2_s8(x + 2 * i); /* I, Q of 8 samples */
            const int16x8_t r16 = vmovl_s8(v.val[0]), q16 = vmovl_s8(v.val[1]);
            int16x8x2_t out;
            int16x4_t re[2], im[2];
            for (int h = 0; h < 2; h++)
                {
                    const float32x4_t xr = vcvtq_f32_s32(vmovl_s16(h ? vget_high_s16(r16) : vget_low_s16(r16)));
                    const float32x4_t xi = vcvtq_f32_s32(vmovl_s16(h ? vget_high_s16(q16) : vget_low_s16(q16)));
                    const float32x4_t c = vld1q_f32(ct + i + 4 * h), s = vld1q_f32(st + i + 4 * h);
                    re[h] = vqmovn_s32(vcvtnq_s32_f32(vfmsq_f32(vmulq_f32(xr, c), xi, s)));
                    im[h] = vqmovn_s32(vcvtnq_s32_f32(vfmaq_f32(vmulq_f32(xr, s), xi, c)));
                }
            out.val[0] = vcombine_s16(re[0], re[1]);
            out.val[1] = vcombine_s16(im[0], im[1]);
            vst2q_s16(y + 2 * i, out);
        }
    for (; i < n; i++)
        {
            const float xr = x[2 * i], xi = x[2 * i + 1];
            y[2 * i] = (int16_t)lrintf(xr * ct[i] - xi * st[i]);
            y[2 * i + 1] = (int16_t)lrintf(xr * st[i] + xi * ct[i]);
        }
}

static int read_seg(FILE *f, seg_t *s)
{
    double h[3];
    if (fread(h, sizeof(double), 3, f) != 3 || fread(&s->nfds, sizeof(int), 1, f) != 1) return 0;
    s->fs = h[0];
    s->fi = h[1];
    s->N = (int)h[2];
    s->fds = malloc(sizeof(float) * s->nfds);
    s->iq = malloc((size_t)2 * K * s->N);
    return fread(s->fds, sizeof(float), s->nfds, f) == (size_t)s->nfds &&
           fread(s->iq, 1, (size_t)2 * K * s->N, f) == (size_t)2 * K * s->N;
}

int main(int argc, char **argv)
{
    if (argc < 4)
        {
            fprintf(stderr, "usage: %s <dump> <nseg> <out.txt> [reps]\n", argv[0]);
            return 2;
        }
    const int nseg = atoi(argv[2]), reps = argc > 4 ? atoi(argv[4]) : 1;
    FILE *f = fopen(argv[1], "rb"), *fo = fopen(argv[3], "w");
    if (!f || !fo) return 2;
    seg_t *sg = calloc(nseg, sizeof(seg_t));
    for (int g = 0; g < nseg; g++)
        if (!read_seg(f, &sg[g]))
            {
                fprintf(stderr, "short dump\n");
                return 2;
            }
    fclose(f);
    const int N = sg[0].N, nb = sg[0].nfds;
    if (nb != GNSS_HMX_BINS)
        {
            fprintf(stderr, "kernel has %u bins, dump %d\n", GNSS_HMX_BINS, nb);
            return 2;
        }
    struct remote_rpc_control_unsigned_module um = {.domain = CDSP_DOMAIN_ID, .enable = 1};
    (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    remote_handle64 h = 0;
    if (gnss_hmx_open(gnss_hmx_URI CDSP_DOMAIN, &h) != 0) return 1;
    const size_t rbytes = sizeof(gnss_hmx_summary) + 32 * sizeof(gnss_hmx_prn_result);
    unsigned char *resp = malloc(rbytes);
    const gnss_hmx_summary *sm = (const gnss_hmx_summary *)resp;
    const gnss_hmx_prn_result *res = (const gnss_hmx_prn_result *)(resp + sizeof(*sm));
    gnss_hmx_request rq;
    memset(&rq, 0, sizeof(rq));
    rq.magic = GNSS_HMX_MAGIC;
    rq.version = GNSS_HMX_VERSION;
    rq.sample_rate_hz = (uint32_t)sg[0].fs;
    rq.mode = GNSS_HMX_MODE_DEEP;
    rq.deep_encoding = 2u;
    rq.target_rms = 32.0f;
    rq.act_variant = GNSS_HMX_ACT_HVX_RND;
    rq.dwells = K;
    rq.prn_count = 32;
    rq.flags = GNSS_HMX_FLAG_NONCOH;
    for (int i = 0; i < 32; i++) rq.prns[i] = (uint32_t)i + 1u;
    const size_t nbytes = sizeof(int16_t) * 2 * (size_t)K * N;
    int16_t *y = aligned_alloc(128, (nbytes + 127) / 128 * 128);
    memset(y, 0, nbytes);
    /* IF wipe-off table e^{-j 2 pi fi n / fs} over the 20 ms, scaled by 64 */
    float *ct = malloc(sizeof(float) * K * N), *st = malloc(sizeof(float) * K * N);
    double tab_fi = 1e30;
    double *tw = calloc((size_t)nseg * reps, sizeof(double)), *tc = calloc((size_t)nseg * reps, sizeof(double));
    double tprep = 0, tcall = 0;
    int ncall = 0;
    for (int g = 0; g < nseg; g++)
        {
            seg_t *s = &sg[g];
            if (s->fi != tab_fi)
                {
                    for (int n = 0; n < K * N; n++)
                        {
                            const double w = -2 * M_PI * s->fi * n / s->fs;
                            ct[n] = (float)(64.0 * cos(w));
                            st[n] = (float)(64.0 * sin(w));
                        }
                    tab_fi = s->fi;
                    rq.doppler_min_hz = (int32_t)lrint(s->fds[0]);
                    rq.doppler_step_hz = (int32_t)lrint(s->fds[1] - s->fds[0]);
                    /* first call builds the code tiles and carrier tables (one-time set-up, not timed) */
                    if (gnss_hmx_run(h, (const unsigned char *)&rq, sizeof(rq), (const unsigned char *)y, (int)nbytes, resp,
                                     (int)rbytes) != 0)
                        return 1;
                }
            for (int r = 0; r < reps; r++)
                {
                    const double t0 = now_ms();
                    wipe_if(s->iq, ct, st, y, K * N);
                    const double t1 = now_ms();
                    if (gnss_hmx_run(h, (const unsigned char *)&rq, sizeof(rq), (const unsigned char *)y, (int)nbytes, resp,
                                     (int)rbytes) != 0 ||
                        sm->status != 0)
                        {
                            fprintf(stderr, "call failed, status 0x%x\n", sm->status);
                            return 1;
                        }
                    const double t2 = now_ms();
                    tprep += t1 - t0;
                    tcall += t2 - t1;
                    ncall++;
                    double cn0s[32];
                    for (int i = 0; i < 32; i++)
                        {
                            double sum = 0, pk = 0;
                            for (int d = 0; d < nb; d++)
                                {
                                    sum += res[i].bin_sum[d];
                                    if (res[i].bin_peak[d] > pk) pk = res[i].bin_peak[d];
                                }
                            const double mean = sum / ((double)nb * NPT * NCH);
                            cn0s[i] = 10 * log10(fmax((pk - mean) / mean, 1e-9) * 1000.0);
                        }
                    tw[g * reps + r] = now_ms() - t0;
                    tc[g * reps + r] = sm->act_us / 1e3 + sm->scan_us_min / 1e3;
                    if (r == 0)
                        for (int i = 0; i < 32; i++)
                            {
                                const int b = (int)res[i].best_bin, tau = (int)res[i].code_phase;
                                fprintf(fo, "%-6s %3d %d %5.1f %4d %6d %9.2f %.7f %.6e %016llx %d\n", "L1CA", i + 1,
                                        cn0s[i] >= THRES ? 1 : 0, cn0s[i], b, tau, s->fds[b], tau / s->fs * 1e3,
                                        res[i].peak, 0ULL, g);
                            }
                }
        }
    double first = 0, all = 0, npu = 0;
    for (int g = 0; g < nseg; g++)
        {
            first += tw[g * reps];
            for (int r = 0; r < reps; r++) all += tw[g * reps + r], npu += tc[g * reps + r];
        }
    first /= nseg;
    all /= (double)nseg * reps;
    npu /= (double)nseg * reps;
    fprintf(stderr,
            "32 PRNs per search, %d segments x %d: first %.2f ms = %.3f ms/PRN, mean %.2f ms = %.3f ms/PRN "
            "(IF wipe %.2f, call %.2f, of which cDSP build+search %.2f)\n",
            nseg, reps, first, first / 32, all, all / 32, tprep / ncall, tcall / ncall, npu);
    fclose(fo);
    gnss_hmx_close(h);
    return 0;
}
