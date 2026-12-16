/* Timing of the chip-rate HMX search at 8 MHz on the decimated samples of PocketSDR-NPU (dump of dec_dump).
 *
 *   chip8_bench <dump> <nseg> <fmin_hz> <fstep_hz> <mode> [reps]
 *
 * Per segment and repeat, the host removes the IF of the segment (NEON, int16) and calls the kernel
 * (GNSS_HMX_BINS bins from fmin, step fstep). Wall time = IF removal + call. Modes:
 *   calls  32, 16, 8, 4, 2, 1 PRNs per call, 20 ms        -> "calls n wall_med act_med scan_med"
 *   fill   1, 2, 5, 10, 20 ms per call, 32 and 1 PRNs    -> "fill K n wall_med scan_med macs"
 *   abl    20 ms, 32 PRNs, kernel variants (XFLAGS)      -> "abl flags scan_med act_med wall_med"
 *   one    1 ms, 32 PRNs (e.g. 80 bins)                  -> "one wall_med act_med scan_med macs"
 * Medians over segments x repeats; the first call of the session (code tiles, tables) is not timed.
 */
#define _GNU_SOURCE
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "AEEStdErr.h"
#include "remote.h"

#include "gnss_hmx.h"
#include "gnss_hmx_types.h"

#define KMAX 20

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
static int cmpd(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
static double med(double *v, int n)
{
    qsort(v, n, sizeof(double), cmpd);
    return n ? v[n / 2] : 0.0;
}

static int read_seg(FILE *f, seg_t *s)
{
    double h[3];
    if (fread(h, sizeof(double), 3, f) != 3 || fread(&s->nfds, sizeof(int), 1, f) != 1) return 0;
    s->fs = h[0];
    s->fi = h[1];
    s->N = (int)h[2];
    s->fds = malloc(sizeof(float) * s->nfds);
    s->iq = malloc((size_t)2 * KMAX * s->N);
    return fread(s->fds, sizeof(float), s->nfds, f) == (size_t)s->nfds &&
           fread(s->iq, 1, (size_t)2 * KMAX * s->N, f) == (size_t)2 * KMAX * s->N;
}

static void wipe_if(const int8_t *x, const float *ct, const float *st, int16_t *y, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8)
        {
            const int8x8x2_t v = vld2_s8(x + 2 * i);
            const int16x8_t r16 = vmovl_s8(v.val[0]), q16 = vmovl_s8(v.val[1]);
            int16x4_t re[2], im[2];
            for (int h = 0; h < 2; h++)
                {
                    const float32x4_t xr = vcvtq_f32_s32(vmovl_s16(h ? vget_high_s16(r16) : vget_low_s16(r16)));
                    const float32x4_t xi = vcvtq_f32_s32(vmovl_s16(h ? vget_high_s16(q16) : vget_low_s16(q16)));
                    const float32x4_t c = vld1q_f32(ct + i + 4 * h), s = vld1q_f32(st + i + 4 * h);
                    re[h] = vqmovn_s32(vcvtnq_s32_f32(vfmsq_f32(vmulq_f32(xr, c), xi, s)));
                    im[h] = vqmovn_s32(vcvtnq_s32_f32(vfmaq_f32(vmulq_f32(xr, s), xi, c)));
                }
            int16x8x2_t out = {{vcombine_s16(re[0], re[1]), vcombine_s16(im[0], im[1])}};
            vst2q_s16(y + 2 * i, out);
        }
    for (; i < n; i++)
        {
            const float xr = x[2 * i], xi = x[2 * i + 1];
            y[2 * i] = (int16_t)lrintf(xr * ct[i] - xi * st[i]);
            y[2 * i + 1] = (int16_t)lrintf(xr * st[i] + xi * ct[i]);
        }
}

static remote_handle64 h;
static gnss_hmx_request rq;
static unsigned char *resp;
static size_t rbytes;
static int16_t *y;
static float *ct, *st;
static double tab_fi = 1e30, last_cpu;
static double cpu_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

/* one timed call: IF removal of K ms of segment s + call with n PRNs; returns wall ms */
static double call(const seg_t *s, int K, int n, uint32_t flags)
{
    const int N = s->N;
    if (s->fi != tab_fi)
        {
            for (int i = 0; i < KMAX * N; i++)
                {
                    const double w = -2 * M_PI * s->fi * i / s->fs;
                    ct[i] = (float)(64.0 * cos(w));
                    st[i] = (float)(64.0 * sin(w));
                }
            tab_fi = s->fi;
        }
    rq.dwells = (uint32_t)K;
    rq.prn_count = (uint32_t)n;
    rq.flags = GNSS_HMX_FLAG_NONCOH | flags;
    for (int i = 0; i < n; i++) rq.prns[i] = (uint32_t)i + 1u;
    const size_t nbytes = sizeof(int16_t) * 2 * (size_t)K * N;
    const double t0 = now_ms(), c0 = cpu_ms();
    wipe_if(s->iq, ct, st, y, K * N);
    const int rc = gnss_hmx_run(h, (const unsigned char *)&rq, sizeof(rq), (const unsigned char *)y, (int)nbytes, resp, (int)rbytes);
    const double t = now_ms() - t0;
    last_cpu = cpu_ms() - c0;
    const gnss_hmx_summary *sm = (const gnss_hmx_summary *)resp;
    if (rc != 0 || sm->status != 0)
        {
            fprintf(stderr, "call failed rc %d status 0x%x\n", rc, sm->status);
            exit(1);
        }
    return t;
}

int main(int argc, char **argv)
{
    if (argc < 6)
        {
            fprintf(stderr, "usage: %s <dump> <nseg> <fmin> <fstep> <calls|fill|abl|one> [reps]\n", argv[0]);
            return 2;
        }
    const int nseg = atoi(argv[2]), reps = argc > 6 ? atoi(argv[6]) : 1;
    const char *mode = argv[5];
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    seg_t *sg = calloc(nseg, sizeof(seg_t));
    for (int g = 0; g < nseg; g++)
        if (!read_seg(f, &sg[g]))
            {
                fprintf(stderr, "short dump\n");
                return 2;
            }
    fclose(f);
    const int N = sg[0].N;
    struct remote_rpc_control_unsigned_module um = {.domain = CDSP_DOMAIN_ID, .enable = 1};
    (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    if (gnss_hmx_open(gnss_hmx_URI CDSP_DOMAIN, &h) != 0) return 1;
    rbytes = sizeof(gnss_hmx_summary) + 32 * sizeof(gnss_hmx_prn_result);
    resp = malloc(rbytes);
    const gnss_hmx_summary *sm = (const gnss_hmx_summary *)resp;
    memset(&rq, 0, sizeof(rq));
    rq.magic = GNSS_HMX_MAGIC;
    rq.version = GNSS_HMX_VERSION;
    rq.sample_rate_hz = (uint32_t)sg[0].fs;
    rq.mode = GNSS_HMX_MODE_DEEP;
    rq.deep_encoding = 2u;
    rq.target_rms = 32.0f;
    rq.act_variant = GNSS_HMX_ACT_HVX_RND;
    rq.doppler_min_hz = atoi(argv[3]);
    rq.doppler_step_hz = atoi(argv[4]);
    y = aligned_alloc(128, (sizeof(int16_t) * 2 * KMAX * N + 127) / 128 * 128);
    ct = malloc(sizeof(float) * KMAX * N);
    st = malloc(sizeof(float) * KMAX * N);
    const double tfirst = call(&sg[0], strcmp(mode, "one") ? KMAX : 1, 32, 0); /* set-up call, not timed */
    printf("# N %d, %u bins from %d step %d Hz, %d segments x %d, first call %.1f ms (weights+tables %.1f ms)\n", N,
           GNSS_HMX_BINS, rq.doppler_min_hz, rq.doppler_step_hz, nseg, reps, tfirst, sm->weights_us / 1e3);
    const int M = nseg * reps;
    double *w = calloc(M, 8), *a = calloc(M, 8), *sc = calloc(M, 8), *cp = calloc(M, 8);
    if (!strcmp(mode, "calls"))
        {
            const int ns[] = {32, 16, 8, 4, 2, 1};
            for (int q = 0; q < 6; q++)
                {
                    int m = 0;
                    for (int r = 0; r < reps; r++)
                        for (int g = 0; g < nseg; g++, m++)
                            {
                                w[m] = call(&sg[g], KMAX, ns[q], 0);
                                a[m] = sm->act_us / 1e3;
                                sc[m] = sm->scan_us_min / 1e3;
                                cp[m] = last_cpu;
                            }
                    printf("calls %d %.3f %.3f %.3f cpu %.3f\n", ns[q], med(w, M), med(a, M), med(sc, M), med(cp, M));
                    fflush(stdout);
                }
        }
    else if (!strcmp(mode, "fill"))
        {
            const int ks[] = {1, 2, 5, 10, 20}, ns[] = {32, 1};
            for (int q = 0; q < 5; q++)
                for (int u = 0; u < 2; u++)
                    {
                        int m = 0;
                        uint64_t macs = 0;
                        for (int r = 0; r < reps; r++)
                            for (int g = 0; g < nseg; g++, m++)
                                {
                                    w[m] = call(&sg[g], ks[q], ns[u], 0);
                                    sc[m] = sm->scan_us_min / 1e3;
                                    macs = sm->hmx_macs_per_scan;
                                }
                        printf("fill %d %d %.3f %.3f %llu\n", ks[q], ns[u], med(w, M), med(sc, M), (unsigned long long)macs);
                        fflush(stdout);
                    }
        }
    else if (!strcmp(mode, "abl"))
        {
            const uint32_t fl[] = {0x80000u, 0u, 0x1000u, 0x3000u};
            for (int q = 0; q < 4; q++)
                {
                    int m = 0;
                    for (int r = 0; r < reps; r++)
                        for (int g = 0; g < nseg; g++, m++)
                            {
                                w[m] = call(&sg[g], KMAX, 32, fl[q]);
                                a[m] = sm->act_us / 1e3;
                                sc[m] = sm->scan_us_min / 1e3;
                            }
                    printf("abl 0x%x %.3f %.3f %.3f\n", fl[q], med(sc, M), med(a, M), med(w, M));
                    fflush(stdout);
                }
        }
    else if (!strcmp(mode, "strm")) /* R2 test: code tiles resident in VTCM (0) or streamed from DDR per PRN and pass */
        {
            const uint32_t fl[] = {0u, 0x100000u, 0u, 0x100000u};
            for (int q = 0; q < 4; q++)
                {
                    int m = 0;
                    for (int r = 0; r < reps; r++)
                        for (int g = 0; g < nseg; g++, m++)
                            {
                                w[m] = call(&sg[g], KMAX, 32, fl[q]);
                                a[m] = sm->act_us / 1e3;
                                sc[m] = sm->scan_us_min / 1e3;
                            }
                    printf("strm 0x%x %.3f %.3f %.3f\n", fl[q], med(sc, M), med(a, M), med(w, M));
                    fflush(stdout);
                }
        }
    else if (!strcmp(mode, "one"))
        {
            int m = 0;
            uint64_t macs = 0;
            for (int r = 0; r < reps; r++)
                for (int g = 0; g < nseg; g++, m++)
                    {
                        w[m] = call(&sg[g], 1, 32, 0);
                        a[m] = sm->act_us / 1e3;
                        sc[m] = sm->scan_us_min / 1e3;
                        macs = sm->hmx_macs_per_scan;
                    }
            printf("one %.3f %.3f %.3f %llu\n", med(w, M), med(a, M), med(sc, M), (unsigned long long)macs);
        }
    gnss_hmx_close(h);
    return 0;
}
