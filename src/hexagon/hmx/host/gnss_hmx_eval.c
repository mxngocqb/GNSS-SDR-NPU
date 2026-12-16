/* Evaluation of the HMX acquisition for the acquisition paper.
 *
 *   gnss_hmx_eval roc <K> <trials> <cn0_lo> <cn0_hi> <cn0_step> <rms_list> <threads> <out.csv> [seed]
 *       Monte Carlo detection test on synthetic GPS L1 C/A signals at N kHz (4.096 MHz, or EVAL_N, e.g. 8000).
 *       Each trial holds four satellites (distinct random PRNs) at the same C/N0
 *       with random Doppler (+-5 kHz, continuous, code Doppler included), code
 *       delay and carrier phase, plus complex white Gaussian noise, rounded to
 *       int16. The same K one-millisecond dwells are searched by
 *         - HMX (NONCOH mode: int8 activations, exact int32 products, |R|^2
 *           summed over K dwells) once per target activation RMS in rms_list
 *           (comma separated), and
 *         - an FFTW single-precision PCPS with the same grid and statistic
 *           (four residual-carrier FFTs per dwell, Doppler bins 1 kHz apart as
 *           spectrum shifts, |R|^2 summed over K dwells),
 *       for all 32 PRNs, so each trial gives 4 present and 28 absent PRNs.
 *       Statistic: peak / second peak of the best bin outside +-4 samples.
 *       One CSV row per (C/N0, trial, PRN, backend).
 *
 *   gnss_hmx_eval scale <dwell_file> <reps>
 *       Latency versus PRN count (single dwell) and versus K (NONCOH), the cost
 *       of rebuilding the code tiles, and the first-call cost.
 */
#define _GNU_SOURCE
#include <fftw3.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "AEEStdErr.h"
#include "remote.h"

#include "gnss_hmx.h"
#include "gnss_hmx_types.h"
#include "gnss_pcps_common.h"

#ifdef EVAL_N
#define N EVAL_N /* samples per ms of the signals (e.g. 8000); the RPC ABI keeps GNSS_HMX_N */
#else
#define N GNSS_HMX_N
#endif
#define BINS GNSS_HMX_BINS
#define PRNS 32
#define FS (N * 1000.0)
#define MAXP GNSS_HMX_MAX_PRN
#ifndef FMIN
#define FMIN (-10000)
#define FSTEP 250
#endif
#define EXCLUDE ((int)(N / 1024u))
#define MAXK 32
#define PRESENT 4

static uint64_t now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

static int8_t g_chips[PRNS][1023];

static void make_chips(void)
{
    static const uint8_t taps[32][2] = {
        {2, 6}, {3, 7}, {4, 8}, {5, 9}, {1, 9}, {2, 10}, {1, 8}, {2, 9},
        {3, 10}, {2, 3}, {3, 4}, {5, 6}, {6, 7}, {7, 8}, {8, 9}, {9, 10},
        {1, 4}, {2, 5}, {3, 6}, {4, 7}, {5, 8}, {6, 9}, {1, 3}, {4, 6},
        {5, 7}, {6, 8}, {7, 9}, {8, 10}, {1, 6}, {2, 7}, {3, 8}, {4, 9}};
    for (int p = 0; p < PRNS; ++p)
        {
            uint8_t g1[10], g2[10];
            memset(g1, 1, 10);
            memset(g2, 1, 10);
            for (int c = 0; c < 1023; ++c)
                {
                    const uint8_t ca = g1[9] ^ g2[taps[p][0] - 1] ^ g2[taps[p][1] - 1];
                    const uint8_t f1 = g1[2] ^ g1[9];
                    const uint8_t f2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9];
                    g_chips[p][c] = ca ? -1 : 1;
                    memmove(&g1[1], &g1[0], 9);
                    memmove(&g2[1], &g2[0], 9);
                    g1[0] = f1;
                    g2[0] = f2;
                }
        }
}

/* ------------------------------------------------------------ random */
static uint64_t g_rng;
static int g_bits;          /* GNSS_EVAL_BITS */
static double g_cw_db = -1e9; /* GNSS_EVAL_CW_DB */
static int g_ref_clip;        /* GNSS_EVAL_REF_CLIP (rec mode): 1 = FFT search on input clipped before the
                                 wipe-off, 2 = clipped per bin after the wipe-off, as in the HMX activations */
static uint64_t rnd64(void)
{
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return g_rng * 2685821657736338717ull;
}
static double urand(void) { return (rnd64() >> 11) * (1.0 / 9007199254740992.0); }
static double grand(void)
{
    static int have;
    static double spare;
    if (have)
        {
            have = 0;
            return spare;
        }
    double u = urand(), v = urand();
    if (u < 1e-300) u = 1e-300;
    const double r = sqrt(-2.0 * log(u));
    spare = r * sin(2.0 * M_PI * v);
    have = 1;
    return r * cos(2.0 * M_PI * v);
}

/* ------------------------------------------------------- FFT reference */
typedef struct {
    fftwf_complex *code_conj[PRNS];
    fftwf_complex *res[4]; /* residual spectra of the current dwell */
    fftwf_complex *resb;   /* per-bin spectra (clip control after the wipe-off), BINS x N */
    int perbin;
    float *acc;            /* PRNS x BINS x N, |R|^2 summed over dwells */
    fftwf_complex *wipe;
    fftwf_plan fwd;
    int threads;
} fft_ref;

typedef struct {
    fft_ref *r;
    int t;
    fftwf_complex *buf;
    fftwf_plan inv;
} ref_worker;

static void ref_init(fft_ref *r, int threads)
{
    r->threads = threads;
    r->wipe = fftwf_alloc_complex(N);
    r->fwd = fftwf_plan_dft_1d(N, r->wipe, r->wipe, FFTW_FORWARD, FFTW_MEASURE);
    for (int q = 0; q < 4; ++q) r->res[q] = fftwf_alloc_complex(N);
    r->resb = fftwf_alloc_complex((size_t)BINS * N);
    r->perbin = 0;
    for (int p = 0; p < PRNS; ++p)
        {
            for (int n = 0; n < N; ++n)
                {
                    r->wipe[n][0] = g_chips[p][(int)(((int64_t)n * 1023000) / (N * 1000)) % 1023];
                    r->wipe[n][1] = 0.0f;
                }
            fftwf_execute(r->fwd);
            r->code_conj[p] = fftwf_alloc_complex(N);
            for (int k = 0; k < N; ++k)
                {
                    r->code_conj[p][k][0] = r->wipe[k][0];
                    r->code_conj[p][k][1] = -r->wipe[k][1];
                }
        }
    r->acc = fftwf_alloc_real((size_t)PRNS * BINS * N);
}

static void *ref_prn_worker(void *arg)
{
    ref_worker *w = (ref_worker *)arg;
    fft_ref *r = w->r;
    for (int p = w->t; p < PRNS; p += r->threads)
        {
            const fftwf_complex *c = r->code_conj[p];
            for (int bin = 0; bin < BINS; ++bin)
                {
                    const int f = FMIN + bin * FSTEP;
                    const int q = ((f % 1000) + 1000) % 1000 / 250;
                    const int m = (f - q * 250) / 1000;
                    const fftwf_complex *x = r->perbin ? r->resb + (size_t)bin * N : r->res[q];
                    const int mm = r->perbin ? 0 : m;
                    for (int k = 0; k < N; ++k)
                        {
                            int ks = k + mm; /* circular shift for any N */
                            if (ks >= N) ks -= N;
                            else if (ks < 0) ks += N;
                            w->buf[k][0] = x[ks][0] * c[k][0] - x[ks][1] * c[k][1];
                            w->buf[k][1] = x[ks][0] * c[k][1] + x[ks][1] * c[k][0];
                        }
                    fftwf_execute(w->inv);
                    float *a = r->acc + ((size_t)p * BINS + bin) * N;
                    for (int t = 0; t < N; ++t)
                        {
                            a[t] += w->buf[t][0] * w->buf[t][0] + w->buf[t][1] * w->buf[t][1];
                        }
                }
        }
    return NULL;
}

/* |R|^2 summed over K dwells for all PRNs and bins; then per PRN the statistic */
static void ref_search(fft_ref *r, ref_worker *w, const int16_t *iq, int K, float *stat, int *bin_out,
                       int *phase_out)
{
    memset(r->acc, 0, sizeof(float) * (size_t)PRNS * BINS * N);
    for (int k = 0; k < K; ++k)
        {
            const int16_t *x = iq + (size_t)k * 2 * N;
            if (r->perbin)
                {
                    /* clip control after the wipe-off: every bin is wiped with its own
                       frequency and each component is clipped at 127 / g with the gain
                       g = 32 / RMS of the HMX activations, without rounding */
                    double e = 0.0;
                    for (int i = 0; i < 2 * N; ++i) e += (double)x[i] * x[i];
                    const double lim = 127.0 / (32.0 / sqrt(e / (2.0 * N)));
                    for (int bin = 0; bin < BINS; ++bin)
                        {
                            const double wb = -2.0 * M_PI * (FMIN + bin * FSTEP) / FS;
                            for (int n = 0; n < N; ++n)
                                {
                                    const double c = cos(wb * n), sn = sin(wb * n);
                                    double yr = x[2 * n] * c - x[2 * n + 1] * sn;
                                    double yi = x[2 * n] * sn + x[2 * n + 1] * c;
                                    yr = yr > lim ? lim : (yr < -lim ? -lim : yr);
                                    yi = yi > lim ? lim : (yi < -lim ? -lim : yi);
                                    r->wipe[n][0] = (float)yr;
                                    r->wipe[n][1] = (float)yi;
                                }
                            fftwf_execute_dft(r->fwd, r->wipe, r->resb + (size_t)bin * N);
                        }
                    pthread_t th[16];
                    for (int t = 0; t < r->threads; ++t) pthread_create(&th[t], NULL, ref_prn_worker, &w[t]);
                    for (int t = 0; t < r->threads; ++t) pthread_join(th[t], NULL);
                    continue;
                }
            for (int q = 0; q < 4; ++q)
                {
                    const double wq = -2.0 * M_PI * (q * 250.0) / FS;
                    for (int n = 0; n < N; ++n)
                        {
                            const double c = cos(wq * n), s = sin(wq * n);
                            r->wipe[n][0] = (float)(x[2 * n] * c - x[2 * n + 1] * s);
                            r->wipe[n][1] = (float)(x[2 * n] * s + x[2 * n + 1] * c);
                        }
                    fftwf_execute_dft(r->fwd, r->wipe, r->res[q]);
                }
            pthread_t th[16];
            for (int t = 0; t < r->threads; ++t) pthread_create(&th[t], NULL, ref_prn_worker, &w[t]);
            for (int t = 0; t < r->threads; ++t) pthread_join(th[t], NULL);
        }
    for (int p = 0; p < PRNS; ++p)
        {
            int bb = 0, tt = 0;
            float best = -1.0f;
            for (int bin = 0; bin < BINS; ++bin)
                {
                    const float *a = r->acc + ((size_t)p * BINS + bin) * N;
                    for (int t = 0; t < N; ++t)
                        if (a[t] > best)
                            {
                                best = a[t];
                                bb = bin;
                                tt = t;
                            }
                }
            const float *a = r->acc + ((size_t)p * BINS + bb) * N;
            float second = 0.0f;
            for (int t = 0; t < N; ++t)
                {
                    int d = abs(t - tt);
                    if (N - d < d) d = N - d;
                    if (d > EXCLUDE && a[t] > second) second = a[t];
                }
            stat[p] = second > 0.0f ? best / second : 0.0f;
            bin_out[p] = bb;
            phase_out[p] = tt;
        }
}

/* ------------------------------------------------------------ HMX */
static int open_handle(remote_handle64 *h)
{
    struct remote_rpc_control_unsigned_module um = {.domain = CDSP_DOMAIN_ID, .enable = 1};
    (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    return gnss_hmx_open(gnss_hmx_URI CDSP_DOMAIN, h);
}

static void fill_request(gnss_hmx_request *rq, uint32_t prns, uint32_t mode, uint32_t flags, uint32_t dwells,
                         float rms)
{
    memset(rq, 0, sizeof(*rq));
    rq->magic = GNSS_HMX_MAGIC;
    rq->version = GNSS_HMX_VERSION;
    rq->prn_count = prns;
    for (uint32_t i = 0; i < prns; ++i) rq->prns[i] = i + 1u;
    rq->doppler_min_hz = FMIN;
    rq->doppler_step_hz = FSTEP;
    rq->sample_rate_hz = N * 1000u;
    rq->repeats = 1u;
    rq->mode = mode;
    rq->flags = flags;
    rq->deep_encoding = mode == GNSS_HMX_MODE_DEEP_I4 ? 0u : 2u;
    rq->target_rms = rms;
    rq->act_variant = GNSS_HMX_ACT_HVX_RND;
    rq->dwells = dwells;
}

static size_t resp_bytes(uint32_t prns) { return sizeof(gnss_hmx_summary) + prns * sizeof(gnss_hmx_prn_result); }

/* ------------------------------------------------------------ roc */
static int run_roc(int K, int trials, double lo, double hi, double step, const char *rms_list, int threads,
                   const char *out_path, uint64_t seed)
{
    float rms[8];
    int nrms = 0;
    for (const char *s = rms_list; *s && nrms < 8;)
        {
            rms[nrms++] = strtof(s, (char **)&s);
            if (*s == ',') ++s;
        }
    make_chips();
    (void)fftwf_import_wisdom_from_filename("fftwf_eval.wisdom");
    fft_ref ref;
    ref_init(&ref, threads);
    ref_worker w[16];
    for (int t = 0; t < threads; ++t)
        {
            w[t].r = &ref;
            w[t].t = t;
            w[t].buf = fftwf_alloc_complex(N);
            w[t].inv = fftwf_plan_dft_1d(N, w[t].buf, w[t].buf, FFTW_BACKWARD, FFTW_MEASURE);
        }
    (void)fftwf_export_wisdom_to_filename("fftwf_eval.wisdom");
    remote_handle64 h = 0;
    if (open_handle(&h) != 0) return 1;
    unsigned char *resp = malloc(resp_bytes(PRNS));
    int16_t *iq = malloc(sizeof(int16_t) * 2 * N * (size_t)K);
    FILE *out = fopen(out_path, "w");
    fprintf(out, "K,cn0,trial,prn,present,true_hz,true_tau,backend,rms,stat,bin,tau\n");
    const double sigma = 400.0; /* noise std per component (int16 counts) */
    const double fL1 = 1575.42e6;
    uint64_t t_hmx = 0, t_ref = 0;
    long n_hmx = 0;
    for (double cn0 = lo; cn0 <= hi + 1e-9; cn0 += step)
        {
            for (int tr = 0; tr < trials; ++tr)
                {
                    g_rng = seed ^ (0x9e3779b97f4a7c15ull * (uint64_t)(tr + 1)) ^ ((uint64_t)(cn0 * 100) << 40) ^
                            ((uint64_t)K << 56);
                    if (g_rng == 0) g_rng = 1;
                    int prn[PRESENT];
                    double fd[PRESENT], tau[PRESENT], th[PRESENT];
                    for (int s = 0; s < PRESENT; ++s)
                        {
                            int again;
                            do
                                {
                                    prn[s] = (int)(rnd64() % PRNS);
                                    again = 0;
                                    for (int u = 0; u < s; ++u) again |= prn[u] == prn[s];
                                }
                            while (again);
                            fd[s] = -5000.0 + 10000.0 * urand();
                            tau[s] = N * urand();
                            th[s] = 2.0 * M_PI * urand();
                        }
                    /* optional stress conditions (environment, default off; drawn after the
                       satellite parameters so that the default signals are unchanged):
                       GNSS_EVAL_BITS=1   50-bit/s navigation data bits with random bit phase
                       GNSS_EVAL_CW_DB=x  one CW interferer x dB above the noise power,
                                          random frequency in +-500 kHz and phase */
                    double bitoff[PRESENT];
                    uint64_t bitseed[PRESENT];
                    for (int s = 0; s < PRESENT; ++s)
                        {
                            bitoff[s] = 0.0;
                            bitseed[s] = 0u;
                            if (g_bits)
                                {
                                    bitoff[s] = 20.0 * urand();
                                    bitseed[s] = rnd64();
                                }
                        }
                    double cwf = 0.0, cwph = 0.0, cwamp = 0.0;
                    if (g_cw_db > -100.0)
                        {
                            cwf = -500e3 + 1e6 * urand();
                            cwph = 2.0 * M_PI * urand();
                            cwamp = sqrt(pow(10.0, g_cw_db / 10.0) * 2.0 * sigma * sigma);
                        }
                    const double amp = sqrt(pow(10.0, cn0 / 10.0) * 2.0 * sigma * sigma / FS);
                    for (int n = 0; n < N * K; ++n)
                        {
                            double re = sigma * grand(), im = sigma * grand();
                            for (int s = 0; s < PRESENT; ++s)
                                {
                                    const double chip = (n - tau[s]) * 1.023e6 * (1.0 + fd[s] / fL1) / FS;
                                    double cm = fmod(chip, 1023.0);
                                    if (cm < 0) cm += 1023.0;
                                    double c = g_chips[prn[s]][(int)cm];
                                    if (g_bits)
                                        {
                                            const uint64_t bi = (uint64_t)floor((n * 1000.0 / FS + bitoff[s]) / 20.0);
                                            uint64_t hsh = (bitseed[s] ^ (bi * 0x9e3779b97f4a7c15ull)) * 0xbf58476d1ce4e5b9ull;
                                            hsh ^= hsh >> 31;
                                            if (hsh & 1u) c = -c;
                                        }
                                    const double ph = th[s] + 2.0 * M_PI * fd[s] * n / FS;
                                    re += amp * c * cos(ph);
                                    im += amp * c * sin(ph);
                                }
                            if (cwamp > 0.0)
                                {
                                    const double ph = cwph + 2.0 * M_PI * cwf * n / FS;
                                    re += cwamp * cos(ph);
                                    im += cwamp * sin(ph);
                                }
                            re = re > 32767 ? 32767 : (re < -32768 ? -32768 : re);
                            im = im > 32767 ? 32767 : (im < -32768 ? -32768 : im);
                            iq[2 * n] = (int16_t)lrint(re);
                            iq[2 * n + 1] = (int16_t)lrint(im);
                        }
                    if (getenv("GNSS_EVAL_DUMP")) /* append the int16 samples of this trial (for other engines) */
                        {
                            static FILE *fd_dump = NULL;
                            if (fd_dump == NULL) fd_dump = fopen(getenv("GNSS_EVAL_DUMP"), "wb");
                            fwrite(iq, sizeof(int16_t), 2 * (size_t)N * K, fd_dump);
                            fflush(fd_dump);
                            if (getenv("GNSS_EVAL_NOREF")) continue;
                        }
                    float rstat[PRNS];
                    int rbin[PRNS], rtau[PRNS];
                    uint64_t t0 = now_us();
                    ref_search(&ref, w, iq, K, rstat, rbin, rtau);
                    t_ref += now_us() - t0;
                    for (int p = 0; p < PRNS; ++p)
                        {
                            int s = -1;
                            for (int u = 0; u < PRESENT; ++u)
                                if (prn[u] == p) s = u;
                            fprintf(out, "%d,%.1f,%d,%d,%d,%.1f,%.2f,fft,0,%.5f,%d,%d\n", K, cn0, tr, p + 1, s >= 0,
                                    s >= 0 ? fd[s] : 0.0, s >= 0 ? tau[s] : 0.0, rstat[p], rbin[p], rtau[p]);
                        }
                    for (int ri = 0; ri < nrms; ++ri)
                        {
                            gnss_hmx_request rq;
                            fill_request(&rq, PRNS, GNSS_HMX_MODE_DEEP, GNSS_HMX_FLAG_NONCOH, (uint32_t)K, rms[ri]);
                            t0 = now_us();
                            const int rc = gnss_hmx_run(h, (const unsigned char *)&rq, sizeof(rq),
                                                        (const unsigned char *)iq,
                                                        (int)(sizeof(int16_t) * 2 * N * (size_t)K), resp,
                                                        (int)resp_bytes(PRNS));
                            t_hmx += now_us() - t0;
                            ++n_hmx;
                            const gnss_hmx_summary *sm = (const gnss_hmx_summary *)resp;
                            if (rc != 0 || sm->status != 0)
                                {
                                    fprintf(stderr, "HMX failed rc=0x%x status=0x%x\n", rc, sm->status);
                                    return 1;
                                }
                            const gnss_hmx_prn_result *res = (const gnss_hmx_prn_result *)(resp + sizeof(*sm));
                            for (int p = 0; p < PRNS; ++p)
                                {
                                    int s = -1;
                                    for (int u = 0; u < PRESENT; ++u)
                                        if (prn[u] == p) s = u;
                                    fprintf(out, "%d,%.1f,%d,%d,%d,%.1f,%.2f,hmx,%.0f,%.5f,%u,%u\n", K, cn0, tr,
                                            p + 1, s >= 0, s >= 0 ? fd[s] : 0.0, s >= 0 ? tau[s] : 0.0, rms[ri],
                                            res[p].statistic, res[p].best_bin, res[p].code_phase);
                                }
                        }
                }
            printf("K=%d cn0=%.1f done (ref %.1f ms/trial, hmx %.1f ms/call)\n", K, cn0,
                   t_ref / 1e3 / ((cn0 - lo) / step + 1) / trials, n_hmx ? t_hmx / 1e3 / n_hmx : 0.0);
            fflush(stdout);
            fflush(out);
        }
    fclose(out);
    gnss_hmx_close(h);
    return 0;
}

/* ------------------------------------------------------------ scale */
static int cmp_u64(const void *a, const void *b)
{
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

static int run_scale(const char *path, int reps)
{
    FILE *f = fopen(path, "rb");
    int16_t *iq = malloc(sizeof(int16_t) * 2 * N * MAXK);
    if (f == NULL || fread(iq, sizeof(int16_t), 2 * N * MAXK, f) != 2 * N * MAXK)
        {
            fprintf(stderr, "cannot read %d ms from %s\n", MAXK, path);
            return 2;
        }
    fclose(f);
    remote_handle64 h = 0;
    uint64_t t0 = now_us();
    if (open_handle(&h) != 0) return 1;
    const uint64_t open_us = now_us() - t0;
    unsigned char *resp = malloc(resp_bytes(PRNS));
    const gnss_hmx_summary *sm = (const gnss_hmx_summary *)resp;
    gnss_hmx_request rq;
    uint64_t *wall = malloc(sizeof(uint64_t) * (size_t)reps);
    uint64_t *act = malloc(sizeof(uint64_t) * (size_t)reps);
    uint64_t *scan = malloc(sizeof(uint64_t) * (size_t)reps);
    uint64_t *aux = malloc(sizeof(uint64_t) * (size_t)reps);
#define CALL(bytes)                                                                                          \
    gnss_hmx_run(h, (const unsigned char *)&rq, sizeof(rq), (const unsigned char *)iq, (int)(bytes), resp,     \
                 (int)resp_bytes(rq.prn_count))
    /* first call of the session: DSP init, VTCM, code tiles of 32 PRNs */
    fill_request(&rq, MAXP, GNSS_HMX_MODE_DEEP, GNSS_HMX_FLAG_PIPELINE, 1u, 32.0f);
    t0 = now_us();
    if (CALL(4 * N) != 0 || sm->status != 0) return 1;
    printf("first call: open %.3f ms, call %.3f ms (init %.3f ms, code tiles %.3f ms, cached %u)\n",
           open_us / 1e3, (now_us() - t0) / 1e3, sm->init_us / 1e3, sm->weights_us / 1e3, sm->weights_cached);
    /* tile rebuild */
    for (int i = 0; i < reps; ++i)
        {
            fill_request(&rq, MAXP, GNSS_HMX_MODE_DEEP, GNSS_HMX_FLAG_PIPELINE | GNSS_HMX_FLAG_RELOAD, 1u, 32.0f);
            t0 = now_us();
            if (CALL(4 * N) != 0 || sm->status != 0) return 1;
            wall[i] = now_us() - t0;
            aux[i] = sm->weights_us;
        }
    qsort(wall, (size_t)reps, 8, cmp_u64);
    qsort(aux, (size_t)reps, 8, cmp_u64);
    printf("reload: wall median %.3f ms, code tiles 32 PRN median %.3f ms\n", wall[reps / 2] / 1e3,
           aux[reps / 2] / 1e3);
    /* K = 20 dwells, PRN count (cost of one PRN per call against a batch) */
    printf("noncoh K=20 bins %u: prns wall_med_ms wall_min_ms per_prn_ms act_ms scan_ms\n", (unsigned)BINS);
    {
        static const uint32_t np[] = {1, 8, 16, 32};
        for (size_t i = 0; i < sizeof(np) / sizeof(np[0]); ++i)
            {
                if (np[i] > MAXP) continue;
                fill_request(&rq, np[i], GNSS_HMX_MODE_DEEP, GNSS_HMX_FLAG_NONCOH, 20u, 32.0f);
                (void)CALL(4 * N * 20);
                for (int r = 0; r < reps; ++r)
                    {
                        t0 = now_us();
                        if (CALL(4 * N * 20) != 0 || sm->status != 0) return 1;
                        wall[r] = now_us() - t0;
                        act[r] = sm->act_us;
                        scan[r] = sm->scan_us_min;
                    }
                qsort(wall, (size_t)reps, 8, cmp_u64);
                qsort(act, (size_t)reps, 8, cmp_u64);
                qsort(scan, (size_t)reps, 8, cmp_u64);
                printf("NC %u %.3f %.3f %.3f %.3f %.3f\n", np[i], wall[reps / 2] / 1e3, wall[0] / 1e3,
                       wall[reps / 2] / 1e3 / np[i], act[reps / 2] / 1e3, scan[reps / 2] / 1e3);
            }
    }
    gnss_hmx_close(h);
    return 0;
}

/* ------------------------------------------------------------ rec */
/* gnss_hmx_eval rec <file> <fs_hz> <K> <groups> <step_ms> <noise_db_list> <threads> <out.csv>
   Recorded signals: groups of K consecutive 1-ms dwells, one group every step_ms,
   searched by HMX (NONCOH, rho = 32) and by the FFTW single-precision search with
   the same statistic Lambda_1, after adding white noise (each level in dB raises the
   noise floor of the recording). 5-MHz recordings are resampled to 4096 samples
   per ms. One CSV row per (noise level, group, PRN, engine). */
static int run_rec(const char *path, int fs, int K, int groups, int step_ms, const char *db_list, int threads,
                   const char *out_path)
{
    double dbs[8];
    int ndb = 0;
    for (const char *s = db_list; *s && ndb < 8;)
        {
            dbs[ndb++] = strtod(s, (char **)&s);
            if (*s == ',') ++s;
        }
    make_chips();
    (void)fftwf_import_wisdom_from_filename("fftwf_eval.wisdom");
    fft_ref ref;
    ref_init(&ref, threads);
    ref_worker w[16];
    for (int t = 0; t < threads; ++t)
        {
            w[t].r = &ref;
            w[t].t = t;
            w[t].buf = fftwf_alloc_complex(N);
            w[t].inv = fftwf_plan_dft_1d(N, w[t].buf, w[t].buf, FFTW_BACKWARD, FFTW_MEASURE);
        }
    (void)fftwf_export_wisdom_to_filename("fftwf_eval.wisdom");
    FILE *f = fopen(path, "rb");
    if (f == NULL) return 2;
    remote_handle64 h = 0;
    if (open_handle(&h) != 0) return 1;
    unsigned char *resp = malloc(resp_bytes(PRNS));
    const int src_n = fs == 5000000 ? 5000 : N;
    int16_t *raw = malloc(sizeof(int16_t) * 2 * N * (size_t)K);
    int16_t *iq = malloc(sizeof(int16_t) * 2 * N * (size_t)K);
    int16_t *src = malloc(sizeof(int16_t) * 2 * (size_t)src_n);
    gnss_hvx_complex32 *in5 = malloc(sizeof(gnss_hvx_complex32) * 5000), *out4 = malloc(sizeof(gnss_hvx_complex32) * N);
    FILE *out = fopen(out_path, "w");
    fprintf(out, "K,noise_db,group,prn,backend,stat,bin,tau,pkmean\n");
    for (int g = 0; g < groups; ++g)
        {
            for (int k = 0; k < K; ++k)
                {
                    const off_t off = ((off_t)g * step_ms + k) * (fs / 1000) * 4;
                    if (fseeko(f, off, SEEK_SET) != 0 || fread(src, sizeof(int16_t), 2 * (size_t)src_n, f) != 2 * (size_t)src_n)
                        goto done;
                    if (src_n == N)
                        memcpy(raw + (size_t)k * 2 * N, src, sizeof(int16_t) * 2 * N);
                    else
                        {
                            for (int n = 0; n < 5000; ++n)
                                {
                                    in5[n].real = src[2 * n];
                                    in5[n].imag = src[2 * n + 1];
                                }
                            gnss_hvx_resample_5000_to_4096(in5, out4);
                            for (int n = 0; n < N; ++n)
                                {
                                    raw[(size_t)k * 2 * N + 2 * n] = (int16_t)lrintf(out4[n].real);
                                    raw[(size_t)k * 2 * N + 2 * n + 1] = (int16_t)lrintf(out4[n].imag);
                                }
                        }
                }
            double p2 = 0.0;
            for (size_t i = 0; i < 2 * (size_t)N * K; ++i) p2 += (double)raw[i] * raw[i];
            const double sig = sqrt(p2 / (2.0 * N * K));
            for (int li = 0; li < ndb; ++li)
                {
                    g_rng = 0x9e3779b97f4a7c15ull ^ ((uint64_t)g << 20) ^ (uint64_t)(li + 1) ^ ((uint64_t)K << 48);
                    const double add = sig * sqrt(pow(10.0, dbs[li] / 10.0) - 1.0);
                    for (size_t i = 0; i < 2 * (size_t)N * K; ++i)
                        {
                            double v = raw[i] + (add > 0.0 ? add * grand() : 0.0);
                            v = v > 32767.0 ? 32767.0 : (v < -32768.0 ? -32768.0 : v);
                            iq[i] = (int16_t)lrint(v);
                        }
                    float rstat[PRNS];
                    int rbin[PRNS], rtau[PRNS];
                    ref.perbin = g_ref_clip == 2;
                    if (g_ref_clip == 1)
                        {
                            /* control: the FFT search on input clipped like the int8 activations,
                               at 127/32 RMS of each dwell and component (before the wipe-off) */
                            static int16_t *cl;
                            if (cl == NULL) cl = malloc(sizeof(int16_t) * 2 * N * MAXK);
                            for (int k = 0; k < K; ++k)
                                {
                                    const int16_t *d = iq + (size_t)k * 2 * N;
                                    double e = 0.0;
                                    for (int i = 0; i < 2 * N; ++i) e += (double)d[i] * d[i];
                                    const double lim = 127.0 / 32.0 * sqrt(e / (2.0 * N));
                                    for (int i = 0; i < 2 * N; ++i)
                                        {
                                            const double v = d[i] > lim ? lim : (d[i] < -lim ? -lim : d[i]);
                                            cl[(size_t)k * 2 * N + i] = (int16_t)lrint(v);
                                        }
                                }
                            ref_search(&ref, w, cl, K, rstat, rbin, rtau);
                        }
                    else
                        {
                            if (getenv("NOREF") == NULL) ref_search(&ref, w, iq, K, rstat, rbin, rtau); else { memset(rstat, 0, sizeof(rstat)); memset(rbin, 0, sizeof(rbin)); memset(rtau, 0, sizeof(rtau)); }
                        }
                    gnss_hmx_request rq;
                    for (uint32_t p0 = 0; p0 < PRNS; p0 += MAXP)
                        {
                            fill_request(&rq, MAXP, GNSS_HMX_MODE_DEEP, GNSS_HMX_FLAG_NONCOH, (uint32_t)K, 32.0f);
                            for (uint32_t p = 0; p < MAXP; ++p) rq.prns[p] = p0 + p + 1u;
                            const uint64_t tw = now_us();
                            const int rc = gnss_hmx_run(h, (const unsigned char *)&rq, sizeof(rq), (const unsigned char *)iq,
                                                        (int)(sizeof(int16_t) * 2 * N * (size_t)K), resp, (int)resp_bytes(MAXP));
                            fprintf(stderr, "T %d %u %.3f\n", g, p0, (now_us() - tw) / 1e3);
                            const gnss_hmx_summary *sm = (const gnss_hmx_summary *)resp;
                            if (rc != 0 || sm->status != 0) return 1;
                            const gnss_hmx_prn_result *res = (const gnss_hmx_prn_result *)(resp + sizeof(*sm));
                            for (uint32_t p = 0; p < MAXP; ++p)
                                {
                                    if (getenv("NOREF") == NULL)
                                        fprintf(out, "%d,%.1f,%d,%d,fft,%.5f,%d,%d\n", K, dbs[li], g, p0 + p + 1, rstat[p0 + p], rbin[p0 + p], rtau[p0 + p]);
                                    double gs = 0.0;
                                    for (int d = 0; d < BINS; ++d) gs += res[p].bin_sum[d];
                                    fprintf(out, "%d,%.1f,%d,%d,hmx,%.5f,%u,%u,%.6f\n", K, dbs[li], g, p0 + p + 1, res[p].statistic,
                                            res[p].best_bin, res[p].code_phase, res[p].peak / (gs / ((double)BINS * N)));
                                }
                        }
                }
            fflush(out);
        }
done:
    fclose(out);
    fclose(f);
    gnss_hmx_close(h);
    return 0;
}

int main(int argc, char **argv)
{
    if (getenv("GNSS_EVAL_BITS")) g_bits = atoi(getenv("GNSS_EVAL_BITS"));
    if (getenv("GNSS_EVAL_CW_DB")) g_cw_db = atof(getenv("GNSS_EVAL_CW_DB"));
    if (getenv("GNSS_EVAL_REF_CLIP")) g_ref_clip = atoi(getenv("GNSS_EVAL_REF_CLIP"));
    if (argc >= 10 && strcmp(argv[1], "rec") == 0)
        {
            return run_rec(argv[2], atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), argv[7], atoi(argv[8]),
                           argv[9]);
        }
    if (argc >= 10 && strcmp(argv[1], "roc") == 0)
        {
            return run_roc(atoi(argv[2]), atoi(argv[3]), atof(argv[4]), atof(argv[5]), atof(argv[6]), argv[7],
                           atoi(argv[8]), argv[9], argc > 10 ? strtoull(argv[10], NULL, 0) : 12345u);
        }
    if (argc >= 4 && strcmp(argv[1], "scale") == 0)
        {
            return run_scale(argv[2], atoi(argv[3]));
        }
    fprintf(stderr,
            "usage: %s roc <K> <trials> <cn0_lo> <cn0_hi> <step> <rms_list> <threads> <out.csv> [seed]\n"
            "       %s scale <iq_file (>= 32 ms sc16 at 4.096 MHz)> <reps>\n",
            argv[0], argv[0]);
    return 2;
}
