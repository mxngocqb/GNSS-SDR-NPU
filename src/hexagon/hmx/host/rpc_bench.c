/* Cost of a call and of filling the matrix product, chip-rate HMX search (gnss_chip_dsp.c).
 *   rpc_bench <sc16 file, 4.096 MHz> <groups> <step_ms>
 *   E  empty FastRPC call with a payload of b bytes (no NPU work): wall time
 *   P  n PRNs per call, K = 20 ms, dwells built in the call: wall, NPU build, NPU search, host CPU time
 *   R  n PRNs per call searching the dwells kept in VTCM (reuse)
 *   K  K ms per call, 32 PRNs and 1 PRN
 * All values are medians, in ms. */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "AEEStdErr.h"
#include "remote.h"

#include "gnss_hmx.h"
#include "gnss_hmx_types.h"

#define N GNSS_HMX_N
#define REUSE 256u
#define EMPTY 0x40000u
#ifndef FMIN
#define FMIN (-5000)
#define FSTEP 500
#endif

static double now_ms(clockid_t c)
{
    struct timespec ts;
    clock_gettime(c, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
static int cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
static double med(double *v, int n)
{
    qsort(v, (size_t)n, sizeof(double), cmp_d);
    return v[n / 2];
}

static remote_handle64 h;
static gnss_hmx_request rq;
static unsigned char *resp;
static const gnss_hmx_summary *sm;
static size_t rbytes;

static int call(uint32_t np, uint32_t flags, const void *buf, size_t bytes, double *wall, double *cpu)
{
    rq.prn_count = np;
    for (uint32_t i = 0; i < np; ++i) rq.prns[i] = i + 1u;
    rq.flags = GNSS_HMX_FLAG_NONCOH | flags;
    const double c0 = now_ms(CLOCK_PROCESS_CPUTIME_ID), t0 = now_ms(CLOCK_MONOTONIC);
    const int rc = gnss_hmx_run(h, (const unsigned char *)&rq, sizeof(rq), (const unsigned char *)buf, (int)bytes, resp,
                                (int)rbytes);
    *wall = now_ms(CLOCK_MONOTONIC) - t0;
    *cpu = now_ms(CLOCK_PROCESS_CPUTIME_ID) - c0;
    if (rc != 0 || sm->status != 0)
        {
            fprintf(stderr, "call failed rc 0x%x status 0x%x\n", rc, sm->status);
            exit(1);
        }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 4) return 2;
    const int groups = atoi(argv[2]), step = atoi(argv[3]), KMAX = 20;
    FILE *f = fopen(argv[1], "rb");
    const size_t gbytes = sizeof(int16_t) * 2 * N * KMAX;
    char *iq = malloc(gbytes * groups);
    for (int g = 0; g < groups; ++g)
        if (fseeko(f, (off_t)g * step * N * 4, SEEK_SET) != 0 || fread(iq + g * gbytes, 1, gbytes, f) != gbytes) return 2;
    fclose(f);
    struct remote_rpc_control_unsigned_module um = {.domain = CDSP_DOMAIN_ID, .enable = 1};
    (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    if (gnss_hmx_open(gnss_hmx_URI CDSP_DOMAIN, &h) != 0) return 1;
    rbytes = sizeof(gnss_hmx_summary) + 32 * sizeof(gnss_hmx_prn_result);
    resp = malloc(rbytes);
    sm = (const gnss_hmx_summary *)resp;
    memset(&rq, 0, sizeof(rq));
    rq.magic = GNSS_HMX_MAGIC;
    rq.version = GNSS_HMX_VERSION;
    rq.doppler_min_hz = FMIN;
    rq.doppler_step_hz = FSTEP;
    rq.sample_rate_hz = N * 1000u;
    rq.mode = GNSS_HMX_MODE_DEEP;
    rq.deep_encoding = 2u;
    rq.target_rms = 32.0f;
    rq.dwells = KMAX;
    double w, c, *a = malloc(sizeof(double) * 4000), *b = malloc(sizeof(double) * 4000), *d = malloc(sizeof(double) * 4000),
                 *e = malloc(sizeof(double) * 4000);
    call(32, 0, iq, gbytes, &w, &c); /* first call: weights, tables */
    /* E: empty calls */
    static const size_t sz[] = {256, 4096, 16384, 65536, 327680, 1048576, 4194304, 16777216};
    char *big = malloc(sz[7]);
    memset(big, 1, sz[7]);
    for (size_t i = 0; i < sizeof(sz) / sizeof(sz[0]); ++i)
        {
            const int reps = sz[i] > 4194304 ? 60 : 300;
            for (int r = 0; r < reps; ++r)
                {
                    call(1, EMPTY, big, sz[i], &w, &c);
                    a[r] = w;
                    b[r] = c;
                }
            printf("E %zu %.4f %.4f\n", sz[i], med(a, reps), med(b, reps));
        }
    /* P: n PRNs per call, fresh dwells; R: reuse */
    static const uint32_t np[] = {1, 2, 4, 8, 16, 32};
    for (size_t i = 0; i < sizeof(np) / sizeof(np[0]); ++i)
        {
            int n = 0;
            for (int g = 0; g < groups; ++g)
                for (int r = 0; r < (np[i] < 8 ? 4 : 1); ++r, ++n)
                    {
                        call(np[i], 0, iq + g * gbytes, gbytes, &w, &c);
                        a[n] = w;
                        b[n] = sm->act_us / 1e3;
                        d[n] = sm->scan_us_min / 1e3;
                        e[n] = c;
                    }
            printf("P %u %.4f %.4f %.4f %.4f\n", np[i], med(a, n), med(b, n), med(d, n), med(e, n));
        }
    for (size_t i = 0; i < sizeof(np) / sizeof(np[0]); ++i)
        {
            int n = 0;
            for (int g = 0; g < groups; ++g)
                {
                    call(1, 0, iq + g * gbytes, gbytes, &w, &c);
                    for (int r = 0; r < (np[i] < 8 ? 4 : 1); ++r, ++n)
                        {
                            call(np[i], REUSE, big, 16384, &w, &c);
                            a[n] = w;
                            d[n] = sm->scan_us_min / 1e3;
                            e[n] = c;
                        }
                }
            printf("R %u %.4f %.4f %.4f\n", np[i], med(a, n), med(d, n), med(e, n));
        }
    /* K: dwells per call */
    static const uint32_t ks[] = {1, 2, 5, 10, 20};
    for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); ++i)
        for (uint32_t pp = 1; pp <= 32; pp += 31)
            {
                rq.dwells = ks[i];
                int n = 0;
                for (int g = 0; g < groups; ++g, ++n)
                    {
                        call(pp, 0, iq + g * gbytes, sizeof(int16_t) * 2 * N * ks[i], &w, &c);
                        a[n] = w;
                        b[n] = sm->act_us / 1e3;
                        d[n] = sm->scan_us_min / 1e3;
                        e[n] = (double)sm->hmx_macs_per_scan;
                    }
                printf("K %u %u %.4f %.4f %.4f %.0f\n", ks[i], pp, med(a, n), med(b, n), med(d, n), e[0]);
            }
    gnss_hmx_close(h);
    return 0;
}
