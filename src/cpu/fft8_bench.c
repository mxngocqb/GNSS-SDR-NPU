/* FFT PCPS on the CPU at 8 MHz, the CPU side of the formulation comparison (one dwell of 1 ms, 32 PRNs,
 * 80 bins of 250 Hz from -10 kHz, N = 8000 code phases), on the decimated samples of PocketSDR-NPU (dump of
 * dec_dump). Per ms: four forward FFTs of the dwell wiped by fi + {0, 250, 500, 750} Hz (fi: the IF of the
 * segment); bins 1 kHz apart are circular shifts of these spectra; per PRN and bin: product with the conjugate
 * code spectrum, inverse FFT, |R|^2 accumulated over K ms; peak per PRN. FFTW single precision, measured plans;
 * the (PRN, bin) pairs are split over T threads.
 *   fft8_bench <dump> <nseg> <K> <threads> [bins fmin step]   -> median and min wall time of a 32-PRN search
 */
#include <fftw3.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define KMAX 20
static int NB = 80, FMIN = -10000, STEP = 250, NRES = 4;
#define P 32
#define MAXRES 4
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static void ca(int prn, int8_t *c)
{
    static const int tp[32][2] = {{2,6},{3,7},{4,8},{5,9},{1,9},{2,10},{1,8},{2,9},{3,10},{2,3},{3,4},{5,6},{6,7},{7,8},{8,9},{9,10},
                                  {1,4},{2,5},{3,6},{4,7},{5,8},{6,9},{1,3},{4,6},{5,7},{6,8},{7,9},{8,10},{1,6},{2,7},{3,8},{4,9}};
    int g1[10], g2[10];
    for (int i = 0; i < 10; i++) g1[i] = g2[i] = 1;
    for (int i = 0; i < 1023; i++) {
        c[i] = (g1[9] ^ g2[tp[prn - 1][0] - 1] ^ g2[tp[prn - 1][1] - 1]) ? -1 : 1;
        int f1 = g1[2] ^ g1[9], f2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9];
        memmove(g1 + 1, g1, 9 * sizeof(int)); memmove(g2 + 1, g2, 9 * sizeof(int)); g1[0] = f1; g2[0] = f2;
    }
}
static int N, K, T;
static fftwf_complex *X[MAXRES], *C[P];
static float *A;
static fftwf_plan pb;
static void *work(void *arg)
{
    const int id = (int)(intptr_t)arg;
    fftwf_complex *b = fftwf_alloc_complex(N);
    for (int u = id; u < P * NB; u += T) {
        const int p = u / NB, j = u % NB;
        const int fq = FMIN + STEP * j, q = ((fq % 1000) + 1000) % 1000 / STEP, m = (fq - STEP * q) / 1000;
        const fftwf_complex *xs = X[q], *c = C[p];
        const int mm = ((m % N) + N) % N;   /* circular shift, two contiguous parts */
        for (int part = 0; part < 2; part++) {
            const int k0 = part ? N - mm : 0, k1 = part ? N : N - mm, off = part ? mm - N : mm;
            for (int kk = k0; kk < k1; kk++) {
                const int ks = kk + off;
                b[kk][0] = xs[ks][0] * c[kk][0] - xs[ks][1] * c[kk][1];
                b[kk][1] = xs[ks][0] * c[kk][1] + xs[ks][1] * c[kk][0];
            }
        }
        fftwf_execute_dft(pb, b, b);
        float *ac = A + (size_t)u * N;
        for (int n = 0; n < N; n++) ac[n] += b[n][0] * b[n][0] + b[n][1] * b[n][1];
    }
    fftwf_free(b);
    return NULL;
}
int main(int argc, char **argv)
{
    if (argc < 5) return 2;
    const int nseg = atoi(argv[2]); K = atoi(argv[3]); T = atoi(argv[4]);
    if (argc > 7) { NB = atoi(argv[5]); FMIN = atoi(argv[6]); STEP = atoi(argv[7]); NRES = 1000 / STEP; }
    FILE *f = fopen(argv[1], "rb");
    double *fsv = malloc(8 * nseg), *fiv = malloc(8 * nseg); int8_t **iq = malloc(sizeof(int8_t *) * nseg);
    for (int g = 0; g < nseg; g++) {
        double h[3]; int nf;
        if (fread(h, 8, 3, f) != 3 || fread(&nf, 4, 1, f) != 1) return 3;
        float fds[256]; if (fread(fds, 4, nf, f) != (size_t)nf) return 3;
        fsv[g] = h[0]; fiv[g] = h[1]; N = (int)h[2];
        iq[g] = malloc((size_t)2 * KMAX * N);
        if (fread(iq[g], 1, (size_t)2 * KMAX * N, f) != (size_t)2 * KMAX * N) return 3;
    }
    fclose(f);
    fftwf_complex *a = fftwf_alloc_complex(N);
    for (int q = 0; q < MAXRES; q++) X[q] = fftwf_alloc_complex(N);
    fftwf_plan pf = fftwf_plan_dft_1d(N, a, a, FFTW_FORWARD, FFTW_MEASURE);
    fftwf_complex *tmp = fftwf_alloc_complex(N);
    pb = fftwf_plan_dft_1d(N, tmp, tmp, FFTW_BACKWARD, FFTW_MEASURE);
    int8_t ch[1023];
    for (int p = 0; p < P; p++) {
        ca(p + 1, ch);
        for (int n = 0; n < N; n++) { a[n][0] = ch[(int)((int64_t)n * 1023 / N)]; a[n][1] = 0; }
        fftwf_execute(pf);
        C[p] = fftwf_alloc_complex(N);
        for (int k = 0; k < N; k++) { C[p][k][0] = a[k][0]; C[p][k][1] = -a[k][1]; }
    }
    float *cs = malloc(sizeof(float) * MAXRES * N), *sn = malloc(sizeof(float) * MAXRES * N);
    A = fftwf_alloc_real((size_t)P * NB * N);
    double *t = malloc(sizeof(double) * nseg), sink = 0, tab_fi = 1e30;
    for (int g = 0; g < nseg; g++) {
        if (fiv[g] != tab_fi) {
            for (int q = 0; q < NRES; q++) for (int n = 0; n < N; n++) {
                double w = -2 * M_PI * (fiv[g] + (double)STEP * q) * n / fsv[g]; cs[q * N + n] = cos(w); sn[q * N + n] = sin(w);
            }
            tab_fi = fiv[g];
        }
        double t0 = now();
        memset(A, 0, sizeof(float) * (size_t)P * NB * N);
        for (int k = 0; k < K; k++) {
            const int8_t *x = iq[g] + (size_t)2 * N * k;
            for (int q = 0; q < NRES; q++) {
                for (int n = 0; n < N; n++) {
                    float re = x[2 * n], im = x[2 * n + 1];
                    a[n][0] = re * cs[q * N + n] - im * sn[q * N + n]; a[n][1] = re * sn[q * N + n] + im * cs[q * N + n];
                }
                fftwf_execute(pf);
                memcpy(X[q], a, sizeof(fftwf_complex) * N);
            }
            pthread_t th[16];
            for (int i = 1; i < T; i++) pthread_create(&th[i], NULL, work, (void *)(intptr_t)i);
            work((void *)0);
            for (int i = 1; i < T; i++) pthread_join(th[i], NULL);
        }
        for (int p = 0; p < P; p++) {
            float mx = 0; const float *ac = A + (size_t)p * NB * N;
            for (int i = 0; i < NB * N; i++) if (ac[i] > mx) mx = ac[i];
            sink += mx;
        }
        t[g] = (now() - t0) * 1e3;
    }
    qsort(t, nseg, sizeof(double), cmpd);
    printf("FFT PCPS N=%d, 32 PRNs x %d bins x %d ms, %d threads: median %.2f ms, min %.2f ms  [%g]\n", N, NB, K, T, t[nseg / 2], t[0], sink > 0 ? 1.0 : 0.0);
    return 0;
}
