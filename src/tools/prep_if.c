/* Prepares the Pocket SDR recording of Suzuki (arXiv 2611.18186) for a
 * like-for-like acquisition comparison.
 *
 *   prep_if <L1L2L5E5b_24MHz_..._300s.bin> <out_prefix> <nseg> <t0_s> <step_s> <len_s>
 *
 * Input: RAW16 (4 channels, 2-bit I and Q each, 24 MHz); channel 1 is L1 with
 * F_LO = 1568 MHz (IF of GPS L1: 7.42 MHz). Decoding as bench_sdr_acq/sdr_rcv.
 * For every segment and every added-noise level X (0, 3, 6, 9 dB above the
 * noise floor of the recording) it writes
 *   <prefix>_<X>dB.i8x2  I and -Q as int8 at 24 MHz, the INT8X2 input of
 *                        bench_sdr_acq (which reads (I, -Q) into 4-bit IQ)
 *   <prefix>_<X>dB.sc16  the same samples mixed to baseband and resampled
 *                        64/375 to 4.096 MHz complex int16 for the HMX search
 * Both outputs come from the same 4-bit quantized samples, so both pipelines
 * search the same signal. The 0 dB level is the recording itself (+-1, +-3);
 * the others add white Gaussian noise (fixed seed) and are rescaled so that
 * the total RMS stays at the RMS of the recording before rounding to [-7, 7]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FS 24e6
#define FI 7.42e6
#define TAPS 256 /* input samples per output sample */
#define PHASES 64
#define UP 64
#define DOWN 375

static const int valI[4] = {1, 3, -1, -3};
static const int valQ[4] = {-1, -3, 1, 3};
static float g_h[PHASES][TAPS];

static double sinc(double x) { return fabs(x) < 1e-12 ? 1.0 : sin(M_PI * x) / (M_PI * x); }

static double bessel0(double x)
{
    double s = 1.0, t = 1.0;
    for (int k = 1; k < 40; ++k)
        {
            t *= (x / (2.0 * k)) * (x / (2.0 * k));
            s += t;
        }
    return s;
}

static void design(void)
{
    /* low-pass for the 4.096 MHz complex output: pass 1.75 MHz, cut 2.05 MHz */
    const double fc = 1.9e6 / FS;
    const double beta = 7.0;
    for (int p = 0; p < PHASES; ++p)
        {
            double sum = 0.0;
            for (int k = 0; k < TAPS; ++k)
                {
                    /* position of input k relative to the output sample at frac p/64 */
                    const double t = (k - TAPS / 2 + 1) - (double)p / PHASES;
                    const double w = 2.0 * (k + 0.5 - (double)p / PHASES + 0.5 - 0.0) / TAPS - 1.0;
                    const double win = fabs(w) > 1.0 ? 0.0 : bessel0(beta * sqrt(1.0 - w * w)) / bessel0(beta);
                    const double h = 2.0 * fc * sinc(2.0 * fc * t) * win;
                    g_h[p][k] = (float)h;
                    sum += h;
                }
            for (int k = 0; k < TAPS; ++k) g_h[p][k] /= (float)sum;
        }
}

static uint64_t g_rng = 88172645463325252ull;
static double urand(void)
{
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return ((g_rng * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
}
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

int main(int argc, char **argv)
{
    if (argc < 7) return 2;
    const int nseg = atoi(argv[3]);
    const double t0 = atof(argv[4]), step = atof(argv[5]), len = atof(argv[6]);
    const size_t n = (size_t)(len * FS);
    static const double levels[] = {0.0, 3.0, 6.0, 9.0};
    FILE *fp = fopen(argv[1], "rb");
    if (fp == NULL) return 1;
    uint8_t *raw = malloc(2 * n);
    float *in = malloc(sizeof(float) * 2 * n);
    FILE *f8[4], *f16[4];
    for (int l = 0; l < 4; ++l)
        {
            char name[512];
            snprintf(name, sizeof(name), "%s_%.0fdB.i8x2", argv[2], levels[l]);
            f8[l] = fopen(name, "wb");
            snprintf(name, sizeof(name), "%s_%.0fdB.sc16", argv[2], levels[l]);
            f16[l] = fopen(name, "wb");
        }
    design();
    const size_t nout = (size_t)(len * 4.096e6);
    for (int g = 0; g < nseg; ++g)
        {
            if (fseeko(fp, (off_t)((t0 + g * step) * FS) * 2, SEEK_SET) != 0 || fread(raw, 2, n, fp) != n)
                {
                    fprintf(stderr, "segment %d: read error\n", g);
                    return 1;
                }
            double p = 0.0;
            for (size_t i = 0; i < n; ++i)
                {
                    const uint8_t b = raw[2 * i];
                    in[2 * i] = (float)valI[b & 3];
                    in[2 * i + 1] = (float)valQ[(b >> 2) & 3];
                    p += in[2 * i] * in[2 * i] + in[2 * i + 1] * in[2 * i + 1];
                }
            const double sig = sqrt(p / (2.0 * n)); /* RMS per component */
            for (int l = 0; l < 4; ++l)
                {
                    int8_t *o8 = malloc(2 * n);
                    float *q = malloc(sizeof(float) * 2 * n); /* quantized values */
                    g_rng = 0x9e3779b97f4a7c15ull ^ ((uint64_t)g << 20) ^ (uint64_t)(l + 1);
                    const double add = sig * sqrt(pow(10.0, levels[l] / 10.0) - 1.0);
                    const double s = l == 0 ? 1.0 : 1.0 / sqrt(pow(10.0, levels[l] / 10.0)); /* keep RMS */
                    for (size_t i = 0; i < 2 * n; ++i)
                        {
                            double v = in[i];
                            if (l > 0) v = s * (v + add * grand());
                            double r = floor(v + 0.5);
                            r = r > 7 ? 7 : (r < -7 ? -7 : r);
                            q[i] = (float)r;
                        }
                    for (size_t i = 0; i < n; ++i)
                        {
                            o8[2 * i] = (int8_t)q[2 * i];
                            o8[2 * i + 1] = (int8_t)(-q[2 * i + 1]); /* bench reads (I, -Q) */
                        }
                    fwrite(o8, 2, n, f8[l]);
                    /* mix to baseband, then resample 64/375 */
                    float *mix = malloc(sizeof(float) * 2 * n);
                    const double w = -2.0 * M_PI * FI / FS;
                    for (size_t i = 0; i < n; ++i)
                        {
                            const double ph = fmod(w * (double)i, 2.0 * M_PI);
                            const float c = (float)cos(ph), sn = (float)sin(ph);
                            mix[2 * i] = q[2 * i] * c - q[2 * i + 1] * sn;
                            mix[2 * i + 1] = q[2 * i] * sn + q[2 * i + 1] * c;
                        }
                    int16_t *o16 = malloc(sizeof(int16_t) * 2 * nout);
                    for (size_t m = 0; m < nout; ++m)
                        {
                            const uint64_t pos = (uint64_t)m * DOWN; /* in 1/64 input samples */
                            const long idx = (long)(pos / UP);
                            const int ph = (int)(pos % UP);
                            float re = 0.0f, im = 0.0f;
                            for (int k = 0; k < TAPS; ++k)
                                {
                                    const long j = idx + k - TAPS / 2 + 1;
                                    if (j < 0 || j >= (long)n) continue;
                                    re += g_h[ph][k] * mix[2 * j];
                                    im += g_h[ph][k] * mix[2 * j + 1];
                                }
                            float vr = re * 2000.0f, vi = im * 2000.0f;
                            o16[2 * m] = (int16_t)lrintf(vr > 32767 ? 32767 : (vr < -32768 ? -32768 : vr));
                            o16[2 * m + 1] = (int16_t)lrintf(vi > 32767 ? 32767 : (vi < -32768 ? -32768 : vi));
                        }
                    fwrite(o16, 4, nout, f16[l]);
                    free(o8);
                    free(q);
                    free(mix);
                    free(o16);
                }
            fprintf(stderr, "segment %d of %d: RMS per component %.3f\n", g + 1, nseg, sig);
        }
    for (int l = 0; l < 4; ++l)
        {
            fclose(f8[l]);
            fclose(f16[l]);
        }
    return 0;
}
