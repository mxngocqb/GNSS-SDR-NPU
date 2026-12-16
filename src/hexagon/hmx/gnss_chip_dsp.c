/* HMX acquisition at chip rate (cDSP side), same RPC interface as gnss_hmx_dsp.c.
 *
 * The samples of one millisecond are integrated over every C/A chip interval, in 4 sub-chip
 * phases p = 0..3: chip m of phase p covers [(m + p/4) T_c, (m + 1 + p/4) T_c), with the
 * boundary samples weighted by the fraction of their interval inside (T_c = 4096/1023
 * samples), so that the intervals of every code-phase hypothesis match the code exactly. The chip sums of
 * every phase and Doppler bin are multiplied by the 1023 x 1023 circulant code matrix:
 *
 *   R_{d,p}(k) = sum_m y_{d,p}(m) c((m - k) mod 1023)  ~  R_d(tau = (k + p/4) T_c)
 *
 *   activation : rows (4 d + p) * 2 + {Re, Im}, 1024 columns (chip 1023 = 0), u8 = q + 128
 *   weights    : W[m][k] = c((m - k) mod 1023), m, k = 0..1023. Tile (I, J) depends only on
 *                D = I - J, so a PRN needs 63 distinct 32 x 32 tiles (63 KB), and output
 *                column block J is one :deep product of the 32 activation tiles with the
 *                contiguous weight tiles 31 - J .. 62 - J
 *   zero point : R = acc - 128 * sum_m W[m][k]  (per column, row 1023 included)
 *
 * Against the sample-rate product this needs 4x fewer MACs. All dwells of a call stay in
 * VTCM, so with GNSS_CHIP_FLAG_REUSE the next call searches other PRNs in the same data
 * without rebuilding or copying it (one PRN per call).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "AEEStdErr.h"
#include "HAP_farf.h"
#include "HAP_perf.h"
#include "hexagon_protos.h"
#include "hexagon_types.h"
#include "hexkl_micro.h"
#include "hvx_hexagon_protos.h"

#include "gnss_hmx.h"
#include "gnss_hmx_types.h"

#define GNSS_CHIP_FLAG_REUSE 256u /* search the dwells kept in VTCM by the previous call */

#ifdef CHIP_N
#define N CHIP_N /* samples per ms (any value, e.g. 8000 at 8 MHz); the RPC ABI keeps GNSS_HMX_N */
#else
#define N GNSS_HMX_N /* samples per ms (4096) */
#endif
#ifndef CHIP_NPT
#define CHIP_NPT 4u
#endif
#define NPT CHIP_NPT          /* sub-chip phases in total (4 or 8) */
#define NPASS (NPT / 4u)      /* passes of 4 phases per call: phases s = NPASS p + o in pass o */
#define BINS GNSS_HMX_BINS
#define NCH 1023u
#define KC 1024u
#define KT 32u  /* activation tiles along the chips */
#define NWT 63u /* distinct weight tiles per PRN */
#define CROWS (8u * BINS)
#define CRB ((CROWS + 63u) / 64u)
#define ACT_TILE 2048u
#define WT_TILE 1024u
#define GPD (CROWS / 4u) /* 4-row groups per dwell; the groups of all dwells are packed into
                            the 64-row blocks without padding (168 rows per dwell at 21 bins) */
#define RB_BYTES (KT * ACT_TILE)
#define MAXG 4096u
#define OUT_OFF 0u
#define OUT2_OFF 8192u
#define WT_OFF 16384u
#define PRN_WT (NWT * WT_TILE)
#define ACC_OFF (WT_OFF + 32u * PRN_WT)
#define ACC_BYTES (BINS * 4u * KC * 4u)
#define WT4_TILE 512u
#define PRN_WT4 (NWT * WT4_TILE)
#define WT4_OFF (ACC_OFF + ACC_BYTES) /* int4 copies of the weight tiles (codes are +-1) */
#if BINS <= 24 && NPT == 4u
#define WT4_BYTES (32u * PRN_WT4)
#else
#define WT4_BYTES 0u /* no room: int8 weights only */
#endif
#define TAB_BYTES (BINS * NPT * KC * 4u) /* cos or sin table */
#if BINS <= 24
#define TAB_IN_VTCM 1 /* both carrier tables in VTCM: 688 KB for 21 bins */
#define TAB_OFF (WT4_OFF + WT4_BYTES)
#define ACT_OFF (TAB_OFF + 2u * TAB_BYTES)
#else
#define TAB_IN_VTCM 0
#define ACT_OFF (WT4_OFF + WT4_BYTES)
#endif
#define CFG_BYTES 16384u
#define EXCL (N / 1023u) /* +-1 chip, in samples */
#define MAXD 64u

static uint8_t *g_vtcm;
static uint32_t g_vtcm_size, g_cfg_off, g_max_dwells;
static int g_ready, g_wt_ready;
static uint8_t *g_wt_ddr; /* flag 0x100000 (R2 test): copy of the code tiles in DDR, streamed into VTCM per PRN and pass */
static void stream_tiles(uint32_t pi)
{
    const HVX_Vector *s = (const HVX_Vector *)(g_wt_ddr + pi * PRN_WT);
    HVX_Vector *d = (HVX_Vector *)(g_vtcm + WT_OFF + pi * PRN_WT);
    for (uint32_t n = 0; n < PRN_WT / 128u; ++n) d[n] = s[n];
}

static uint64_t g_init_us;
static int8_t g_chips[32][NCH];
static int32_t g_corr[32][KC] __attribute__((aligned(128)));
static int32_t g_code_sum[32];
static uint16_t g_b[NCH + 1];
/* exact chip intervals: phase s, chip m covers [a, a') in samples, a = (m + s/4) * 4096/1023; a sample n stands
   for [n, n + 1), so a chip sum is F(a') - F(a) with F(t) = sum_{n < floor t} x[n] + frac(t) x[floor t] */
static uint16_t g_i0[NPT][KC + 1];
static float g_fr[NPT][KC + 1];
static uint16_t g_tau[NPT][NCH]; /* code phase in samples of hypothesis (s, k) */
static float *g_ct, *g_st; /* [BINS][NPT][KC] */
static int32_t g_tab_fmin, g_tab_step;
static int g_tab_ok;
static uint32_t g_act_dwells;
static float g_zr[4][KC] __attribute__((aligned(128)));
static float g_zi[4][KC] __attribute__((aligned(128)));
static int32_t g_pi[N + 16], g_pq[N + 16];
static uint32_t g_dbg; /* 1: no post, 2: no read-out (timing only), 4: read-out selftest */
static uint32_t g_i32; /* flag 0x80000 (timing only): int32 read-out of the library and single-precision power */
/* Read-out of R / 2^SH as int16 with two byte planes of the accumulator (bits SH..SH+7 and
   SH+8..SH+15) instead of the four planes of hexkl_micro_hmx_acc_read_int32(). |acc| <=
   255 * 1024, so acc >> 3 always fits. A bias word L << 10 reads byte 3 of acc << L (hexkl
   reads its four planes with L = 24, 16, 8, 0). */
static uint32_t g_sh = 3u;
static int16_t g_c16[32][32][64] __attribute__((aligned(128))); /* corr >> SH, per column twice */
#define BIAS_OFF (g_cfg_off + 0x3000u)
static uint16_t g_pair[MAXG]; /* packed group -> first accumulator row (pair) */
static int8_t g_rm[32 * 32] __attribute__((aligned(128)));

static uint64_t now_ticks(void) { return HAP_perf_get_qtimer_count(); }
static uint64_t ticks_to_us(uint64_t t) { return HAP_perf_qtimer_count_to_us(t); }

static inline void hmx_clear(void) { asm volatile("mxclracc" ::: "memory"); }

/* :deep:cm product of 32 contiguous activation tiles with 32 contiguous weight tiles
   (encoding 2 of gnss_hmx_dsp.c, validated there by the selftest) */
static inline void hmx_deep32(uint32_t act, uint32_t wt)
{
    asm volatile("{ activation.ub = mxmem(%0,%1):deep:cm\n\t"
                 "  weight.b = mxmem(%2,%3) }\n" ::"r"(act),
                 "r"(32u * ACT_TILE - 1u), "r"(wt), "r"(32u * WT_TILE - 128u)
                 : "memory");
}

static inline void hmx_deep32_i4(uint32_t act, uint32_t wt)
{
    asm volatile("{ activation.ub = mxmem(%0,%1):deep:cm\n\t"
                 "  weight.n = mxmem(%2,%3) }\n" ::"r"(act),
                 "r"(32u * ACT_TILE - 1u), "r"(wt), "r"(32u * WT4_TILE - 128u)
                 : "memory");
}
static uint32_t g_i4; /* request mode GNSS_HMX_MODE_DEEP_I4: int4 weight tiles */
#define HMX_PRODUCT(act, pi, b)                                                                                     \
    do                                                                                                              \
        {                                                                                                           \
            if (g_i4)                                                                                               \
                hmx_deep32_i4((act), (uint32_t)(g_vtcm + WT4_OFF + (pi) * PRN_WT4 + (31u - (b)) * WT4_TILE));      \
            else                                                                                                    \
                hmx_deep32((act), (uint32_t)(g_vtcm + WT_OFF + (pi) * PRN_WT + (31u - (b)) * WT_TILE));            \
        }                                                                                                           \
    while (0)

static inline HVX_Vector splat_f32(float f)
{
    union {
        float f;
        int32_t i;
    } u;
    u.f = f;
    return Q6_V_vsplat_R(u.i);
}

static int hw_setup(void)
{
    if (g_ready) return AEE_SUCCESS;
    const uint64_t t0 = now_ticks();
    int rc = hexkl_micro_hw_init(&g_vtcm, &g_vtcm_size);
    if (rc != AEE_SUCCESS) return rc;
    g_cfg_off = (g_vtcm_size - CFG_BYTES) & ~255u;
    if (g_cfg_off < ACT_OFF + CRB * RB_BYTES) return AEE_ENOMEMORY;
    g_max_dwells = (g_cfg_off - ACT_OFF) / RB_BYTES * 16u / GPD;
    if (g_max_dwells > MAXD) g_max_dwells = MAXD;
    for (uint32_t G = 0; G < MAXG; ++G) g_pair[G] = (uint16_t)(2u * (G % GPD));
    for (uint32_t m = 0; m <= NCH; ++m) g_b[m] = (uint16_t)((m * N + NCH - 1u) / NCH);
    for (uint32_t p = 0; p < NPT; ++p)
        for (uint32_t m = 0; m <= NCH; ++m)
            {
                const double a = ((double)m + (double)p / NPT) * (double)N / (double)NCH;
                g_i0[p][m] = (uint16_t)floor(a);
                g_fr[p][m] = (float)(a - floor(a));
                if (m < NCH) g_tau[p][m] = (uint16_t)((uint32_t)lrint(a - 0.5) % N); /* sample n stands for [n, n + 1) */
            }
    g_init_us = ticks_to_us(now_ticks() - t0);
    g_ready = 1;
    return AEE_SUCCESS;
}

static void gen_chips(uint32_t prn, int8_t *chips)
{
    static const uint8_t taps[32][2] = {
        {2, 6}, {3, 7}, {4, 8}, {5, 9}, {1, 9}, {2, 10}, {1, 8}, {2, 9},
        {3, 10}, {2, 3}, {3, 4}, {5, 6}, {6, 7}, {7, 8}, {8, 9}, {9, 10},
        {1, 4}, {2, 5}, {3, 6}, {4, 7}, {5, 8}, {6, 9}, {1, 3}, {4, 6},
        {5, 7}, {6, 8}, {7, 9}, {8, 10}, {1, 6}, {2, 7}, {3, 8}, {4, 9}};
    uint8_t g1[10], g2[10];
    memset(g1, 1, 10);
    memset(g2, 1, 10);
    for (uint32_t c = 0; c < NCH; ++c)
        {
            const uint8_t ca = g1[9] ^ g2[taps[prn - 1u][0] - 1u] ^ g2[taps[prn - 1u][1] - 1u];
            const uint8_t f1 = g1[2] ^ g1[9];
            const uint8_t f2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9];
            chips[c] = ca ? -1 : 1;
            memmove(&g1[1], &g1[0], 9);
            memmove(&g2[1], &g2[0], 9);
            g1[0] = f1;
            g2[0] = f2;
        }
}

/* the 63 weight tiles and the zero-point correction of all 32 PRNs */
static void build_weights(void)
{
    for (uint32_t p = 0; p < 32u; ++p)
        {
            int8_t *c = g_chips[p];
            gen_chips(p + 1u, c);
            int32_t s = 0;
            for (uint32_t m = 0; m < NCH; ++m) s += c[m];
            g_code_sum[p] = s;
            for (uint32_t t = 0; t < NWT; ++t)
                {
                    const int d = (int)t - 31;
                    for (int r = 0; r < 32; ++r)
                        for (int q = 0; q < 32; ++q)
                            {
                                int u = (32 * d + r - q) % (int)NCH;
                                if (u < 0) u += (int)NCH;
                                g_rm[r * 32 + q] = c[u];
                            }
                    (void)hexkl_micro_hmx_rm_to_wh_i8(g_vtcm, WT_OFF + p * PRN_WT + t * WT_TILE, g_rm, 0, 0, 32);
                    if (WT4_BYTES) (void)hexkl_micro_hmx_rm_to_wh_i4(g_vtcm, WT4_OFF + p * PRN_WT4 + t * WT4_TILE, g_rm, 0, 0, 32);
                }
            for (uint32_t k = 0; k < KC; ++k) g_corr[p][k] = 128 * (s + c[(NCH - k) % NCH]);
        }
    if (g_wt_ddr == NULL) g_wt_ddr = (uint8_t *)memalign(128, 32u * PRN_WT);
    if (g_wt_ddr != NULL) memcpy(g_wt_ddr, g_vtcm + WT_OFF, 32u * PRN_WT);
    g_sh = 0xffu; /* corr16 built at the first setup_readout() */
    g_wt_ready = 1;
}

static void setup_readout(uint32_t variant)
{
    const uint32_t sh = variant == 1u ? 0u : 3u;
    uint32_t *w = (uint32_t *)(g_vtcm + BIAS_OFF);
    memset(w, 0, 2048u);
    for (uint32_t i = 0; i < 64u; ++i)
        {
            w[i] = (24u - sh) << 10;       /* byte 3 of acc << (24 - sh): bits sh..sh+7 */
            w[256u + i] = (16u - sh) << 10; /* bits sh+8..sh+15 */
        }
    if (g_sh != sh)
        for (uint32_t p = 0; p < 32u; ++p)
            for (uint32_t b = 0; b < 32u; ++b)
                for (uint32_t c = 0; c < 32u; ++c)
                    g_c16[p][b][2u * c] = g_c16[p][b][2u * c + 1u] = (int16_t)(g_corr[p][32u * b + c] >> sh);
    g_sh = sh;
}

static inline void read2(uint32_t out)
{
    const uint32_t b0 = (uint32_t)(g_vtcm + BIAS_OFF), b1 = b0 + 1024u;
    asm volatile("bias = mxmem(%0)" ::"r"(b0) : "memory");
    asm volatile("mxmem(%0,%1):after:retain:cm.ub = acc" ::"r"(out), "r"(0) : "memory");
    asm volatile("bias = mxmem(%0)" ::"r"(b1) : "memory");
    asm volatile("mxmem(%0,%1):after:retain:cm.ub = acc" ::"r"(out + 2048u), "r"(0) : "memory");
}

/* carrier e^{-j 2 pi f t} at the centre of every chip group of every phase */
static int build_tables(const gnss_hmx_request *rq)
{
    if (g_tab_ok && g_tab_fmin == rq->doppler_min_hz && g_tab_step == rq->doppler_step_hz) return AEE_SUCCESS;
    if (g_ct == NULL)
        {
#if TAB_IN_VTCM
            g_ct = (float *)(g_vtcm + TAB_OFF);
            g_st = (float *)(g_vtcm + TAB_OFF + TAB_BYTES);
#else
            g_ct = (float *)memalign(128, TAB_BYTES);
            g_st = (float *)memalign(128, TAB_BYTES);
            if (g_ct == NULL || g_st == NULL) return AEE_ENOMEMORY;
#endif
        }
    for (uint32_t d = 0; d < BINS; ++d)
        {
            const double w = -6.28318530717958647692 * ((double)rq->doppler_min_hz + (double)d * rq->doppler_step_hz) / (double)(N * 1000u);
            for (uint32_t p = 0; p < NPT; ++p)
                {
                    float *ct = g_ct + (d * NPT + p) * KC, *st = g_st + (d * NPT + p) * KC;
                    for (uint32_t m = 0; m < NCH; ++m)
                        {
                            /* centre of the chip interval; sample n stands for [n, n + 1) */
                            const double t = 0.5 * ((double)g_i0[p][m] + g_fr[p][m] + g_i0[p][m + 1] + g_fr[p][m + 1]) - 0.5;
                            ct[m] = (float)cos(w * t);
                            st[m] = (float)sin(w * t);
                        }
                    ct[NCH] = 0.0f;
                    st[NCH] = 0.0f;
                }
        }
    g_tab_fmin = rq->doppler_min_hz;
    g_tab_step = rq->doppler_step_hz;
    g_tab_ok = 1;
    g_act_dwells = 0u;
    return AEE_SUCCESS;
}

static inline HVX_Vector quantize_hvx(HVX_Vector x)
{
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector ph = Q6_V_vsplat_R(0x3f000000); /* +0.5f */
    const HVX_Vector nh = Q6_V_vsplat_R(0xbf000000); /* -0.5f */
    x = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(x, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, zero), ph, nh)));
    HVX_Vector q = Q6_Vw_equals_Vsf(x);
    q = Q6_Vw_vmin_VwVw(q, Q6_V_vsplat_R(127));
    q = Q6_Vw_vmax_VwVw(q, Q6_V_vsplat_R(-127));
    return Q6_Vw_vadd_VwVw(q, Q6_V_vsplat_R(128));
}

/* one dwell: RMS gain, chip sums of the 4 phases (exact, integer prefix sums), carrier
   wipe-off per chip group for every bin (HVX, qf32), int8 quantization into VTCM.
   Returns the gain applied to the chip sums. */
static void build_dwell(const int16_t *iq, uint32_t k, float g, uint32_t o)
{
    g_pi[0] = 0;
    g_pq[0] = 0;
    for (uint32_t n = 0; n < N + 12u; ++n)
        {
            const uint32_t j = n < N ? n : n - N;
            g_pi[n + 1u] = g_pi[n] + iq[2u * j];
            g_pq[n + 1u] = g_pq[n] + iq[2u * j + 1u];
        }
    for (uint32_t p = 0; p < 4u; ++p)
        {
            const uint32_t s = NPASS * p + o;
            float fr0 = 0.0f, fi0 = 0.0f;
            for (uint32_t m = 0; m <= NCH; ++m)
                {
                    const uint32_t i = g_i0[s][m], j = i < N ? i : i - N;
                    const float f = g_fr[s][m];
                    const float fr1 = (float)g_pi[i] + f * iq[2u * j], fi1 = (float)g_pq[i] + f * iq[2u * j + 1u];
                    if (m > 0u)
                        {
                            g_zr[p][m - 1u] = (fr1 - fr0) * g;
                            g_zi[p][m - 1u] = (fi1 - fi0) * g;
                        }
                    fr0 = fr1;
                    fi0 = fi1;
                }
            g_zr[p][NCH] = 0.0f;
            g_zi[p][NCH] = 0.0f;
        }
    uint8_t *base = g_vtcm + ACT_OFF;
    for (uint32_t d = 0; d < BINS; ++d)
        for (uint32_t pp = 0; pp < 4u; pp += 2u)
            {
                /* rows (4d + pp) * 2 .. +3 of the dwell (Re, Im of pp, pp + 1) = packed group G */
                const uint32_t G = k * GPD + 2u * d + pp / 2u;
                const HVX_Vector *c0 = (const HVX_Vector *)(g_ct + (d * NPT + NPASS * pp + o) * KC);
                const HVX_Vector *s0 = (const HVX_Vector *)(g_st + (d * NPT + NPASS * pp + o) * KC);
                const HVX_Vector *c1 = c0 + NPASS * KC / 32u, *s1 = s0 + NPASS * KC / 32u;
                const HVX_Vector *r0 = (const HVX_Vector *)g_zr[pp], *i0 = (const HVX_Vector *)g_zi[pp];
                const HVX_Vector *r1 = (const HVX_Vector *)g_zr[pp + 1u], *i1 = (const HVX_Vector *)g_zi[pp + 1u];
                uint8_t *dst = base + (G >> 4) * RB_BYTES + (G & 15u) * 128u;
                for (uint32_t a = 0; a < KT; ++a)
                    {
                        const HVX_Vector re0 = Q6_Vsf_equals_Vqf32(
                            Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0[a], c0[a]), Q6_Vqf32_vmpy_VsfVsf(i0[a], s0[a])));
                        const HVX_Vector im0 = Q6_Vsf_equals_Vqf32(
                            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0[a], s0[a]), Q6_Vqf32_vmpy_VsfVsf(i0[a], c0[a])));
                        const HVX_Vector re1 = Q6_Vsf_equals_Vqf32(
                            Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1[a], c1[a]), Q6_Vqf32_vmpy_VsfVsf(i1[a], s1[a])));
                        const HVX_Vector im1 = Q6_Vsf_equals_Vqf32(
                            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1[a], s1[a]), Q6_Vqf32_vmpy_VsfVsf(i1[a], c1[a])));
                        const HVX_Vector h0 = Q6_Vh_vpacke_VwVw(quantize_hvx(im0), quantize_hvx(re0));
                        const HVX_Vector h1 = Q6_Vh_vpacke_VwVw(quantize_hvx(im1), quantize_hvx(re1));
                        *(HVX_Vector *)(dst + a * ACT_TILE) = Q6_Vb_vpacke_VhVh(h1, h0);
                    }
            }
}

#define ACC ((float *)(g_vtcm + ACC_OFF))

/* |R|^2 / g^2 of one 64 x 32 read-out tile added to the accumulator of rows (4d + p) */
static void post_acc(uint32_t buf_off, uint32_t rb, uint32_t b, uint32_t pairs, const int32_t *corr,
                     HVX_Vector vscale, int first)
{
    const HVX_Vector *t = (const HVX_Vector *)(g_vtcm + buf_off);
    const HVX_Vector vcorr = *(const HVX_Vector *)(corr + b * 32u);
    for (uint32_t j = 0; j < pairs; ++j)
        {
            const HVX_Vector fre = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(t[2u * j], vcorr));
            const HVX_Vector fim = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(t[2u * j + 1u], vcorr));
            const HVX_Vector p = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(fre, fre), Q6_Vqf32_vmpy_VsfVsf(fim, fim)));
            HVX_Vector *acc = (HVX_Vector *)(ACC + (rb * 32u + j) * KC + b * 32u);
            const HVX_Vector ps = Q6_Vqf32_vmpy_VsfVsf(p, vscale);
            *acc = Q6_Vsf_equals_Vqf32(first ? ps : Q6_Vqf32_vadd_Vqf32Vsf(ps, *acc));
        }
}

#define ACCI ((int32_t *)(g_vtcm + ACC_OFF))

/* design step 1 of the kernel (timing only): |R|^2 in single precision from the int32 read-out of the library
   (64 x 32 int32, row-major), rows of the packed groups mapped as in post16 */
static inline void post_i32(uint32_t buf_off, const uint16_t *pair, uint32_t b, uint32_t groups, const int32_t *corr)
{
    const HVX_Vector *t = (const HVX_Vector *)(g_vtcm + buf_off);
    const HVX_Vector vcorr = *(const HVX_Vector *)(corr + b * 32u);
    for (uint32_t g = 0; g < groups; ++g)
        for (uint32_t h = 0; h < 2u; ++h)
            {
                const HVX_Vector fre = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(t[4u * g + 2u * h], vcorr));
                const HVX_Vector fim = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(t[4u * g + 2u * h + 1u], vcorr));
                const HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(fre, fre), Q6_Vqf32_vmpy_VsfVsf(fim, fim));
                HVX_Vector *acc = (HVX_Vector *)(ACC + (pair[g] + h) * KC + b * 32u);
                *acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p, *acc));
            }
}

/* |R/2^SH|^2 of one read-out (two byte planes, 64 rows x 32 columns each) added to the int32
   accumulator: bytes -> int16 (vshuff), Re/Im of a column side by side (vshuffh), minus the
   zero point, Re^2 + Im^2 with one vdmpy per 32 columns */
static inline void post16(uint32_t buf_off, const uint16_t *pair, uint32_t b, uint32_t groups, const int16_t *c16)
{
    const HVX_Vector *p0 = (const HVX_Vector *)(g_vtcm + buf_off), *p1 = p0 + 16;
    const HVX_Vector vc = *(const HVX_Vector *)c16;
    for (uint32_t g = 0; g < groups; ++g)
        {
            const HVX_VectorPair w = Q6_W_vshuff_VVR(p1[g], p0[g], -1);
            const HVX_Vector x0 = Q6_Vh_vsub_VhVh(Q6_Vh_vshuff_Vh(Q6_V_lo_W(w)), vc);
            const HVX_Vector x1 = Q6_Vh_vsub_VhVh(Q6_Vh_vshuff_Vh(Q6_V_hi_W(w)), vc);
            const HVX_Vector q0 = Q6_Vw_vdmpy_VhVh_sat(x0, x0), q1 = Q6_Vw_vdmpy_VhVh_sat(x1, x1);
            HVX_Vector *a0 = (HVX_Vector *)(ACCI + pair[g] * KC + b * 32u), *a1 = a0 + KC / 32u;
            *a0 = Q6_Vw_vadd_VwVw_sat(*a0, q0);
            *a1 = Q6_Vw_vadd_VwVw_sat(*a1, q1);
        }
}

/* PRN 1, dwell 0, row block 0: int32 read-out of hexkl against the two-plane read-out,
   scalar decode and the HVX decode of post16 */
static void selftest_readout(int32_t *st)
{
    uint32_t bad_s = 0u, bad_v = 0u;
    for (uint32_t b = 0; b < KT; ++b)
        {
            hmx_clear();
            HMX_PRODUCT((uint32_t)(g_vtcm + ACT_OFF), 0u, b);
            (void)hexkl_micro_hmx_acc_read_int32(g_vtcm, g_cfg_off, OUT_OFF);
            read2((uint32_t)(g_vtcm + OUT2_OFF));
            const int32_t *ref = (const int32_t *)(g_vtcm + OUT_OFF);
            const uint8_t *pl = g_vtcm + OUT2_OFF;
            for (uint32_t i = 0; i < 64u * 32u; ++i)
                {
                    const int16_t got = (int16_t)(pl[i] | (pl[2048u + i] << 8));
                    if (got != (int16_t)(ref[i] >> g_sh))
                        {
                            if (bad_s == 0u)
                                {
                                    st[3] = (int32_t)i;
                                    st[4] = ref[i];
                                    st[5] = got;
                                }
                            ++bad_s;
                        }
                }
            if (b == 0u) st[6] = ref[0];
            const HVX_Vector *p0 = (const HVX_Vector *)pl, *p1 = p0 + 16;
            for (uint32_t g = 0; g < 16u; ++g)
                {
                    const HVX_VectorPair w = Q6_W_vshuff_VVR(p1[g], p0[g], -1);
                    const HVX_Vector x[2] = {Q6_Vh_vshuff_Vh(Q6_V_lo_W(w)), Q6_Vh_vshuff_Vh(Q6_V_hi_W(w))};
                    for (uint32_t h = 0; h < 2u; ++h)
                        {
                            const int16_t *xl = (const int16_t *)&x[h];
                            for (uint32_t c = 0; c < 32u; ++c)
                                {
                                    const uint32_t r = 4u * g + 2u * h;
                                    if (xl[2u * c] != (int16_t)(ref[r * 32u + c] >> g_sh) ||
                                        xl[2u * c + 1u] != (int16_t)(ref[(r + 1u) * 32u + c] >> g_sh))
                                        ++bad_v;
                                }
                        }
                }
        }
    st[0] = (int32_t)bad_s;
    st[1] = (int32_t)bad_v;
    st[2] = (int32_t)g_sh;
}

static void search_prn(const gnss_hmx_request *rq, uint32_t prn, uint32_t dwells, gnss_hmx_prn_result *out, uint32_t o)
{
    const uint32_t pi = prn - 1u;
    const int32_t *corr = g_corr[pi];
    const int16_t(*c16)[64] = g_c16[pi];
    {
        HVX_Vector *a = (HVX_Vector *)ACCI;
        for (uint32_t v = 0; v < ACC_BYTES / 128u; ++v) a[v] = Q6_V_vzero();
    }
    const uint32_t total = dwells * GPD, nrb = (total + 15u) / 16u;
    for (uint32_t rb = 0; rb < nrb; ++rb)
        {
            const uint32_t groups = total - rb * 16u > 16u ? 16u : total - rb * 16u;
            const uint16_t *pair = g_pair + rb * 16u;
            const uint32_t act = (uint32_t)(g_vtcm + ACT_OFF + rb * RB_BYTES);
            for (uint32_t b = 0; b < KT; ++b)
                {
                    const uint32_t cur = (b & 1u) ? OUT2_OFF : OUT_OFF;
                    const uint32_t prev = (b & 1u) ? OUT_OFF : OUT2_OFF;
                    hmx_clear();
                    HMX_PRODUCT(act, pi, b);
                    if (g_i32)
                        {
                            if (b > 0u) post_i32(prev, pair, b - 1u, groups, corr);
                            (void)hexkl_micro_hmx_acc_read_int32(g_vtcm, g_cfg_off, cur);
                            continue;
                        }
                    if (b > 0u && !(g_dbg & 1u)) post16(prev, pair, b - 1u, groups, c16[b - 1u]);
                    if (!(g_dbg & 2u)) read2((uint32_t)(g_vtcm + cur));
                }
            if (g_i32)
                post_i32(((KT - 1u) & 1u) ? OUT2_OFF : OUT_OFF, pair, KT - 1u, groups, corr);
            else if (!(g_dbg & 1u))
                post16(((KT - 1u) & 1u) ? OUT2_OFF : OUT_OFF, pair, KT - 1u, groups, c16[KT - 1u]);
        }
    /* column 1023 repeats column 0 */
    for (uint32_t r = 0; r < 4u * BINS; ++r) ACCI[r * KC + NCH] = 0;
    memset(out, 0, sizeof(*out));
    out->prn = prn;
    uint32_t best = 0u;
    for (uint32_t d = 0; d < BINS; ++d)
        {
            const HVX_Vector *a = (const HVX_Vector *)(ACCI + d * 4u * KC);
            HVX_Vector m = Q6_Vsf_equals_Vw(a[0]);
            HVX_Vector sum = Q6_Vqf32_vadd_VsfVsf(m, Q6_V_vzero());
            for (uint32_t v = 1u; v < 4u * KC / 32u; ++v)
                {
                    const HVX_Vector f = Q6_Vsf_equals_Vw(a[v]);
                    sum = Q6_Vqf32_vadd_Vqf32Vsf(sum, f);
                    m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(f, m), f, m);
                }
            const HVX_Vector sums = Q6_Vsf_equals_Vqf32(sum);
            const float *sl = (const float *)&sums, *ml = (const float *)&m;
            float s = 0.0f, pk = ml[0];
            for (uint32_t l = 0; l < 32u; ++l)
                {
                    s += sl[l];
                    if (ml[l] > pk) pk = ml[l];
                }
            out->bin_sum[d] = s;
            out->bin_peak[d] = pk;
            if (pk > out->bin_peak[best]) best = d;
        }
    /* best bin on the sample grid tau = b_k + p (cached memory, scalar) */
    static float cell[4u * KC] __attribute__((aligned(128)));
    static float row[N] __attribute__((aligned(128)));
    {
        const HVX_Vector *src = (const HVX_Vector *)(ACCI + best * 4u * KC);
        HVX_Vector *dst = (HVX_Vector *)cell;
        for (uint32_t v = 0; v < 4u * KC / 32u; ++v) dst[v] = Q6_Vsf_equals_Vw(src[v]);
    }
    memset(row, 0, sizeof(row));
    for (uint32_t p = 0; p < 4u; ++p)
        for (uint32_t k = 0; k < NCH; ++k)
            {
                const uint32_t t = g_tau[NPASS * p + o][k];
                if (cell[p * KC + k] > row[t]) row[t] = cell[p * KC + k];
            }
    uint32_t tau = 0u;
    for (uint32_t n = 1u; n < N; ++n)
        if (row[n] > row[tau]) tau = n;
    float second = 0.0f;
    for (uint32_t n = 0u; n < N; ++n)
        {
            const uint32_t dist = n > tau ? n - tau : tau - n;
            if ((dist < N - dist ? dist : N - dist) > EXCL && row[n] > second) second = row[n];
        }
    out->best_bin = best;
    out->doppler_hz = rq->doppler_min_hz + (int32_t)best * rq->doppler_step_hz;
    out->code_phase = tau;
    out->peak = row[tau];
    out->input_power = second;
    out->statistic = second > 0.0f ? row[tau] / second : 0.0f;
}

int gnss_hmx_open(const char *uri, remote_handle64 *handle)
{
    (void)uri;
    *handle = (remote_handle64)0x43484950u;
    return AEE_SUCCESS;
}

int gnss_hmx_close(remote_handle64 handle)
{
    (void)handle;
    return AEE_SUCCESS;
}

int gnss_hmx_run(remote_handle64 handle, const unsigned char *request, int requestLen, const unsigned char *samples,
                 int samplesLen, unsigned char *response, int responseLen)
{
    (void)handle;
    gnss_hmx_request rq;
    if (request == NULL || requestLen < (int)sizeof(rq) || samples == NULL || response == NULL ||
        responseLen < (int)sizeof(gnss_hmx_summary))
        return AEE_EBADPARM;
    memcpy(&rq, request, sizeof(rq));
    if (rq.magic != GNSS_HMX_MAGIC || rq.prn_count == 0u || rq.prn_count > 32u || (rq.flags & GNSS_HMX_FLAG_NONCOH) == 0u ||
        (size_t)responseLen < sizeof(gnss_hmx_summary) + rq.prn_count * sizeof(gnss_hmx_prn_result))
        return AEE_EBADPARM;
    for (uint32_t i = 0; i < rq.prn_count; ++i)
        if (rq.prns[i] == 0u || rq.prns[i] > 32u) return AEE_EBADPARM;
    gnss_hmx_summary *sum = (gnss_hmx_summary *)response;
    memset(sum, 0, sizeof(*sum));
    sum->magic = GNSS_HMX_MAGIC;
    sum->flags = rq.flags;
    if (rq.flags & 0x40000u) /* empty call: FastRPC cost only (timing) */
        {
            sum->status = AEE_SUCCESS;
            return AEE_SUCCESS;
        }
    g_dbg = (rq.flags >> 12) & 7u;
    g_i32 = (rq.flags & 0x80000u) != 0u;
    g_i4 = rq.mode == GNSS_HMX_MODE_DEEP_I4 && WT4_BYTES != 0u;
    sum->prn_count = rq.prn_count;
    int rc = hw_setup();
    if (rc != AEE_SUCCESS)
        {
            sum->status = rc;
            return AEE_SUCCESS;
        }
    sum->vtcm_bytes = g_vtcm_size;
    sum->prn_capacity = g_max_dwells; /* chip version: dwells that fit in VTCM */
    sum->init_us = g_init_us;
    const uint32_t dwells = rq.dwells;
    if (dwells == 0u || dwells > g_max_dwells)
        {
            sum->status = AEE_EBADPARM;
            return AEE_SUCCESS;
        }
    rc = hexkl_micro_hmx_lock();
    if (rc != AEE_SUCCESS)
        {
            sum->status = rc;
            return AEE_SUCCESS;
        }
    (void)hexkl_micro_hmx_setup_acc_read_int32(g_vtcm, g_cfg_off);
    uint64_t t0 = now_ticks();
    sum->weights_cached = g_wt_ready && !(rq.flags & GNSS_HMX_FLAG_RELOAD);
    if (!sum->weights_cached) build_weights();
    rc = build_tables(&rq);
    sum->weights_us = ticks_to_us(now_ticks() - t0);
    if (rc != AEE_SUCCESS)
        {
            (void)hexkl_micro_hmx_unlock();
            sum->status = rc;
            return AEE_SUCCESS;
        }
    if (NPASS > 1u && (rq.flags & GNSS_CHIP_FLAG_REUSE))
        {
            (void)hexkl_micro_hmx_unlock();
            sum->status = AEE_EBADPARM; /* two passes rebuild the dwells, nothing to reuse */
            return AEE_SUCCESS;
        }
    gnss_hmx_prn_result *res = (gnss_hmx_prn_result *)(response + sizeof(gnss_hmx_summary));
    static gnss_hmx_prn_result tmp[32];
    float g = 1.0f;
    uint64_t act_us = 0u, scan_us = 0u, pcyc = 0u;
    for (uint32_t o = 0; o < NPASS; ++o)
        {
            t0 = now_ticks();
            if (!((rq.flags & GNSS_CHIP_FLAG_REUSE) && g_act_dwells == dwells))
                {
                    if ((size_t)samplesLen < (size_t)dwells * 2u * N * sizeof(int16_t))
                        {
                            (void)hexkl_micro_hmx_unlock();
                            sum->status = AEE_EBADPARM;
                            return AEE_SUCCESS;
                        }
                    const int16_t *iq = (const int16_t *)samples;
                    if (o == 0u)
                        {
                            /* one gain for all dwells of the call, so that the int32 power sums need no scaling */
                            double e = 0.0;
                            for (uint32_t k = 0; k < dwells; ++k)
                                {
                                    /* I^2 + Q^2 of 32 samples per vdmpy (int32), summed in qf32 */
                                    const HVX_Vector *v = (const HVX_Vector *)(iq + (size_t)k * 2u * N);
                                    HVX_Vector acc = Q6_V_vzero();
                                    for (uint32_t i = 0; i < 2u * N * 2u / 128u; ++i)
                                        {
                                            HVX_Vector x;
                                            memcpy(&x, &v[i], sizeof(x)); /* the RPC buffer may be unaligned */
                                            acc = Q6_Vqf32_vadd_Vqf32Vsf(acc, Q6_Vsf_equals_Vw(Q6_Vw_vdmpy_VhVh_sat(x, x)));
                                        }
                                    const HVX_Vector a = Q6_Vsf_equals_Vqf32(acc);
                                    const float *al = (const float *)&a;
                                    for (uint32_t l = 0; l < 32u; ++l) e += al[l];
                                }
                            const float rms = (float)sqrt(e / (2.0 * N * dwells));
                            /* a chip sum of N/1023 samples keeps the RMS target_rms (/2 at 4.096 MHz) */
                            g = (rms > 0.0f ? rq.target_rms / rms : 1.0f) * (float)sqrt((double)NCH / N);
                            sum->input_rms = rms;
                            sum->quant_scale = g;
                        }
                    for (uint32_t k = 0; k < dwells; ++k) build_dwell(iq + (size_t)k * 2u * N, k, g, o);
                    const uint32_t total = dwells * GPD;
                    if (total & 15u)
                        for (uint32_t a = 0; a < KT; ++a)
                            memset(g_vtcm + ACT_OFF + (total >> 4) * RB_BYTES + a * ACT_TILE + (total & 15u) * 128u, 128,
                                   (16u - (total & 15u)) * 128u);
                    g_act_dwells = NPASS > 1u ? 0u : dwells;
                }
            act_us += ticks_to_us(now_ticks() - t0);
            setup_readout(rq.grid_prn_index);
            if (g_dbg & 4u)
                {
                    selftest_readout(sum->selftest);
                    (void)hexkl_micro_hmx_unlock();
                    return AEE_SUCCESS;
                }
            t0 = now_ticks();
            const uint64_t p0 = HAP_perf_get_pcycles();
            gnss_hmx_prn_result *dst = o == 0u ? res : tmp;
            for (uint32_t i = 0; i < rq.prn_count; ++i)
                {
                    if ((rq.flags & 0x100000u) && g_wt_ddr != NULL) stream_tiles(rq.prns[i] - 1u);
                    search_prn(&rq, rq.prns[i], dwells, &dst[i], o);
                }
            if (o > 0u) /* merge: power sums add up, the higher peak gives bin and code phase */
                for (uint32_t i = 0; i < rq.prn_count; ++i)
                    {
                        gnss_hmx_prn_result *r = &res[i];
                        const gnss_hmx_prn_result *t = &tmp[i];
                        for (uint32_t d = 0; d < BINS; ++d)
                            {
                                r->bin_sum[d] += t->bin_sum[d];
                                if (t->bin_peak[d] > r->bin_peak[d]) r->bin_peak[d] = t->bin_peak[d];
                            }
                        if (t->peak > r->peak)
                            {
                                r->best_bin = t->best_bin;
                                r->doppler_hz = t->doppler_hz;
                                r->code_phase = t->code_phase;
                                r->peak = t->peak;
                                r->input_power = t->input_power > r->input_power ? t->input_power : r->input_power;
                                r->statistic = r->input_power > 0.0f ? r->peak / r->input_power : 0.0f;
                            }
                    }
            scan_us += ticks_to_us(now_ticks() - t0);
            pcyc += HAP_perf_get_pcycles() - p0;
        }
    sum->act_us = act_us;
    sum->scan_us_min = sum->scan_us_median = sum->scan_us_max = scan_us;
    sum->scan_pcycles_min = pcyc;
    sum->repeats_done = dwells;
    sum->hmx_macs_per_scan = (uint64_t)NPASS * ((dwells * GPD + 15u) / 16u) * rq.prn_count * KT * KT * 64u * 32u * 32u;
    (void)hexkl_micro_hmx_unlock();
    sum->status = AEE_SUCCESS;
    return AEE_SUCCESS;
}
