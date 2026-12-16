/* Shared host/cDSP ABI for the HMX GEMM-PCPS benchmark.
 *
 * Search space (same as the HVX PCPS in ../dsp/gnss_acq_dsp.c):
 *   N = 4096 samples (1 ms at 4.096 Msps), 80 Doppler bins of 250 Hz from
 *   -10 kHz, all 4096 code phases, up to 32 PRNs.
 *
 * Formulation: R_d(tau) = sum_n x_d(n) c((n - tau) mod N), i.e. the Doppler-
 * wiped dwell X (rows = Re/Im of each bin) times the circulant code matrix
 * C[n][tau]. Samples are int8 (stored as u8 = q + 128), codes are +/-1 int8,
 * the HMX accumulates in int32, so every correlation value is exact. The
 * circulant has only 128 distinct 32x32 tiles per PRN (tile (a,b) depends on
 * (a - b) mod 128), so all 32 PRNs fit in VTCM as 4 MB of weight tiles.
 */
#ifndef GNSS_HMX_TYPES_H
#define GNSS_HMX_TYPES_H

#include <stdint.h>

#define GNSS_HMX_MAGIC 0x584d4847u /* "GHMX" */
#define GNSS_HMX_VERSION 1u

#ifndef GNSS_HMX_N
#define GNSS_HMX_N 4096u
#endif
#ifndef GNSS_HMX_BINS
#define GNSS_HMX_BINS 80u
#endif
#define GNSS_HMX_VALID_ROWS (2u * GNSS_HMX_BINS) /* Re/Im per bin */
#define GNSS_HMX_ROW_BLOCKS ((GNSS_HMX_VALID_ROWS + 63u) / 64u)
#define GNSS_HMX_ROWS (64u * GNSS_HMX_ROW_BLOCKS)
#define GNSS_HMX_KTILES (GNSS_HMX_N / 32u)
#define GNSS_HMX_CTILES (GNSS_HMX_N / 32u)
#define GNSS_HMX_MAX_PRN (GNSS_HMX_N == 4096u ? 32u : 16u)
#define GNSS_HMX_DEEP_ENCODINGS 8u

enum {
    GNSS_HMX_MODE_MICRO = 0,  /* hexkl_micro_hmx_mm_u8i8 per tile pair */
    GNSS_HMX_MODE_INLINE = 1, /* same instruction, inlined asm */
    GNSS_HMX_MODE_DEEP = 2,   /* :deep instruction, up to 32 tile pairs */
    GNSS_HMX_MODE_DEEP_I4 = 3 /* :deep, int4 weights (codes are +/-1) */
};

enum {
    GNSS_HMX_FLAG_DUMP_ACT = 1u,  /* return the u8 activation matrix */
    GNSS_HMX_FLAG_DUMP_GRID = 2u, /* return all R values of one PRN */
    GNSS_HMX_FLAG_NO_POST = 4u,   /* skip HVX post-processing (HMX only) */
    GNSS_HMX_FLAG_SELFTEST = 8u,  /* only test deep_encoding vs micro */
    GNSS_HMX_FLAG_PIPELINE = 16u, /* overlap HVX post of tile b-1 with HMX */
    GNSS_HMX_FLAG_ACT_CHECK = 32u, /* compare HVX activation builds to scalar */
    GNSS_HMX_FLAG_RELOAD = 64u,    /* rebuild code tiles even if cached */
    GNSS_HMX_FLAG_NONCOH = 128u    /* receiver acquisition: samples hold `dwells`
                                      consecutive 1-ms dwells; |R|^2 is summed over
                                      them (normalized by each dwell's quantization
                                      gain) for every bin and code phase, and each
                                      PRN result holds the peak, its bin and code
                                      phase, and statistic = peak / second peak of
                                      the same bin outside +-4 samples */
};

enum {
    GNSS_HMX_ACT_SCALAR = 0, /* scalar C wipe-off + lrintf */
    GNSS_HMX_ACT_HVX = 1,    /* HVX qf32 wipe-off, direct sf->w conversion */
    GNSS_HMX_ACT_HVX_RND = 2 /* HVX, +/-0.5 before the sf->w conversion */
};

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t prn_count;
    uint32_t prns[GNSS_HMX_MAX_PRN];
    int32_t doppler_min_hz;
    int32_t doppler_step_hz;
    uint32_t sample_rate_hz;
    uint32_t repeats;
    uint32_t mode;
    uint32_t flags;
    uint32_t grid_prn_index;
    uint32_t deep_encoding;
    float target_rms;
    uint32_t act_variant;
    uint32_t dwells; /* GNSS_HMX_FLAG_NONCOH: number of 1-ms dwells (1..32) */
} gnss_hmx_request;

typedef struct {
    uint32_t prn;
    uint32_t best_bin;
    int32_t doppler_hz;
    uint32_t code_phase;
    float peak;
    float input_power;
    float statistic;
    int32_t peak_re;
    int32_t peak_im;
    uint32_t checksum_re; /* sum of all valid Re values, mod 2^32 */
    uint32_t checksum_im;
    uint32_t reserved;
    float bin_peak[GNSS_HMX_BINS];
    float bin_sum[GNSS_HMX_BINS];
    uint16_t bin_argmax[GNSS_HMX_BINS];
} gnss_hmx_prn_result;

typedef struct {
    uint32_t magic;
    int32_t status;
    uint32_t vtcm_bytes;
    uint32_t prn_capacity;
    uint32_t prn_count;
    uint32_t repeats_done;
    uint64_t hmx_macs_per_scan;
    uint64_t init_us;
    uint64_t weights_us;
    uint64_t act_us;
    uint64_t scan_us_min;
    uint64_t scan_us_median;
    uint64_t scan_us_max;
    uint64_t scan_pcycles_min;
    int32_t selftest[GNSS_HMX_DEEP_ENCODINGS];
    float input_rms;
    float quant_scale;
    uint32_t mode;
    uint32_t flags;
    uint32_t act_variant;
    uint32_t act_mismatch[2]; /* bytes differing from scalar, HVX / HVX_RND */
    int32_t act_maxdiff[2];
    uint32_t weights_cached; /* 1: code tiles reused from a previous call */
} gnss_hmx_summary;

/* response = summary
 *          + prn_count x gnss_hmx_prn_result
 *          + [ROWS x N u8 activation, row-major]            if DUMP_ACT
 *          + [VALID_ROWS x N int32 correlation of one PRN]  if DUMP_GRID */

/* ------------------------------------------------------------------------
 * Tracking correlator bank (same run() call, request magic "GHTK").
 *
 * One code period of a tracked channel (4096 samples from the epoch start),
 * wiped with the channel's carrier and quantized to int8, times the PRN's
 * resident circulant code tiles gives the correlation at the 64 integer delays
 * -32..31 (HMX column blocks 127 and 0). E/P/L are linear interpolations of
 * this grid at the tracker's fractional delays. Items are independent channel-
 * epochs (open-loop replay of recorded tracking states).
 */
#define GNSS_HMX_TRACK_MAGIC 0x4b544847u /* "GHTK" */
#define GNSS_HMX_TRACK_LAGS 64u          /* delays -32..31 */

enum {
    GNSS_HMX_TRACK_FLAG_SCALAR_ACT = 1u, /* scalar activation builder (reference) */
    GNSS_HMX_TRACK_FLAG_NO_HMX = 2u,     /* activation only, for timing */
    GNSS_HMX_TRACK_FLAG_ONE_BLOCK = 4u   /* column block 0 only (lags 0..31): the host
                                            starts the code period 16 samples early so
                                            that E/P/L fall at lags 13..19 */
};

typedef struct {
    uint32_t iq_offset; /* complex sample index of the epoch start in samples */
    uint32_t slot;      /* code slot = PRN - 1 (all 32 PRNs resident) */
    float gain;         /* q = round(gain * wiped sample), clipped to +/-127 */
    float d_prompt;     /* prompt delay in samples (-1 < d <= 0 when locked) */
    float d_offset;     /* early/late offset in samples: E = d+o, L = d-o */
    float reserved;
    double phase0;      /* carrier phase at the epoch start (rad) */
    double phase_step;  /* carrier phase per sample (rad) */
} gnss_hmx_track_item;

typedef struct {
    uint32_t magic;
    uint32_t count;      /* items following this header */
    uint32_t flags;
    uint32_t dump_count; /* first items whose lag grid and activation are returned */
    uint32_t deep_encoding;
    uint32_t sample_rate_hz;
    uint32_t reserved[2];
} gnss_hmx_track_request;

typedef struct {
    uint32_t magic;
    int32_t status;
    uint32_t count;
    uint32_t weights_cached;
    uint64_t act_pcycles;  /* sums over all items */
    uint64_t hmx_pcycles;  /* products + accumulator read-out */
    uint64_t post_pcycles; /* zero point, scaling, interpolation */
    uint64_t total_us;
} gnss_hmx_track_summary;

/* track response = summary
 *                + count x 6 float (E_I, E_Q, P_I, P_Q, L_I, L_Q)
 *                + dump_count x 64 lags x {re, im} int32
 *                + dump_count x 2 x N u8 (activation rows Re, Im) */

#endif
