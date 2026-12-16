#ifndef GNSS_HVX_TYPES_H
#define GNSS_HVX_TYPES_H

#include <stdint.h>

#define GNSS_HVX_ABI_VERSION 8u
#define GNSS_HVX_SOURCE_SAMPLES 5000u
#define GNSS_HVX_FFT_SIZE 4096u
#define GNSS_HVX_MAX_BATCH_PRNS 128u
#define GNSS_HVX_SOURCE_RATE_5MHZ 5000000u
#define GNSS_HVX_SOURCE_RATE_4096KHZ 4096000u
#define GNSS_HVX_MAX_DOPPLER_BINS 80u
#define GNSS_HVX_RESAMPLER_PHASES 512u
#define GNSS_HVX_RESAMPLER_TAPS 16u

enum gnss_hvx_status
{
    GNSS_HVX_OK = 0,
    GNSS_HVX_BAD_ARGUMENT = -1,
    GNSS_HVX_UNSUPPORTED = -2,
    GNSS_HVX_CODE_NOT_SET = -3,
    GNSS_HVX_FFT_FAILED = -4,
    GNSS_HVX_INTERNAL_ERROR = -5
};

typedef struct
{
    float real;
    float imag;
} gnss_hvx_complex32;

typedef struct
{
    uint32_t abi_version;
    uint32_t source_samples;
    uint32_t fft_size;
    uint32_t doppler_bins;
    int32_t doppler_min_hz;
    int32_t doppler_step_hz;
    uint32_t source_sample_rate_hz;
    uint32_t fft_sample_rate_hz;
    uint32_t dsp_worker_count;
} gnss_hvx_request;

typedef struct
{
    uint32_t abi_version;
    int32_t status;
    uint32_t best_doppler_bin;
    int32_t doppler_hz;
    uint32_t code_phase_fft_samples;
    uint32_t code_phase_source_samples;
    float peak_magnitude;
    float input_power;
    float test_statistic;
    uint32_t forward_fft_calls;
    uint32_t inverse_fft_calls;
    uint32_t worker_count;
    uint32_t dwell_cache_hit;
    uint32_t vtcm_enabled;
    uint32_t vtcm_bytes;
    uint64_t resample_cycles;
    uint64_t forward_cycles;
    uint64_t spectrum_multiply_cycles;
    uint64_t inverse_fft_cycles;
    uint64_t magnitude_reduce_cycles;
    uint64_t ifft_reduce_cycles;
    uint64_t dsp_cycles;
    /* Sub-bin Doppler estimate (Hz) from 3-point parabolic interpolation of
       the Doppler magnitude peak. doppler_hz stays the coarse bin value for
       CPU/DSP cross-validation; this field refines the tracking seed. */
    float doppler_refined_hz;
} gnss_hvx_result;

typedef struct
{
    uint32_t abi_version;
    int32_t status;
    uint32_t prn_count;
    uint32_t worker_count;
    uint32_t vtcm_enabled;
    uint32_t vtcm_bytes;
    uint32_t rpc_calls;
    uint32_t reserved;
    uint64_t batch_cycles;
    uint64_t request_bytes;
    uint64_t response_bytes;
} gnss_hvx_batch_summary;

#endif
