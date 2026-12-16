#ifndef GNSS_PCPS_COMMON_H
#define GNSS_PCPS_COMMON_H

#include "gnss_hvx_types.h"

#include <stddef.h>
#include <stdint.h>

typedef int (*gnss_hvx_fft_fn)(const gnss_hvx_complex32 *input,
                               uint32_t count,
                               gnss_hvx_complex32 *output,
                               void *context);

typedef struct
{
    gnss_hvx_fft_fn forward;
    gnss_hvx_fft_fn inverse;
    void *context;
} gnss_hvx_fft_ops;

int gnss_hvx_validate_request(const gnss_hvx_request *request);

int gnss_hvx_generate_ca_code(uint32_t prn,
                              uint32_t sample_rate_hz,
                              gnss_hvx_complex32 *output,
                              uint32_t output_count);

int gnss_hvx_resample_5000_to_4096(const gnss_hvx_complex32 *input,
                                   gnss_hvx_complex32 *output);

int gnss_hvx_prepare_fft_samples(const gnss_hvx_request *request,
                                 const gnss_hvx_complex32 *input,
                                 gnss_hvx_complex32 *output);

void gnss_hvx_conjugate(const gnss_hvx_complex32 *input,
                        gnss_hvx_complex32 *output,
                        uint32_t count);

int gnss_hvx_pcps_run(const gnss_hvx_request *request,
                      const gnss_hvx_complex32 *source,
                      const gnss_hvx_complex32 *conjugated_code_spectrum,
                      const gnss_hvx_fft_ops *fft,
                      gnss_hvx_complex32 *resampled,
                      gnss_hvx_complex32 *work_time,
                      gnss_hvx_complex32 *work_spectrum,
                      gnss_hvx_complex32 *work_product,
                      gnss_hvx_complex32 *correlation,
                      gnss_hvx_result *result);

#endif
