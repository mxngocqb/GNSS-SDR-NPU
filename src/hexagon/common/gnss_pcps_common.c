#include "gnss_pcps_common.h"

#include <math.h>
#include <string.h>

#define GNSS_PI 3.14159265358979323846f
#define GPS_CA_CHIP_RATE 1023000u
#define GPS_CA_CHIPS 1023u

static float resampler_weights[GNSS_HVX_RESAMPLER_PHASES][GNSS_HVX_RESAMPLER_TAPS];
static int resampler_ready;

static uint32_t wrap_index(int64_t index, uint32_t count)
{
    int64_t wrapped = index % (int64_t)count;
    if (wrapped < 0)
        {
            wrapped += count;
        }
    return (uint32_t)wrapped;
}

static void initialize_resampler(void)
{
    const int half = (int)GNSS_HVX_RESAMPLER_TAPS / 2;

    if (resampler_ready)
        {
            return;
        }

    for (uint32_t phase = 0; phase < GNSS_HVX_RESAMPLER_PHASES; ++phase)
        {
            const float fraction = (float)phase / (float)GNSS_HVX_RESAMPLER_PHASES;
            float sum = 0.0f;

            for (uint32_t tap = 0; tap < GNSS_HVX_RESAMPLER_TAPS; ++tap)
                {
                    const int offset = (int)tap - half + 1;
                    const float x = fraction - (float)offset;
                    const float window = 0.5f -
                                         0.5f * cosf(2.0f * GNSS_PI *
                                                     ((float)tap + 0.5f) /
                                                     (float)GNSS_HVX_RESAMPLER_TAPS);
                    const float low_pass = 0.8192f;
                    const float value = low_pass *
                                        (fabsf(low_pass * x) < 1.0e-7f
                                             ? 1.0f
                                             : sinf(GNSS_PI * low_pass * x) /
                                                   (GNSS_PI * low_pass * x)) *
                                        window;
                    resampler_weights[phase][tap] = value;
                    sum += value;
                }

            if (fabsf(sum) > 1.0e-12f)
                {
                    for (uint32_t tap = 0; tap < GNSS_HVX_RESAMPLER_TAPS; ++tap)
                        {
                            resampler_weights[phase][tap] /= sum;
                        }
                }
        }

    resampler_ready = 1;
}

int gnss_hvx_validate_request(const gnss_hvx_request *request)
{
    if (request == NULL)
        {
            return GNSS_HVX_BAD_ARGUMENT;
        }
    if (request->abi_version != GNSS_HVX_ABI_VERSION ||
        request->fft_size != GNSS_HVX_FFT_SIZE ||
        request->fft_sample_rate_hz != GNSS_HVX_SOURCE_RATE_4096KHZ)
        {
            return GNSS_HVX_UNSUPPORTED;
        }
    if (!((request->source_sample_rate_hz == GNSS_HVX_SOURCE_RATE_5MHZ &&
           request->source_samples == GNSS_HVX_SOURCE_SAMPLES) ||
          (request->source_sample_rate_hz == GNSS_HVX_SOURCE_RATE_4096KHZ &&
           request->source_samples == GNSS_HVX_FFT_SIZE)))
        {
            return GNSS_HVX_UNSUPPORTED;
        }
    if (request->dsp_worker_count == 0u ||
        request->dsp_worker_count > 4u)
        {
            return GNSS_HVX_BAD_ARGUMENT;
        }
    if (request->doppler_bins == 0u ||
        request->doppler_bins > GNSS_HVX_MAX_DOPPLER_BINS ||
        request->doppler_step_hz <= 0)
        {
            return GNSS_HVX_BAD_ARGUMENT;
        }
    return GNSS_HVX_OK;
}

int gnss_hvx_generate_ca_code(uint32_t prn,
                              uint32_t sample_rate_hz,
                              gnss_hvx_complex32 *output,
                              uint32_t output_count)
{
    static const uint8_t tap_pairs[32][2] = {
        {2, 6}, {3, 7}, {4, 8}, {5, 9}, {1, 9}, {2, 10}, {1, 8}, {2, 9},
        {3, 10}, {2, 3}, {3, 4}, {5, 6}, {6, 7}, {7, 8}, {8, 9}, {9, 10},
        {1, 4}, {2, 5}, {3, 6}, {4, 7}, {5, 8}, {6, 9}, {1, 3}, {4, 6},
        {5, 7}, {6, 8}, {7, 9}, {8, 10}, {1, 6}, {2, 7}, {3, 8}, {4, 9}};
    uint8_t g1[10];
    uint8_t g2[10];
    float chips[GPS_CA_CHIPS];

    if (output == NULL || output_count == 0u || sample_rate_hz == 0u ||
        prn == 0u || prn > 32u)
        {
            return GNSS_HVX_BAD_ARGUMENT;
        }

    memset(g1, 1, sizeof(g1));
    memset(g2, 1, sizeof(g2));

    for (uint32_t chip = 0; chip < GPS_CA_CHIPS; ++chip)
        {
            const uint8_t tap_a = tap_pairs[prn - 1u][0] - 1u;
            const uint8_t tap_b = tap_pairs[prn - 1u][1] - 1u;
            const uint8_t ca = g1[9] ^ g2[tap_a] ^ g2[tap_b];
            const uint8_t g1_feedback = g1[2] ^ g1[9];
            const uint8_t g2_feedback = g2[1] ^ g2[2] ^ g2[5] ^
                                        g2[7] ^ g2[8] ^ g2[9];

            chips[chip] = ca ? -1.0f : 1.0f;
            memmove(&g1[1], &g1[0], 9u);
            memmove(&g2[1], &g2[0], 9u);
            g1[0] = g1_feedback;
            g2[0] = g2_feedback;
        }

    for (uint32_t sample = 0; sample < output_count; ++sample)
        {
            uint64_t numerator = (uint64_t)sample * GPS_CA_CHIP_RATE;
            uint32_t chip = (uint32_t)(numerator / sample_rate_hz) % GPS_CA_CHIPS;
            output[sample].real = chips[chip];
            output[sample].imag = 0.0f;
        }
    return GNSS_HVX_OK;
}

int gnss_hvx_resample_5000_to_4096(const gnss_hvx_complex32 *input,
                                   gnss_hvx_complex32 *output)
{
    const int half = (int)GNSS_HVX_RESAMPLER_TAPS / 2;

    if (input == NULL || output == NULL)
        {
            return GNSS_HVX_BAD_ARGUMENT;
        }

    initialize_resampler();
    for (uint32_t out = 0; out < GNSS_HVX_FFT_SIZE; ++out)
        {
            const uint64_t position = (uint64_t)out * 625u;
            const int64_t center = (int64_t)(position / 512u);
            const uint32_t phase = (uint32_t)(position % 512u);
            const int64_t first_index = center - half + 1;
            float real = 0.0f;
            float imag = 0.0f;

            if (first_index >= 0 &&
                first_index + (int64_t)GNSS_HVX_RESAMPLER_TAPS <=
                    GNSS_HVX_SOURCE_SAMPLES)
                {
                    const gnss_hvx_complex32 *samples = input + first_index;
                    for (uint32_t tap = 0;
                         tap < GNSS_HVX_RESAMPLER_TAPS;
                         ++tap)
                        {
                            const float weight =
                                resampler_weights[phase][tap];
                            real += samples[tap].real * weight;
                            imag += samples[tap].imag * weight;
                        }
                }
            else
                {
                    for (uint32_t tap = 0;
                         tap < GNSS_HVX_RESAMPLER_TAPS;
                         ++tap)
                        {
                            const uint32_t index = wrap_index(
                                first_index + tap,
                                GNSS_HVX_SOURCE_SAMPLES);
                            const float weight =
                                resampler_weights[phase][tap];
                            real += input[index].real * weight;
                            imag += input[index].imag * weight;
                        }
                }
            output[out].real = real;
            output[out].imag = imag;
        }
    return GNSS_HVX_OK;
}

int gnss_hvx_prepare_fft_samples(const gnss_hvx_request *request,
                                 const gnss_hvx_complex32 *input,
                                 gnss_hvx_complex32 *output)
{
    const int status = gnss_hvx_validate_request(request);

    if (status != GNSS_HVX_OK)
        {
            return status;
        }
    if (input == NULL || output == NULL)
        {
            return GNSS_HVX_BAD_ARGUMENT;
        }
    if (request->source_sample_rate_hz == GNSS_HVX_SOURCE_RATE_4096KHZ)
        {
            if (input != output)
                {
                    memcpy(output,
                           input,
                           GNSS_HVX_FFT_SIZE * sizeof(*output));
                }
            return GNSS_HVX_OK;
        }
    return gnss_hvx_resample_5000_to_4096(input, output);
}

void gnss_hvx_conjugate(const gnss_hvx_complex32 *input,
                        gnss_hvx_complex32 *output,
                        uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i)
        {
            output[i].real = input[i].real;
            output[i].imag = -input[i].imag;
        }
}

int gnss_hvx_pcps_run(const gnss_hvx_request *request,
                      const gnss_hvx_complex32 *source,
                      const gnss_hvx_complex32 *conjugated_code_spectrum,
                      const gnss_hvx_fft_ops *fft,
                      gnss_hvx_complex32 *resampled,
                      gnss_hvx_complex32 *work_time,
                      gnss_hvx_complex32 *work_spectrum,
                      gnss_hvx_complex32 *work_product,
                      gnss_hvx_complex32 *correlation,
                      gnss_hvx_result *result)
{
    float bin_sums[GNSS_HVX_MAX_DOPPLER_BINS] = {0.0f};
    float bin_peaks[GNSS_HVX_MAX_DOPPLER_BINS] = {0.0f};
    uint32_t bin_peak_indices[GNSS_HVX_MAX_DOPPLER_BINS] = {0u};
    int status = gnss_hvx_validate_request(request);

    if (status != GNSS_HVX_OK)
        {
            return status;
        }
    if (source == NULL || conjugated_code_spectrum == NULL || fft == NULL ||
        fft->forward == NULL || fft->inverse == NULL || resampled == NULL ||
        work_time == NULL || work_spectrum == NULL || work_product == NULL ||
        correlation == NULL || result == NULL)
        {
            return GNSS_HVX_BAD_ARGUMENT;
        }
    if (gnss_hvx_prepare_fft_samples(request, source, resampled) != GNSS_HVX_OK)
        {
            return GNSS_HVX_INTERNAL_ERROR;
        }

    for (uint32_t bin = 0; bin < request->doppler_bins; ++bin)
        {
            const int32_t doppler_hz =
                request->doppler_min_hz + (int32_t)bin * request->doppler_step_hz;
            const float phase_step =
                -2.0f * GNSS_PI * (float)doppler_hz /
                (float)request->fft_sample_rate_hz;

            for (uint32_t n = 0; n < request->fft_size; ++n)
                {
                    const float phase = phase_step * (float)n;
                    const float carrier_real = cosf(phase);
                    const float carrier_imag = sinf(phase);
                    work_time[n].real = resampled[n].real * carrier_real -
                                        resampled[n].imag * carrier_imag;
                    work_time[n].imag = resampled[n].real * carrier_imag +
                                        resampled[n].imag * carrier_real;
                }

            if (fft->forward(work_time, request->fft_size, work_spectrum,
                             fft->context) != 0)
                {
                    return GNSS_HVX_FFT_FAILED;
                }

            for (uint32_t n = 0; n < request->fft_size; ++n)
                {
                    const float ar = work_spectrum[n].real;
                    const float ai = work_spectrum[n].imag;
                    const float br = conjugated_code_spectrum[n].real;
                    const float bi = conjugated_code_spectrum[n].imag;
                    work_product[n].real = ar * br - ai * bi;
                    work_product[n].imag = ar * bi + ai * br;
                }

            if (fft->inverse(work_product, request->fft_size, correlation,
                             fft->context) != 0)
                {
                    return GNSS_HVX_FFT_FAILED;
                }

            for (uint32_t n = 0; n < request->fft_size; ++n)
                {
                    const float magnitude = correlation[n].real * correlation[n].real +
                                            correlation[n].imag * correlation[n].imag;
                    bin_sums[bin] += magnitude;
                    if (magnitude > bin_peaks[bin])
                        {
                            bin_peaks[bin] = magnitude;
                            bin_peak_indices[bin] = n;
                        }
                }
        }

    uint32_t best_bin = 0u;
    for (uint32_t bin = 1u; bin < request->doppler_bins; ++bin)
        {
            if (bin_peaks[bin] > bin_peaks[best_bin])
                {
                    best_bin = bin;
                }
        }

    /* Sub-bin Doppler refinement by 3-point parabolic interpolation on the
       amplitude (sqrt of the power peaks) of the best bin and its neighbours.
       Skip at the array edges and when the curvature is degenerate. */
    float bin_offset = 0.0f;
    if (best_bin > 0u && best_bin + 1u < request->doppler_bins)
        {
            const float y1 = sqrtf(bin_peaks[best_bin - 1u]);
            const float y2 = sqrtf(bin_peaks[best_bin]);
            const float y3 = sqrtf(bin_peaks[best_bin + 1u]);
            const float denom = y1 - 2.0f * y2 + y3;
            if (denom < 0.0f)
                {
                    bin_offset = 0.5f * (y1 - y3) / denom;
                    if (bin_offset > 0.5f)
                        {
                            bin_offset = 0.5f;
                        }
                    else if (bin_offset < -0.5f)
                        {
                            bin_offset = -0.5f;
                        }
                }
        }

    const uint32_t opposite_bin =
        (best_bin + request->doppler_bins / 2u) % request->doppler_bins;
    const float input_power =
        bin_sums[opposite_bin] / (float)request->fft_size / 2.0f;

    memset(result, 0, sizeof(*result));
    result->abi_version = GNSS_HVX_ABI_VERSION;
    result->status = GNSS_HVX_OK;
    result->best_doppler_bin = best_bin;
    result->doppler_hz =
        request->doppler_min_hz + (int32_t)best_bin * request->doppler_step_hz;
    result->doppler_refined_hz =
        (float)request->doppler_min_hz +
        ((float)best_bin + bin_offset) * (float)request->doppler_step_hz;
    result->code_phase_fft_samples = bin_peak_indices[best_bin];
    result->code_phase_source_samples =
        (uint32_t)(((uint64_t)bin_peak_indices[best_bin] *
                    request->source_samples +
                    request->fft_size / 2u) /
                   request->fft_size) %
                  request->source_samples;
    result->peak_magnitude = bin_peaks[best_bin];
    result->input_power = input_power;
    result->test_statistic =
        input_power > 1.0e-20f ? bin_peaks[best_bin] / input_power : 0.0f;
    return GNSS_HVX_OK;
}
