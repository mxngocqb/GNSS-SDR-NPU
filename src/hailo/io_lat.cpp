// Cost of a call to the Hailo-8 over PCIe: wall time of one frame (bindings, run_async, wait), as the
// acquisition hosts call it, and the rate of back-to-back frames with up to Q frames in flight.
//   io_lat <hef> [reps] [queue]
// prints: hef input_bytes output_bytes single_median_ms single_p95_ms stream_frames_per_s stream_MB_per_s
#include <hailo/hailort.hpp>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <algorithm>
#include <chrono>
#include <vector>
using namespace hailort;
static double now() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const int reps = argc > 2 ? atoi(argv[2]) : 300, Q = argc > 3 ? atoi(argv[3]) : 8;
    auto vdev = VDevice::create().expect("vdevice");
    auto im = vdev->create_infer_model(argv[1]).expect("model");
    im->set_batch_size(1);
    auto in0 = im->input().expect("in"); in0.set_format_type(HAILO_FORMAT_TYPE_UINT8);
    auto oo = im->output().expect("out"); oo.set_format_type(HAILO_FORMAT_TYPE_UINT8);
    const size_t isz = in0.get_frame_size(), osz = oo.get_frame_size();
    auto cim = im->configure().expect("configure");
    auto alp = [](size_t n) { return (uint8_t *)aligned_alloc(16384, (n + 16383) / 16384 * 16384); };
    std::vector<uint8_t *> in(Q), out(Q);
    for (int q = 0; q < Q; q++) { in[q] = alp(isz); out[q] = alp(osz); memset(in[q], 1, isz); }
    auto one = [&](int q) {
        auto b = cim.create_bindings().expect("bind");
        b.input()->set_buffer(MemoryView(in[q], isz)); b.output()->set_buffer(MemoryView(out[q], osz));
        return cim.run_async(std::vector<ConfiguredInferModel::Bindings>{b}).expect("run");
    };
    for (int i = 0; i < 20; i++) one(0).wait(std::chrono::milliseconds(10000));   // warm-up
    std::vector<double> t(reps);
    for (int i = 0; i < reps; i++) {
        double t0 = now(); auto j = one(0);
        if (j.wait(std::chrono::milliseconds(10000)) != HAILO_SUCCESS) return 3;
        t[i] = (now() - t0) * 1e3;
    }
    std::sort(t.begin(), t.end());
    // streaming: keep Q frames in flight
    const int nf = std::max(reps, 64);
    double t0 = now();
    std::vector<AsyncInferJob> jobs;
    for (int i = 0; i < nf; i++) {
        if ((int)jobs.size() == Q) { jobs.front().wait(std::chrono::milliseconds(10000)); jobs.erase(jobs.begin()); }
        jobs.push_back(one(i % Q));
    }
    for (auto &j : jobs) j.wait(std::chrono::milliseconds(10000));
    double ts = now() - t0;
    printf("%s %zu %zu %.4f %.4f %.1f %.1f\n", argv[1], isz, osz, t[reps / 2], t[(int)(0.95 * (reps - 1))], nf / ts,
           nf * (double)(isz + osz) / ts / 1e6);
    return 0;
}
