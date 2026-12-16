// Time to load a HEF onto the Hailo-8: VDevice::create, create_infer_model, configure, and the first frame.
#include <hailo/hailort.hpp>
#include <chrono>
#include <cstdio>
#include <vector>
#include <cstdlib>
using namespace hailort;
static double ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
int main(int argc, char **argv) {
    auto t0 = std::chrono::steady_clock::now();
    auto vdev = VDevice::create().expect("vdevice");
    auto t1 = std::chrono::steady_clock::now();
    auto im = vdev->create_infer_model(argv[1]).expect("model"); im->set_batch_size(1);
    im->input().expect("in").set_format_type(HAILO_FORMAT_TYPE_UINT8);
    auto t2 = std::chrono::steady_clock::now();
    auto cim = im->configure().expect("configure");
    auto t3 = std::chrono::steady_clock::now();
    size_t isz = im->input().expect("in").get_frame_size(), osz = im->output().expect("out").get_frame_size();
    std::vector<uint8_t> in(isz, 128), out(osz);
    auto b = cim.create_bindings().expect("b"); b.input()->set_buffer(MemoryView(in.data(), isz)); b.output()->set_buffer(MemoryView(out.data(), osz));
    auto j = cim.run_async(std::vector<ConfiguredInferModel::Bindings>{b}).expect("run"); j.wait(std::chrono::milliseconds(60000));
    auto t4 = std::chrono::steady_clock::now();
    printf("%s vdevice %.1f model %.1f configure %.1f first_frame %.1f total %.1f ms\n", argv[1], ms(t0,t1), ms(t1,t2), ms(t2,t3), ms(t3,t4), ms(t0,t4));
}
