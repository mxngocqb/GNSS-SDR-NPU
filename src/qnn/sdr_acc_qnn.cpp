//  Pocket SDR acquisition accelerator plugin for the Hexagon HTP (QNN), for a timing comparison.
//
//  Port of src/sdr_acc_axcl.cpp of PocketSDR-NPU (T. Suzuki, arXiv 2611.18186): shared DFT of the
//  windows by the host (FFTW, NTHREAD threads), Doppler bins by shifts of the DFT, four-step IDFT
//  by matrix products, power and sum over nw windows on the NPU, groups of windows summed by the
//  host.  Models of gen_qnn_acq.py.
//
//  options: model=<context binary>[,threads=n]   (QNN_LIB: directory of libQnnHtp.so)
#include <arm_neon.h>
#include <dlfcn.h>
#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <atomic>
#include <string>
#include <thread>
#include <vector>
#include "HTP/QnnHtpDevice.h"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include "sdr_acc.h"

#define PI 3.1415926535897932
#define SX 32.0
#define SC 127.0
#define SG (1.0 / 128.0)   // scale of the correlations in the model (gen_qnn_acq.py)

typedef __fp16 f16_t;
typedef void *(*rpcmem_alloc_t)(int, uint32_t, int);
typedef void (*rpcmem_free_t)(void *);
typedef int (*rpcmem_to_fd_t)(void *);

static QNN_INTERFACE_VER_TYPE q;
static Qnn_BackendHandle_t be;
static Qnn_DeviceHandle_t dev;
static Qnn_ContextHandle_t ctx;
static Qnn_GraphHandle_t graph;
static std::vector<Qnn_Tensor_t> tin, tout;
static std::vector<std::vector<uint32_t>> dims;
#define NSET 20
static void *buf_x[NSET][2], *buf_in[4], *buf_out;
static std::vector<Qnn_Tensor_t> tins[NSET];
static int ix_in[4], M_, A_, B_, K_, R_, nw_;
static uint32_t pcfg;
static QnnHtpDevice_PerfInfrastructure_t perf;
static int nthread = 4, ready = 0, prof_on = 0;
static double ts[4];
static int ncall;
static fftwf_plan plan;
static void *lib_htp, *lib_sys, *lib_rpc;
static QnnSystemContext_Handle_t sctx;
static QNN_SYSTEM_INTERFACE_VER_TYPE qs;
static std::vector<char> blob;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static const char *tname(const Qnn_Tensor_t &t) { return t.version == QNN_TENSOR_VERSION_2 ? t.v2.name : t.v1.name; }
static Qnn_DataType_t ttype(const Qnn_Tensor_t &t) { return t.version == QNN_TENSOR_VERSION_2 ? t.v2.dataType : t.v1.dataType; }
static Qnn_QuantizeParams_t tquant(const Qnn_Tensor_t &t) { return t.version == QNN_TENSOR_VERSION_2 ? t.v2.quantizeParams : t.v1.quantizeParams; }
static uint32_t *tdims(const Qnn_Tensor_t &t) { return t.version == QNN_TENSOR_VERSION_2 ? t.v2.dimensions : t.v1.dimensions; }
static uint32_t trank(const Qnn_Tensor_t &t) { return t.version == QNN_TENSOR_VERSION_2 ? t.v2.rank : t.v1.rank; }

static size_t tbytes(Qnn_DataType_t t)
{
    switch (t) {
        case QNN_DATATYPE_FLOAT_32: return 4;
        case QNN_DATATYPE_FLOAT_16: case QNN_DATATYPE_UFIXED_POINT_16: case QNN_DATATYPE_SFIXED_POINT_16: return 2;
        default: return 1;
    }
}

// shared (zero-copy) buffer of a tensor
static int share(Qnn_Tensor_t &t, void **buf)
{
    rpcmem_alloc_t al = (rpcmem_alloc_t)dlsym(lib_rpc, "rpcmem_alloc");
    rpcmem_to_fd_t fd = (rpcmem_to_fd_t)dlsym(lib_rpc, "rpcmem_to_fd");
    size_t n = tbytes(ttype(t));
    for (uint32_t i = 0; i < trank(t); i++) n *= tdims(t)[i];
    *buf = al(25, 1, (int)n);
    if (!*buf) return 0;
    memset(*buf, 0, n);
    Qnn_MemDescriptor_t d = QNN_MEM_DESCRIPTOR_INIT;
    d.memShape.numDim = trank(t);
    d.memShape.dimSize = tdims(t);
    d.dataType = ttype(t);
    d.memType = QNN_MEM_TYPE_ION;
    d.ionInfo.fd = fd(*buf);
    Qnn_MemHandle_t h;
    if (q.memRegister(ctx, &d, 1, &h) != QNN_SUCCESS) return 0;
    if (t.version == QNN_TENSOR_VERSION_2) { t.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE; t.v2.memHandle = h; }
    else { t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE; t.v1.memHandle = h; }
    return 1;
}

static void burst(int on)
{
    QnnHtpPerfInfrastructure_PowerConfig_t c[3];
    memset(c, 0, sizeof(c));
    c[0].option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    QnnHtpPerfInfrastructure_DcvsV3_t &d = c[0].dcvsV3Config;
    d.contextId = pcfg;
    d.setDcvsEnable = 1; d.dcvsEnable = on ? 0 : 1;
    d.powerMode = on ? QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE : QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
    d.setSleepLatency = 1; d.sleepLatency = 40;
    d.setSleepDisable = 1; d.sleepDisable = on;
    d.setBusParams = d.setCoreParams = 1;
    QnnHtpPerfInfrastructure_VoltageCorner_t v = on ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER : DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER;
    d.busVoltageCornerMin = d.busVoltageCornerTarget = d.busVoltageCornerMax = v;
    d.coreVoltageCornerMin = d.coreVoltageCornerTarget = d.coreVoltageCornerMax = v;
    c[1].option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
    c[1].rpcControlLatencyConfig = 100;
    c[2].option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
    c[2].rpcPollingTimeConfig = on ? 9999 : 0;
    const QnnHtpPerfInfrastructure_PowerConfig_t *p[4] = {&c[0], &c[1], &c[2], NULL};
    if (perf.setPowerConfig(pcfg, p) != QNN_SUCCESS) fprintf(stderr, "sdr_acc_qnn: power config error\n");
}

static int fail(const char *s) { fprintf(stderr, "sdr_acc_qnn: %s\n", s); return 0; }

static int qnn_init(const char *opt)
{
    std::string s = opt ? opt : "", model;
    for (size_t p = 0; p < s.size();) {
        size_t e = s.find(',', p);
        std::string t = s.substr(p, e == std::string::npos ? e : e - p);
        if (!t.compare(0, 6, "model=")) model = t.substr(6);
        if (!t.compare(0, 8, "threads=")) nthread = atoi(t.c_str() + 8);
        if (e == std::string::npos) break;
        p = e + 1;
    }
    prof_on = getenv("SDR_ACC_QNN_PROF") != NULL;
    std::string dir = getenv("QNN_LIB") ? getenv("QNN_LIB") : ".";
    lib_htp = dlopen((dir + "/libQnnHtp.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
    lib_sys = dlopen((dir + "/libQnnSystem.so").c_str(), RTLD_NOW);
    lib_rpc = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib_htp || !lib_sys || !lib_rpc) return fail(dlerror());
    typedef Qnn_ErrorHandle_t (*gp_t)(const QnnInterface_t ***, uint32_t *);
    typedef Qnn_ErrorHandle_t (*gs_t)(const QnnSystemInterface_t ***, uint32_t *);
    const QnnInterface_t **ip; const QnnSystemInterface_t **sp; uint32_t n;
    ((gp_t)dlsym(lib_htp, "QnnInterface_getProviders"))(&ip, &n);
    q = ip[0]->QNN_INTERFACE_VER_NAME;
    ((gs_t)dlsym(lib_sys, "QnnSystemInterface_getProviders"))(&sp, &n);
    qs = sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    if (q.backendCreate(NULL, NULL, &be) != QNN_SUCCESS) return fail("backendCreate");
    if (q.deviceCreate(NULL, NULL, &dev) != QNN_SUCCESS) return fail("deviceCreate");
    FILE *fp = fopen(model.c_str(), "rb");
    if (!fp) return fail("model file");
    fseek(fp, 0, SEEK_END); blob.resize(ftell(fp)); fseek(fp, 0, SEEK_SET);
    if (fread(blob.data(), 1, blob.size(), fp) != blob.size()) return fail("model read");
    fclose(fp);
    const QnnSystemContext_BinaryInfo_t *bi; Qnn_ContextBinarySize_t bs;
    qs.systemContextCreate(&sctx);
    if (qs.systemContextGetBinaryInfo(sctx, blob.data(), blob.size(), &bi, &bs) != QNN_SUCCESS) return fail("binary info");
    QnnSystemContext_GraphInfo_t *gi = bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3 ? bi->contextBinaryInfoV3.graphs :
        bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 ? bi->contextBinaryInfoV2.graphs : bi->contextBinaryInfoV1.graphs;
    const QnnSystemContext_GraphInfoV1_t &g = gi[0].graphInfoV1;     // common prefix of V1..V3
    if (q.contextCreateFromBinary(be, dev, NULL, blob.data(), blob.size(), &ctx, NULL) != QNN_SUCCESS) return fail("context");
    if (q.graphRetrieve(ctx, g.graphName, &graph) != QNN_SUCCESS) return fail("graph");
    tin.assign(g.graphInputs, g.graphInputs + g.numGraphInputs);
    tout.assign(g.graphOutputs, g.graphOutputs + g.numGraphOutputs);
    const char *names[4] = {"xr", "xi", "cr", "ci"};
    for (int i = 0; i < 4; i++) {
        ix_in[i] = -1;
        for (size_t j = 0; j < tin.size(); j++) if (!strcmp(tname(tin[j]), names[i])) ix_in[i] = (int)j;
        if (ix_in[i] < 0 || !share(tin[ix_in[i]], &buf_in[i])) return fail("input");
    }
    if (!share(tout[0], &buf_out)) return fail("output");
    for (int g = 0; g < NSET; g++) {
        tins[g] = tin;
        for (int c = 0; c < 2; c++) if (!share(tins[g][ix_in[c]], &buf_x[g][c])) return fail("input set");
    }
    uint32_t *d = tdims(tin[ix_in[0]]), *o = tdims(tout[0]);
    B_ = d[1]; nw_ = d[2]; A_ = d[3]; M_ = A_ * B_; R_ = o[1]; K_ = o[2];
    if (prof_on) fprintf(stderr, "sdr_acc_qnn: M=%d (A=%d B=%d) K=%d nw=%d R=%d types in %x out %x\n", M_, A_, B_, K_, nw_, R_,
        ttype(tin[ix_in[0]]), ttype(tout[0]));

    QnnDevice_Infrastructure_t inf = NULL;
    if (q.deviceGetInfrastructure(&inf) != QNN_SUCCESS) return fail("infrastructure");
    perf = ((QnnHtpDevice_Infrastructure_t *)inf)->perfInfra;
    if (perf.createPowerConfigId(0, 0, &pcfg) != QNN_SUCCESS) return fail("power config id");
    burst(1);
    fftwf_complex *a = fftwf_alloc_complex(M_), *b = fftwf_alloc_complex(M_);
    plan = fftwf_plan_dft_1d(M_, a, b, FFTW_FORWARD, FFTW_MEASURE);
    fftwf_free(a); fftwf_free(b);
    for (int i = 0; i < 3; i++) q.graphExecute(graph, tin.data(), tin.size(), tout.data(), tout.size(), NULL, NULL);
    ready = 1;
    return 1;
}

static void qnn_exit(void)
{
    if (!ready) return;
    if (prof_on && ncall) fprintf(stderr, "sdr_acc_qnn: %d calls, ms per call: prepare %.3f run %.3f out %.3f peak %.3f\n", ncall,
        ts[0] / ncall * 1e3, ts[1] / ncall * 1e3, ts[2] / ncall * 1e3, ts[3] / ncall * 1e3);
    burst(0);
    perf.destroyPowerConfigId(pcfg);
    q.contextFree(ctx, NULL); q.deviceFree(dev); q.backendFree(be);
    qs.systemContextFree(sctx);
    ready = 0;
}

// integer-valued floats to the type of an input tensor
static void put(int i, void *base, size_t off, const float *__restrict v, int n)
{
    const Qnn_Tensor_t &t = tin[ix_in[i]];
    Qnn_DataType_t ty = ttype(t);
    if (ty == QNN_DATATYPE_FLOAT_32) memcpy((float *)base + off, v, n * 4);
    else if (ty == QNN_DATATYPE_FLOAT_16) { f16_t *__restrict p = (f16_t *)base + off; for (int k = 0; k < n; k++) p[k] = (f16_t)v[k]; }
    else {
        Qnn_ScaleOffset_t so = tquant(t).scaleOffsetEncoding;
        float is = 1.0f / so.scale, zp = (float)-so.offset + 0.5f, mx = ty == QNN_DATATYPE_UFIXED_POINT_16 ? 65535.f : 255.f;
        if (ty == QNN_DATATYPE_UFIXED_POINT_16) {
            uint16_t *__restrict p = (uint16_t *)base + off;
            for (int k = 0; k < n; k++) { float w = v[k] * is + zp; w = w < 0 ? 0 : (w > mx ? mx : w); p[k] = (uint16_t)w; }
        } else {
            uint8_t *__restrict p = (uint8_t *)base + off;
            for (int k = 0; k < n; k++) { float w = v[k] * is + zp; w = w < 0 ? 0 : (w > mx ? mx : w); p[k] = (uint8_t)w; }
        }
    }
}

static void carr_table(double f, int M, float *tab)
{
    double dr = cos(-2 * PI * f), di = sin(-2 * PI * f);
    for (int n = 0, j = 0; n < M; n += 160) {
        double ph = -2 * PI * fmod(f * n, 1.0), cr = cos(ph), ci = sin(ph);
        for (j = n; j < n + 160 && j < M; j++) {
            tab[2 * j] = (float)cr; tab[2 * j + 1] = (float)ci;
            double t = cr * dr - ci * di; ci = cr * di + ci * dr; cr = t;
        }
    }
}

// X [k2][k1] of a window -> tensor [1][B][nw][A]
static void prep_window(const int8_t *__restrict x, const float *__restrict tab, double sx, int set, int slot,
    fftwf_complex *__restrict in, fftwf_complex *__restrict out, float *__restrict re, float *__restrict im)
{
    for (int n = 0; n < M_; n++) {
        float a = x[2 * n], b = x[2 * n + 1], c = tab[2 * n], s = tab[2 * n + 1];
        in[n][0] = a * c - b * s; in[n][1] = a * s + b * c;
    }
    fftwf_execute_dft(plan, in, out);
    float sc = (float)(SX / sqrt((double)M_) / sx);
    for (int m = 0; m < M_; m++) {
        float r = rintf(out[m][0] * sc), i = rintf(out[m][1] * sc);
        re[m] = r < -128 ? -128 : (r > 127 ? 127 : r); im[m] = i < -128 ? -128 : (i > 127 ? 127 : i);
    }
    for (int k2 = 0; k2 < B_; k2++) {
        size_t off = ((size_t)k2 * nw_ + slot) * A_;
        put(0, buf_x[set][0], off, re + k2 * A_, A_);
        put(1, buf_x[set][1], off, im + k2 * A_, A_);
    }
}

static int search_multi(const int8_t **xs, int NW, const float *code, int M, double fs, const double *fc, int K, int nout,
    float *P, int ldP, float *Pk, int *ixk, sdr_acc_prof_t *prof)
{
    if (!ready || M != M_ || K != K_ || nout != R_ * B_) return 0;
    for (int k = 1; k < K; k++) if (fabs((fc[k] - fc[0]) * M / fs - k) > 1e-3) return 0;
    double t0 = now(), tp = 0, tr = 0, to = 0;
    static std::vector<float> acc, tab, c8r, c8i;
    static std::vector<double> sx;
    acc.assign((size_t)K * nout, 0.f);
    tab.resize(2 * M); c8r.resize(M); c8i.resize(M); sx.resize(NW);
    carr_table(fc[0] / fs, M, tab.data());
    double sxm = 0, cmax = 0;
    for (int w = 0; w < NW; w++) {
        int64_t v = 0;
        for (int i = 0; i < 2 * M; i++) v += xs[w][i] * xs[w][i];
        sx[w] = sqrt((double)v / M);
        if (sx[w] <= 0) return 0;
        sxm += sx[w] * sx[w] / NW;
    }
    for (int i = 0; i < M; i++) { double v = (double)code[2 * i] * code[2 * i] + (double)code[2 * i + 1] * code[2 * i + 1]; if (v > cmax) cmax = v; }
    cmax = sqrt(cmax);
    float s = (float)(SC / cmax);
    for (int i = 0; i < M; i++) { c8r[i] = rintf(code[2 * i] * s); c8i[i] = rintf(code[2 * i + 1] * s); }
    put(2, buf_in[2], 0, c8r.data(), M); put(3, buf_in[3], 0, c8i.data(), M);
    tp += now() - t0;

    const Qnn_Tensor_t &ot = tout[0];
    Qnn_DataType_t oty = ttype(ot);
    float oscale = 1.f; int ooff = 0;
    if (oty != QNN_DATATYPE_FLOAT_16 && oty != QNN_DATATYPE_FLOAT_32) { oscale = tquant(ot).scaleOffsetEncoding.scale; ooff = tquant(ot).scaleOffsetEncoding.offset; }
    int ng = (NW + nw_ - 1) / nw_;
    if (ng > NSET) return 0;
    static std::atomic<int> left[NSET];
    for (int g = 0; g < ng; g++) left[g] = nw_;
    std::atomic<int> next(0);
    auto work = [&]() {
        fftwf_complex *in = fftwf_alloc_complex(M), *out = fftwf_alloc_complex(M);
        float *t = (float *)fftwf_malloc(sizeof(float) * 2 * M);
        for (int w; (w = next++) < ng * nw_;) {
            int g = w / nw_, slot = w % nw_;
            if (w < NW) prep_window(xs[w], tab.data(), sx[w], g, slot, in, out, t, t + M);
            else {
                memset(t, 0, sizeof(float) * A_);
                for (int k2 = 0; k2 < B_; k2++) for (int c = 0; c < 2; c++) put(c, buf_x[g][c], ((size_t)k2 * nw_ + slot) * A_, t, A_);
            }
            left[g]--;
        }
        fftwf_free(in); fftwf_free(out); fftwf_free(t);
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nthread; i++) th.emplace_back(work);
    for (int g = 0, n; g < ng; g++) {
        double t1 = now();
        while (left[g] > 0) std::this_thread::yield();
        double t2 = now();
        std::vector<Qnn_Tensor_t> &tin = tins[g];
        (void)n;
        if (q.graphExecute(graph, tin.data(), tin.size(), tout.data(), tout.size(), NULL, NULL) != QNN_SUCCESS) return fail("graphExecute");
        double t3 = now();
        for (int p1 = 0; p1 < R_; p1++) for (int k = 0; k < K; k++) {
            size_t off = ((size_t)p1 * K + k) * B_;
            float *__restrict a = acc.data() + (size_t)k * nout + p1 * B_;
            if (oty == QNN_DATATYPE_FLOAT_16) { const f16_t *o = (const f16_t *)buf_out + off; for (int j = 0; j < B_; j++) a[j] += (float)o[j]; }
            else if (oty == QNN_DATATYPE_FLOAT_32) { const float *o = (const float *)buf_out + off; for (int j = 0; j < B_; j++) a[j] += o[j]; }
            else if (oty == QNN_DATATYPE_UFIXED_POINT_16) { const uint16_t *o = (const uint16_t *)buf_out + off; for (int j = 0; j < B_; j++) a[j] += (float)((int)o[j] + ooff) * oscale; }
            else { const uint8_t *o = (const uint8_t *)buf_out + off; for (int j = 0; j < B_; j++) a[j] += (float)((int)o[j] + ooff) * oscale; }
        }
        double t4 = now();
        tp += t2 - t1; tr += t3 - t2; to += t4 - t3;
    }
    for (auto &x : th) x.join();
    double t5 = now();
    float sc = (float)(64.0 / ((double)M * M) / (SX * SX) / (SC * SC) / (SG * SG) * sxm * cmax * cmax);
    if (P) {
        for (int k = 0; k < K; k++) { const float *a = acc.data() + (size_t)k * nout; float *__restrict p = P + (size_t)k * ldP; for (int j = 0; j < nout; j++) p[j] += a[j] * sc; }
    } else {
        float mx = -1.f; double sum = 0; int km = 0;
        for (int k = 0; k < K; k++) {
            const float *a = acc.data() + (size_t)k * nout;
            float m = -1.f, v = 0;
            for (int j = 0; j < nout; j++) { m = a[j] > m ? a[j] : m; v += a[j]; }
            sum += v;
            if (m > mx) { mx = m; km = k; }
        }
        int jm = 0;
        for (const float *a = acc.data() + (size_t)km * nout; a[jm] != mx; jm++) ;
        ixk[0] = km; ixk[1] = jm;
        Pk[0] = mx * sc; Pk[1] = (float)(sum / ((double)K * nout)) * sc;
        Pk[2] = km > 0 ? acc[(size_t)(km - 1) * nout + jm] * sc : 0.f;
        Pk[3] = km + 1 < K ? acc[(size_t)(km + 1) * nout + jm] * sc : 0.f;
    }
    double t6 = now();
    ts[0] += tp; ts[1] += tr; ts[2] += to; ts[3] += t6 - t5; ncall++;
    if (prof) { prof->t_in = tp; prof->t_exec = tr; prof->t_out = to + t6 - t5; }
    return 1;
}

static int f_one(const int8_t *x, const float *code, int M, double fs, const double *fc, int K, int nout, float *P, int ldP, sdr_acc_prof_t *prof)
{ return search_multi(&x, 1, code, M, fs, fc, K, nout, P, ldP, NULL, NULL, prof); }
static int f_multi(const int8_t **x, int NW, const float *code, int M, double fs, const double *fc, int K, int nout, float *P, int ldP, sdr_acc_prof_t *prof)
{ return search_multi(x, NW, code, M, fs, fc, K, nout, P, ldP, NULL, NULL, prof); }
static int f_peak(const int8_t **x, int NW, const float *code, int M, double fs, const double *fc, int K, int nout, float *Pk, int *ix, sdr_acc_prof_t *prof)
{ return search_multi(x, NW, code, M, fs, fc, K, nout, NULL, 0, Pk, ix, prof); }

static const sdr_acc_plugin_t plugin = {SDR_ACC_API_VER, "qnn", qnn_init, qnn_exit, f_one, f_multi, f_peak};
extern "C" const sdr_acc_plugin_t *sdr_acc_plugin(void) { return &plugin; }
