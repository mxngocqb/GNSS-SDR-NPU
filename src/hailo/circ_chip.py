#!/usr/bin/env python3
"""Chip-rate circulant product on the Hailo-8: the host sums the wiped samples per chip for 4 sub-chip phases, the NPU
multiplies by the 1023 x 1023 circulant matrix of the C/A code (all codes fit: L*1023 bytes per PRN), |R|^2 and the sum over
Re/Im and K dwells on the chip.  Grid NB bins x 500 Hz (Pocket SDR: 21).
    circ_chip.py L PRNS(comma list) K compile       L*W = 1023 (L=93 W=11, L=341 W=3, L=33 W=31)
 input Y [1][L][rows][W] rows = (phase 4, bin, dwell, Re/Im); output P_p [1][L][4*NB][W]"""
import json, os, sys, time
import numpy as np, onnx, onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as T
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qnn"))
from gen_qnn_acq import ca_code
NC, N, NPH = 1023, 4096, 4
MERGE = "merge" in sys.argv
G = int(os.environ.get("G", "1"))
NB = int(os.environ.get("NB", "21"))
def chips_map():
    n = np.arange(N); return np.stack([np.floor(((n - p) % N) * NC / N).astype(int) % NC for p in range(NPH)])
MAP = chips_map()
def fds(): return (np.arange(NB) - (NB - 1) / 2) * 500.0
def tiles(c, L):
    W = NC // L; k = np.arange(W)[:, None, None]; r, s = np.arange(L)[None, :, None], np.arange(L)[None, None, :]
    return c[(L * k + r - s) % NC]                                         # [k][r][s]
def build(L, prns, K):
    W = NC // L; ni, inits = [], []
    def const(v, dt=np.float32):
        n = f"c{len(inits)}"; inits.append(nh.from_array(np.asarray(v, dtype=dt), n)); return n
    def op(t, i, out=None, **k):
        o = out or f"o{len(ni)}"; ni.append(h.make_node(t, i, [o], name=f"n{len(ni)}_{t}", **k)); return o
    rows = NPH * NB * K * 2; outs = []
    pad = op("Concat", ["Y", op("Slice", ["Y", const([0], np.int64), const([W - 1], np.int64), const([3], np.int64)])], axis=3)
    if MERGE:            # one Conv for all PRNs: output channels (prn, s); three layers in total
        w = np.concatenate([tiles(np.asarray(ca_code(p)), L).astype(np.float32).transpose(2, 1, 0)[:, :, None, :] for p in prns])
        R = op("Conv", [pad, const(w)], kernel_shape=[1, W]); S = op("Mul", [R, R]); C = L * len(prns)
        op("Conv", [S, const(np.ones((C, 1, 2 * K, 1), np.float32))], out="P", kernel_shape=[2 * K, 1], strides=[2 * K, 1], group=C)
        outs.append(h.make_tensor_value_info("P", T.FLOAT, [1, C, NPH * NB, W]))
    else:
      for p in prns:
        w = tiles(np.asarray(ca_code(p)), L).astype(np.float32).transpose(2, 1, 0)[:, :, None, :]           # [s][r][1][k]
        R = op("Conv", [pad, const(w)], kernel_shape=[1, W]); S = op("Mul", [R, R])
        op("Conv", [S, const(np.ones((L, 1, 2 * K, 1), np.float32))], out=f"P{p}", kernel_shape=[2 * K, 1], strides=[2 * K, 1], group=L)
        outs.append(h.make_tensor_value_info(f"P{p}", T.FLOAT, [1, L, NPH * NB, W]))
    g = h.make_graph(ni, "chip", [h.make_tensor_value_info("Y", T.FLOAT, [1, L, rows, W])], outs, inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)]); m.ir_version = 8; onnx.checker.check_model(m); return m
def make_data(x, K, gain=1.0):           # x complex [K][N] -> int8 chip sums [phase][bin][K][re/im][NC]
    wipe = np.exp(-2j * np.pi * fds()[:, None] * np.arange(N)[None] / 4.096e6)
    D = np.zeros((NPH, NB, K, 2, NC), np.float32)
    for k in range(K):
        rms = np.sqrt((np.abs(x[k]) ** 2).mean() / 2); y = x[k][None] * wipe * (32.0 / rms); y = np.clip(np.rint(y.real), -127, 127) + 1j * np.clip(np.rint(y.imag), -127, 127)
        for p in range(NPH):
            for b in range(NB):
                D[p, b, k, 0] = np.clip(np.rint(np.bincount(MAP[p], y[b].real, NC) / 2), -127, 127); D[p, b, k, 1] = np.clip(np.rint(np.bincount(MAP[p], y[b].imag, NC) / 2), -127, 127)
    return D
def rows_of(D, L):                        # [1][L][rows][W]: row = consecutive (phase, bin, dwell, re/im), column w, channel r
    W = NC // L; return D.reshape(-1, W, L).transpose(2, 0, 1)[None].astype(np.float32)
def recorded(path, seg, K):
    a = np.memmap(path, dtype=np.int16, mode="r"); n = a.size // 29; x = np.array(a[seg * n:seg * n + 2 * N * K], dtype=np.float64); return (x[0::2] + 1j * x[1::2]).reshape(K, N)
if __name__ == "__main__" and "split" not in sys.argv:
    L, prns, K = int(sys.argv[1]), [int(v) for v in sys.argv[2].split(",")], int(sys.argv[3]); W = NC // L
    d = os.environ.get("OUT", "/tmp/hp"); os.makedirs(d, exist_ok=True); nm = f"chip_L{L}_P{len(prns)}_{prns[0]}_K{K}{'m' if MERGE else ''}"
    onnx.save(build(L, prns, K), f"{d}/{nm}.onnx"); x = recorded(os.environ["REC"], 0, K); D = make_data(x, K); Y = rows_of(D, L)
    out = ort.InferenceSession(f"{d}/{nm}.onnx").run(None, {"Y": Y})
    if MERGE: out = [out[0][:, i * L:(i + 1) * L] for i in range(len(prns))]
    for p, o in zip(prns, out):
        got = o[0].transpose(1, 2, 0).reshape(NPH, NB, NC)                  # [phase][bin][chip shift s + L w]
        # reference circular correlation by FFT
        code = np.asarray(ca_code(p)); Cf = np.conj(np.fft.fft(code)); R = np.fft.ifft(np.fft.fft(D[:, :, :, 0] + 1j * D[:, :, :, 1], axis=-1) * Cf, axis=-1)
        ref = (np.abs(R) ** 2).sum(2); print(f"{nm} PRN {p}: rel err {np.abs(got - ref).max() / ref.max():.1e}", flush=True)
        cn0 = 10 * np.log10((got.max() - got.mean()) / got.mean() * 1000); ph, bb, ch = np.unravel_index(got.argmax(), got.shape); print(f"   C/N0 {cn0:.1f} bin {bb} shift {ch} chips phase {ph}", flush=True)
    if "compile" in sys.argv and G > 1:
        sys.exit(0)
    if "compile" in sys.argv:
        from hailo_sdk_client import ClientRunner
        r = ClientRunner(hw_arch="hailo8"); t0 = time.time()
        try:
            r.translate_onnx_model(f"{d}/{nm}.onnx", nm); hn = r.get_hn_dict()["layers"]
            cal = [rows_of(make_data(recorded(os.environ["REC"], s, K), K), L)[0].transpose(1, 2, 0) for s in range(12)]
            convs = [k for k, v in hn.items() if v["type"] == "conv"]
            scr = "quantization_param([%s], precision_mode=a8_w4)\n" % ", ".join(convs)
            scr += os.environ.get("EXTRA", "").replace(";", "\n"); r.load_model_script(scr)
            r.optimize(np.stack(cal)); print("optimized %.0fs" % (time.time() - t0), flush=True)
            hef = r.compile(); open(f"{d}/{nm}.hef", "wb").write(hef); print(f"{nm}: HEF {len(hef) / 1e6:.2f} MB after {time.time() - t0:.0f}s", flush=True)
        except Exception as e: print(f"{nm}: FAILED after {time.time() - t0:.0f}s {type(e).__name__}: {str(e)[:400]}", flush=True)


def build_split(L, prn, K, G):
    """one PRN, G branches of NB/G bins each: inputs Y_g [1][L][4*BG*K*2][W] rows (phase, bin of the branch, dwell, Re/Im)"""
    W = NC // L; BG = NB // G; ni, inits = [], []
    def const(v, dt=np.float32):
        n = f"c{len(inits)}"; inits.append(nh.from_array(np.asarray(v, dtype=dt), n)); return n
    def op(t, i, out=None, **k):
        o = out or f"o{len(ni)}"; ni.append(h.make_node(t, i, [o], name=f"n{len(ni)}_{t}", **k)); return o
    w = tiles(np.asarray(ca_code(prn)), L).astype(np.float32).transpose(2, 1, 0)[:, :, None, :]; ins, outs = [], []
    for g in range(G):
        y = f"Y{g}"; ins.append(h.make_tensor_value_info(y, T.FLOAT, [1, L, NPH * BG * K * 2, W]))
        pad = op("Concat", [y, op("Slice", [y, const([0], np.int64), const([W - 1], np.int64), const([3], np.int64)])], axis=3)
        R = op("Conv", [pad, const(w)], kernel_shape=[1, W]); S = op("Mul", [R, R])
        op("Conv", [S, const(np.ones((L, 1, 2 * K, 1), np.float32))], out=f"P{g}", kernel_shape=[2 * K, 1], strides=[2 * K, 1], group=L)
        outs.append(h.make_tensor_value_info(f"P{g}", T.FLOAT, [1, L, NPH * BG, W]))
    m = h.make_model(h.make_graph(ni, "chips", ins, outs, inits), opset_imports=[h.make_opsetid("", 13)]); m.ir_version = 8; onnx.checker.check_model(m); return m
def compile_split(L, prn, K, G):
    d = os.environ.get("OUT", "/tmp/hp"); os.makedirs(d, exist_ok=True); nm = f"chips_L{L}_G{G}_p{prn}"; BG = NB // G
    onnx.save(build_split(L, prn, K, G), f"{d}/{nm}.onnx")
    def split(D):                       # [phase][bin][K][2][NC] -> G arrays [phase][BG][K][2][NC] as NHWC rows
        return [D[:, g * BG:(g + 1) * BG].reshape(-1, NC // L, L).astype(np.float32) for g in range(G)]
    br = split(make_data(recorded(os.environ["REC"], 0, K), K)); out = ort.InferenceSession(f"{d}/{nm}.onnx").run(None, {f"Y{g}": br[g].transpose(2, 0, 1)[None] for g in range(G)})
    got = np.concatenate([o[0].transpose(1, 2, 0).reshape(NPH, BG, NC) for o in out], axis=1); code = np.asarray(ca_code(prn)); D = make_data(recorded(os.environ["REC"], 0, K), K)
    R = np.fft.ifft(np.fft.fft(D[:, :, :, 0] + 1j * D[:, :, :, 1], axis=-1) * np.conj(np.fft.fft(code)), axis=-1); ref = (np.abs(R) ** 2).sum(2); print(f"{nm}: rel err {np.abs(got - ref).max() / ref.max():.1e}", flush=True)
    from hailo_sdk_client import ClientRunner
    r = ClientRunner(hw_arch="hailo8"); t0 = time.time()
    try:
        r.translate_onnx_model(f"{d}/{nm}.onnx", nm); hn = r.get_hn_dict()["layers"]
        cal = [split(make_data(recorded(os.environ["REC"], s, K), K)) for s in range(12)]
        ins = sorted([k for k, v in hn.items() if v["type"] == "input_layer"], key=lambda k: int(k.split("input_layer")[-1]))
        convs = [k for k, v in hn.items() if v["type"] == "conv"]; r.load_model_script("quantization_param([%s], precision_mode=a8_w4)\n" % ", ".join(convs))
        r.optimize({ins[g]: np.stack([c[g] for c in cal]) for g in range(G)}); hef = r.compile(); open(f"{d}/{nm}.hef", "wb").write(hef); print(f"{nm}: HEF {len(hef) / 1e6:.2f} MB after {time.time() - t0:.0f}s", flush=True)
    except Exception as e: print(f"{nm}: FAILED after {time.time() - t0:.0f}s {type(e).__name__}: {str(e)[:300]}", flush=True)
if __name__ == "__main__" and "split" in sys.argv:
    compile_split(int(sys.argv[1]), int(sys.argv[2].split(",")[0]), int(sys.argv[3]), G)
