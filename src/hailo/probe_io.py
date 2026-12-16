#!/usr/bin/env python3
"""E1: input rate of the chip with a trivial network (1x1 depthwise Conv)     probe_io.py io H W C
   E2: does the compiler accept the carrier wipe-off on the chip (const products)?   probe_io.py wipe L B K"""
import os, sys, time
import numpy as np, onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
os.environ["CUDA_VISIBLE_DEVICES"] = ""
d = os.environ.get("OUT", "/tmp/hp"); os.makedirs(d, exist_ok=True)
def comp(g, name, calib):
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)]); m.ir_version = 8
    onnx.checker.check_model(m); onnx.save(m, f"{d}/{name}.onnx")
    from hailo_sdk_client import ClientRunner
    r = ClientRunner(hw_arch="hailo8"); t0 = time.time()
    try:
        r.translate_onnx_model(f"{d}/{name}.onnx", name); print(name, "parsed", flush=True)
        r.optimize(calib); hef = r.compile(); open(f"{d}/{name}.hef", "wb").write(hef)
        print(name, "HEF %.2f MB %.0fs" % (len(hef) / 1e6, time.time() - t0), flush=True)
    except Exception as e:
        print(name, "FAILED", type(e).__name__, str(e)[:500], flush=True)
if sys.argv[1] == "io":
    H, W, C = map(int, sys.argv[2:5])
    g = h.make_graph([h.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[1, 1], group=C, name="dw")], "g",
                     [h.make_tensor_value_info("x", T.FLOAT, [1, C, H, W])], [h.make_tensor_value_info("y", T.FLOAT, [1, C, H, W])],
                     [nh.from_array(np.ones((C, 1, 1, 1), np.float32), "w")])
    comp(g, f"io_{H}x{W}x{C}", np.random.default_rng(0).normal(0, 32, (32, H, W, C)).round().clip(-127, 127).astype(np.float32))
else:
    L, B, K = map(int, sys.argv[2:5]); N = 4096; W = N // L
    ni, inits = [], []
    def const(v):
        n = f"c{len(inits)}"; inits.append(nh.from_array(np.asarray(v, dtype=np.float32), n)); return n
    def op(t, i, out=None, **k):
        o = out or f"o{len(ni)}"; ni.append(h.make_node(t, i, [o], name=f"n{len(ni)}_{t}", **k)); return o
    f = -5164 + 333 * np.arange(B); n = np.arange(N)
    c = np.cos(2 * np.pi * f[:, None] * n[None] / 4.096e6).reshape(B, W, L); s_ = np.sin(2 * np.pi * f[:, None] * n[None] / 4.096e6).reshape(B, W, L)
    C = np.repeat(c[:, None], K, 1).reshape(B * K, W, L).transpose(2, 0, 1)[None]; S = np.repeat(s_[:, None], K, 1).reshape(B * K, W, L).transpose(2, 0, 1)[None]
    # inputs [1][L][K][W] Re and Im
    xr = op("Concat", ["xr"] * B, axis=2); xi = op("Concat", ["xi"] * B, axis=2)
    cC, cS = const(C), const(S)
    yre = op("Add", [op("Mul", [xr, cC]), op("Mul", [xi, cS])])
    yim = op("Sub", [op("Mul", [xi, cC]), op("Mul", [xr, cS])], out="yim")
    g = h.make_graph(ni, "g", [h.make_tensor_value_info(x, T.FLOAT, [1, L, K, W]) for x in ("xr", "xi")],
                     [h.make_tensor_value_info(yre, T.FLOAT, [1, L, B * K, W]), h.make_tensor_value_info("yim", T.FLOAT, [1, L, B * K, W])], inits)
    rng = np.random.default_rng(0); q = lambda: rng.normal(0, 32, (16, K, W, L)).round().clip(-127, 127).astype(np.float32)
    nm = f"wipe_L{L}_B{B}_K{K}"
    comp(g, nm, {f"{nm}/input_layer1": q(), f"{nm}/input_layer2": q()})
