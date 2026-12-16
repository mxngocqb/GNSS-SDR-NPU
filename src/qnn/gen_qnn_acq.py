#!/usr/bin/env python3
"""ONNX graphs of the PocketSDR-NPU code search (arXiv 2611.18186) for the Hexagon HTP.

Same algorithm as lib/build/gen_axcl_acq.py of PocketSDR-NPU (shared DFT of the window from the
host, Doppler bins as shifts of the DFT, four-step IDFT by matrix products, power, sum over the
windows).  Only the tensor layout differs: the Doppler bins and windows are the H dimension
([1, C, nw*Kc, W], 1x1 Conv), which the HTP handles without grouped convolutions.

    gen_qnn_acq.py out_dir M Kc nw mode [ncal]
       mode: c3  complex product by 3 real Convs (as the authors)
             c4  complex product by one real Conv of twice the channels
"""
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

SX, SC = 32.0, 127.0
SG = 2.0 ** -7     # scale of the correlations, keeps the powers inside FP16


def factorize(M):
    for a in range(int(np.sqrt(M)), 7, -1):
        if M % a == 0 and a % 2 == 0 and a * a != M:     # A == B: the converter drops the transposes
            return a, M // a
    raise ValueError(M)


def build(A, B, Kc, nw, mode):
    R = A // 2
    M = A * B
    nodes, inits, cnt = [], [], [0]

    def nm(p):
        cnt[0] += 1
        return f"{p}_{cnt[0]}"

    def const(v, dt=np.float32):
        n = nm("c")
        inits.append(nh.from_array(np.asarray(v, dtype=dt), n))
        return n

    def op(t, ins, out=None, **kw):
        o = out or nm(t)
        nodes.append(h.make_node(t, ins, [o], name=nm("n_" + t), **kw))
        return o

    def dft(n, sgn, rows):
        k = np.asarray(rows)[:, None] * np.arange(n)[None, :]
        return np.exp(sgn * 2j * np.pi * (k % n) / n) / np.sqrt(n)

    def conv(x, w):
        return op("Conv", [x, const(w[:, :, None, None])], kernel_shape=[1, 1])

    def cconv(xr, xi, w):
        if mode == "c3":
            c1 = conv(op("Add", [xr, xi]), w.real)
            return (op("Add", [conv(xi, -(w.real + w.imag)), c1]),
                    op("Add", [conv(xr, w.imag - w.real), c1]))
        x = op("Concat", [xr, xi], axis=1)
        y = conv(x, np.block([[w.real, -w.imag], [w.imag, w.real]]))
        n = w.shape[0]
        return slc(y, 1, 0, n), slc(y, 1, n, 2 * n)

    def cmul(ar, ai, br, bi):
        return (op("Sub", [op("Mul", [ar, br]), op("Mul", [ai, bi])]),
                op("Add", [op("Mul", [ar, bi]), op("Mul", [ai, br])]))

    def slc(x, axis, a, b):
        i = [const([v], np.int64) for v in (a, b, axis)]
        return op("Slice", [x] + i)

    def shifts(u):  # X[A*k2+k1] -> bins i = 0..Kc-1 X[A*k2+k1+i], stacked along H
        un = op("Concat", [slc(u, 1, 1, B), slc(u, 1, 0, 1)], axis=1)
        ext = op("Concat", [u, slc(un, 3, 0, Kc - 1)], axis=3)     # width A+Kc-1
        return op("Concat", [slc(ext, 3, i, i + A) for i in range(Kc)], axis=2)

    ins = [h.make_tensor_value_info(n, T.FLOAT, s) for n, s in
           [("xr", [1, B, nw, A]), ("xi", [1, B, nw, A]), ("cr", [1, B, 1, A]), ("ci", [1, B, 1, A])]]
    ur, ui = shifts("xr"), shifts("xi")                # [1][k2][(k,w)][k1]
    vr, vi = cmul(ur, ui, "cr", "ci")
    qr, qi = cconv(vr, vi, dft(B, 1, range(B)) * SG)        # [1][p2][(k,w)][k1]
    p2, k1 = np.arange(B)[:, None], np.arange(A)[None, :]
    t2 = np.exp(2j * np.pi * ((p2 * k1) % M) / M)[None, :, None, :]
    sr, si = cmul(qr, qi, const(t2.real), const(t2.imag))
    perm = [0, 3, 2, 1]
    sr, si = op("Transpose", [sr], perm=perm), op("Transpose", [si], perm=perm)   # [1][k1][(k,w)][p2]
    orr, oi = cconv(sr, si, dft(A, 1, range(R)) / 8.0)  # [1][p1][(k,w)][p2]
    P = op("Add", [op("Mul", [orr, orr]), op("Mul", [oi, oi])])
    if nw > 1:  # sum over the windows, H = (k, w)
        P5 = op("Reshape", [P, const([R, Kc, nw, B], np.int64)])
        P = op("ReduceSum", [P5, const([2], np.int64)], keepdims=0)     # [p1][Kc][p2]
        P = op("Reshape", [P, const([1, R, Kc, B], np.int64)])
    nodes[-1].output[0] = "P"
    first = next(i for i, n in enumerate(nodes) if n.output[0] == sr)
    build.tail = [n.output[0] for n in nodes[first:]], sorted({n.input[1] for n in nodes[first:] if n.op_type == "Conv"})
    g = h.make_graph(nodes, "pocket_acq", ins, [h.make_tensor_value_info("P", T.FLOAT, [1, R, Kc, B])], inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def ca_code(prn):
    taps = {1: (2, 6), 2: (3, 7), 3: (4, 8), 4: (5, 9), 5: (1, 9), 6: (2, 10), 7: (1, 8), 8: (2, 9), 9: (3, 10),
            10: (2, 3), 11: (3, 4), 12: (5, 6), 13: (6, 7), 14: (7, 8), 15: (8, 9), 16: (9, 10), 17: (1, 4),
            18: (2, 5), 19: (3, 6), 20: (4, 7), 21: (5, 8), 22: (6, 9), 23: (1, 3), 24: (4, 6), 25: (5, 7),
            26: (6, 8), 27: (7, 9), 28: (8, 10), 29: (1, 6), 30: (2, 7), 31: (3, 8), 32: (4, 9)}[prn]
    g1, g2 = [1] * 10, [1] * 10
    out = []
    for _ in range(1023):
        out.append(1 - 2 * (g1[9] ^ g2[taps[0] - 1] ^ g2[taps[1] - 1]))
        g1 = [g1[2] ^ g1[9]] + g1[:9]
        g2 = [g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]] + g2[:9]
    return np.array(out, dtype=np.float64)


def sig(rng, A, B, Kc, nw, cn0, fs=None):
    """inputs xr, xi, cr, ci (int8 valued floats) of nw consecutive windows, as gen_axcl_acq.py"""
    M, N = A * B, A * B // 2
    fs = fs or N * 1000.0            # 1-ms code period
    prn = int(rng.integers(1, 33))
    L = (nw + 1) * N
    n = np.arange(L)
    code = ca_code(prn)
    rc = code[(np.floor(n / fs * 1.023e6 + rng.uniform(0, 1023)) % 1023).astype(int)]
    amp = np.sqrt(10 ** (cn0 / 10) / fs) if cn0 > 0 else 0.0
    fd = rng.uniform(-0.5, Kc - 0.5) * fs / M
    x = (rng.standard_normal(L) + 1j * rng.standard_normal(L)) / np.sqrt(2) + amp * rc * np.exp(2j * np.pi * fd * n / fs)
    c0 = np.zeros(M)
    c0[:N] = code[np.floor(np.arange(N) / fs * 1.023e6).astype(int)]
    c = np.conj(np.fft.fft(c0))
    c /= np.max(np.abs(c))
    q8 = lambda v, s: np.clip(np.round(v * s), -128, 127).astype(np.float32)
    xs = np.zeros((1, B, nw, A), dtype=np.complex128)
    for w in range(nw):
        xw = x[w * N:w * N + M]
        xw = xw / np.sqrt(np.mean(np.abs(xw) ** 2))
        xs[0, :, w, :] = (np.fft.fft(xw) / np.sqrt(M)).reshape(B, A)
    cs = c.reshape(B, A)[None, :, None, :]
    return {"xr": q8(xs.real, SX), "xi": q8(xs.imag, SX), "cr": q8(cs.real, SC), "ci": q8(cs.imag, SC)}


def reference(q, A, B, Kc, nw):
    M = A * B
    c = (q["cr"] + 1j * q["ci"])[0, :, 0, :].reshape(M)
    P = np.zeros((Kc, M // 2))
    for w in range(nw):
        X = (q["xr"] + 1j * q["xi"])[0, :, w, :].reshape(M)
        for k in range(Kc):
            y = np.fft.ifft(np.roll(X, -k) * c) * np.sqrt(M) / 8 * SG
            P[k] += np.abs(y[: M // 2]) ** 2
    return P


def main():
    out, M, Kc, nw, mode = sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5]
    ncal = int(sys.argv[6]) if len(sys.argv) > 6 else 24
    A, B = factorize(M)
    os.makedirs(out, exist_ok=True)
    name = f"acq_M{M}_K{Kc}_w{nw}_{mode}"
    path = os.path.join(out, name + ".onnx")
    onnx.save(build(A, B, Kc, nw, mode), path)
    json.dump({"version": "0.6.1",     # hybrid model: last IDFT stage and powers in FP16 (as gen_rknn_acq.py)
               "activation_encodings": {t: [{"bitwidth": 16, "dtype": "float"}] for t in build.tail[0]},
               "param_encodings": {t: [{"bitwidth": 16, "dtype": "float"}] for t in build.tail[1]}},
              open(os.path.join(out, name + ".hyb.json"), "w"))
    rng = np.random.default_rng(1)
    s = ort.InferenceSession(path)
    q = sig(rng, A, B, Kc, nw, 50.0)
    P = s.run(None, q)[0]                                         # [1][p1][Kc][p2]
    got = P[0].transpose(1, 0, 2).reshape(Kc, M // 2)
    ref = reference(q, A, B, Kc, nw)
    print(f"{name}: A={A} B={B} NRMSE vs FFT {np.sqrt(np.mean((got - ref) ** 2) / np.mean(ref ** 2)):.2e}, "
          f"peak {np.unravel_index(got.argmax(), got.shape)} {np.unravel_index(ref.argmax(), ref.shape)}")
    cal = os.path.join(out, f"cal_M{M}_K{Kc}_w{nw}")
    if not os.path.isdir(cal):
        os.makedirs(cal)
        lines = []
        for i in range(ncal):
            cn0 = (60.0 if i % 8 == 1 else rng.uniform(30, 60)) if i % 4 else 0.0
            q = sig(rng, A, B, Kc, nw, cn0)
            names = []
            for k, v in q.items():
                f = os.path.join(cal, f"{k}_{i}.raw")
                v.astype(np.float32).tofile(f)
                names.append(f"{k}:={f}")
            lines.append(" ".join(names))
        open(os.path.join(cal, "list.txt"), "w").write("\n".join(lines) + "\n")
    print(name)


if __name__ == "__main__":
    main()
