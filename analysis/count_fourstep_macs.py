# MACs of the four-step-DFT network of PocketSDR-NPU (build() of lib/build/gen_hailo_acq.py) per inference:
#   count_fourstep_macs.py <PocketSDR-NPU/lib/build> A B Kc R
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + '/../../python')
import onnx
from onnx import shape_inference, numpy_helper as nh
import gen_hailo_acq as g
A, B, Kc, R = map(int, sys.argv[2:6])
m = shape_inference.infer_shapes(g.build(A, B, Kc, R))
shapes = {}
for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
    shapes[v.name] = [d.dim_value for d in v.type.tensor_type.shape.dim]
init = {i.name: nh.to_array(i) for i in m.graph.initializer}
tot = 0
for n in m.graph.node:
    if n.op_type == 'Conv':
        w = init[n.input[1]]; o = shapes.get(n.output[0])
        tot += int(np.prod(o)) * int(np.prod(w.shape[1:]))
    elif n.op_type in ('MatMul', 'Gemm'):
        a = shapes.get(n.input[0]); b = shapes.get(n.input[1]) or list(init[n.input[1]].shape)
        tot += int(np.prod(a)) * b[-1]
print('MACs per inference', tot)
