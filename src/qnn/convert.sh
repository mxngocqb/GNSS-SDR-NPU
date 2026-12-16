#!/usr/bin/env bash
# ONNX graph -> HTP (v73) context binary with the QNN SDK
#   convert.sh <work dir> <model name> <precision: fp16 | a16 | a8> [calibration list]
set -euo pipefail
W=$1; N=$2; P=$3; CAL=${4:-}
: "${QNN_SDK_ROOT:?set QNN_SDK_ROOT to the QNN SDK 2.36 directory}"
export PYTHONPATH=$QNN_SDK_ROOT/lib/python
export LD_LIBRARY_PATH=$QNN_SDK_ROOT/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}
PY=${PY:-python3}
BIN=$QNN_SDK_ROOT/bin/x86_64-linux-clang
cd "$W"
IO=""
case $P in
  fp16)
    $PY $BIN/qairt-converter -i $N.onnx --output_path $N.fp16.dlc --float_bitwidth 16 $IO ;;
  a16|a8)
    $PY $BIN/qairt-converter -i $N.onnx --output_path $N.f32.dlc $IO
    act=${P#a}
    $PY $BIN/qairt-quantizer --input_dlc $N.f32.dlc --output_dlc $N.$P.dlc --input_list $CAL \
      --act_bitwidth $act --weights_bitwidth 8 --use_per_channel_quantization 2>&1 | tail -3 ;;
  h8)
    $PY $BIN/qairt-converter -i $N.onnx --output_path $N.h8f.dlc --quantization_overrides $N.hyb.json $IO
    $PY $BIN/qairt-quantizer --input_dlc $N.h8f.dlc --output_dlc $N.h8.dlc --input_list $CAL \
      --act_bitwidth 8 --weights_bitwidth 8 --use_per_channel_quantization --float_bitwidth 16 2>&1 | tail -3 ;;
esac
cat > htp_$N.$P.json <<J
{"graphs": [{"graph_names": ["${GRAPH:-$(echo $N | tr . _)_$P}"], "vtcm_mb": 8, "O": 3.0, "fp16_relaxed_precision": 1}],
 "devices": [{"soc_model": 43, "dsp_arch": "v73", "cores": [{"core_id": 0, "perf_profile": "burst", "rpc_control_latency": 100}]}]}
J
cat > ext_$N.$P.json <<J
{"backend_extensions": {"shared_library_path": "$QNN_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so", "config_file_path": "$W/htp_$N.$P.json"}}
J
$BIN/qnn-context-binary-generator --backend $QNN_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so \
  --model $QNN_SDK_ROOT/lib/x86_64-linux-clang/libQnnModelDlc.so --dlc_path $N.$P.dlc \
  --binary_file $N.$P --output_dir bin --config_file ext_$N.$P.json 2>&1 | tail -5
ls -la bin/$N.$P*
