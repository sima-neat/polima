# Sourced by quantize.sh / compile.sh: for graph $g set n (graph name), onnx, ref (reference .sima.json or none),
# ONNX_OUT (output tensor names). $g: vl_prep | dit_XX_YY (core shard) | dit_XX_YY_text | dit_XX_YY_image
case "$g" in
  vl_prep|dit_*_text|dit_*_image) n=$g; ref=none ;;
  dit_??_??) n=${g}_core; ref=$GROOT_GRAPHS/$n.sima.json; [ -f "$ref" ] || ref=$GROOT_WORK/ref/$n.sima.json ;;
  *) echo "unknown graph $g" >&2; return 1 ;;
esac
onnx=$GROOT_GRAPHS/$n.onnx
# SMOOTH_DIR: SmoothQuant-modified VL-prep / K/V ONNX (smooth_kv.py)
if [ -n "${SMOOTH_DIR:-}" ] && [ -f "$SMOOTH_DIR/$n.onnx" ]; then onnx=$SMOOTH_DIR/$n.onnx; fi
case "$g" in
  *_text) ONNX_OUT=/blocks.0/attn/k/Conv_output_0,/blocks.0/attn/v/Conv_output_0 ;;
  *_image) ONNX_OUT=/blocks.2/attn/k/Conv_output_0,/blocks.2/attn/v/Conv_output_0 ;;
  vl_prep) ONNX_OUT=features ;;
  *) ONNX_OUT=output ;;
esac
export SHARD_ONNX=$onnx ONNX_OUT
