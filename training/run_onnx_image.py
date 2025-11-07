#!/usr/bin/env python3

"""
Run an ONNX image-to-image model (e.g., pix2pix) on a single RGB image.

Example (CPU):
  python run_onnx_image.py -m model.onnx -i input.png -o output.png

Prefer GPU if available:
  python run_onnx_image.py -m model.onnx -i input.png -o output.png --device auto

Explicit CUDA (will fall back to CPU if unavailable):
  python run_onnx_image.py -m model.onnx -i input.png -o output.png --device cuda

If your model expects/returns different ranges:
  # Model expects [-1,1] and returns [-1,1]  (common for pix2pix)
  python run_onnx_image.py -m model.onnx -i input.png -o output.png \
      --input-scale -1..1 --output-scale -1..1

  # Model expects [0,1] and returns [0,1]
  python run_onnx_image.py -m model.onnx -i input.png -o output.png \
      --input-scale 0..1 --output-scale 0..1

Assumptions:
- Input image is already 512x512 RGB, as you specified.
- Script will try to infer NCHW vs NHWC from the ONNX model I/O shapes.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except Exception as e:
    print("Error: onnxruntime is required. Install with `pip install onnxruntime` (CPU) "
          "or `pip install onnxruntime-gpu` (CUDA).")
    raise


def pick_providers(device: str):
    """
    Return a provider list for onnxruntime based on the requested device and availability.
    """
    available = ort.get_available_providers()

    if device == "cpu":
        return ["CPUExecutionProvider"]

    if device == "cuda":
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            print("[WARN] CUDAExecutionProvider not available; using CPU.", file=sys.stderr)
            return ["CPUExecutionProvider"]

    # device == "auto"
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def infer_layout_from_shape(shape) -> str:
    """
    Infer tensor layout string 'NCHW' or 'NHWC' from an ONNX shape.
    Falls back to 'NCHW' if ambiguous.
    """
    # Convert symbolic dims to None/int
    dims = []
    for d in shape:
        if isinstance(d, (int, np.integer)) or d is None:
            dims.append(d)
        else:
            # symbolic dim like 'batch' or 'height'; treat as None
            dims.append(None)

    # Common patterns:
    # [N, 3, H, W] -> NCHW
    # [N, H, W, 3] -> NHWC
    # [3, H, W] or [H, W, 3] (no batch) -> CHW or HWC (we'll still say NCHW/NHWC)
    if len(dims) >= 4:
        if dims[1] == 3:
            return "NCHW"
        if dims[-1] == 3:
            return "NHWC"
    elif len(dims) == 3:
        if dims[0] == 3:
            return "NCHW"
        if dims[-1] == 3:
            return "NHWC"

    # Default assumption for vision models
    return "NCHW"


def load_image_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.float32)  # HWC, 0..255 float32


def scale_to_range(arr: np.ndarray, range_spec: str) -> np.ndarray:
    """
    Convert an image array (float32, HWC, currently 0..255) to the requested range spec.
    range_spec ∈ {"-1..1", "0..1", "0..255"}
    """
    if range_spec == "-1..1":
        return arr / 127.5 - 1.0
    elif range_spec == "0..1":
        return arr / 255.0
    elif range_spec == "0..255":
        return arr  # already 0..255 float32
    else:
        raise ValueError(f"Unsupported input/output scale: {range_spec}")


def scale_from_range_to_uint8(arr: np.ndarray, range_spec: str, auto: bool = False) -> np.ndarray:
    """
    Convert a model output array from a known range to uint8 [0,255].
    If auto=True, we attempt to detect the scale based on min/max.
    """
    x = arr.astype(np.float32)

    if auto:
        mn, mx = float(x.min()), float(x.max())
        # Heuristic thresholds
        if mn >= -1.05 and mx <= 1.05:
            range_spec = "-1..1"
        elif mn >= 0.0 and mx <= 1.0:
            range_spec = "0..1"
        else:
            range_spec = "0..255"

    if range_spec == "-1..1":
        x = (x + 1.0) * 127.5
    elif range_spec == "0..1":
        x = x * 255.0
    elif range_spec == "0..255":
        pass
    else:
        raise ValueError(f"Unsupported output scale: {range_spec}")

    x = np.clip(x, 0.0, 255.0)
    return x.astype(np.uint8)


def ensure_batch_and_layout(x_hwc: np.ndarray, layout: str) -> np.ndarray:
    """
    Convert HWC -> (N, C, H, W) or (N, H, W, C) depending on 'layout',
    and add batch dimension.
    """
    if layout == "NCHW":
        x = np.transpose(x_hwc, (2, 0, 1))  # CHW
        x = x[np.newaxis, ...]  # NCHW
    elif layout == "NHWC":
        x = x_hwc[np.newaxis, ...]  # NHWC
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    return x.astype(np.float32)


def to_hwc_from_layout(y: np.ndarray, layout: str) -> np.ndarray:
    """
    Convert output tensor (possibly with batch) back to HWC.
    """
    # Squeeze batch if present
    if y.ndim == 4 and (y.shape[0] == 1 or y.shape[0] is None):
        y = np.squeeze(y, axis=0)

    if y.ndim == 3:
        if layout == "NCHW":
            # CHW -> HWC
            y = np.transpose(y, (1, 2, 0))
        elif layout == "NHWC":
            # already HWC
            pass
        else:
            raise ValueError(f"Unsupported layout: {layout}")
        return y
    elif y.ndim == 2:
        # Single-channel 2D; expand channel
        return y[..., None]
    else:
        raise ValueError(f"Unexpected output shape for image: {y.shape}")


def main():
    parser = argparse.ArgumentParser(description="Run an ONNX image-to-image model on a single 512x512 RGB image.")
    parser.add_argument("-m", "--model", required=True, type=Path, help="Path to ONNX model file.")
    parser.add_argument("-i", "--input", required=True, type=Path, help="Path to input image (RGB, 512x512).")
    parser.add_argument("-o", "--output", required=True, type=Path, help="Path to save the output image.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Execution device preference.")
    parser.add_argument("--input-scale", choices=["-1..1", "0..1", "0..255"], default="-1..1",
                        help="How to scale the input tensor expected by the model.")
    parser.add_argument("--output-scale", choices=["-1..1", "0..1", "0..255", "auto"], default="-1..1",
                        help="How to interpret the model output values before saving to image.")
    parser.add_argument("--verbose", action="store_true", help="Print model I/O shapes and chosen layouts.")
    args = parser.parse_args()

    if not args.model.exists():
        print(f"Model not found: {args.model}", file=sys.stderr)
        sys.exit(1)
    if not args.input.exists():
        print(f"Input image not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    providers = pick_providers(args.device)

    # Create session
    sess = ort.InferenceSession(str(args.model), providers=providers)

    # Pick first input/output
    input_meta = sess.get_inputs()[0]
    output_meta = sess.get_outputs()[0]
    input_name = input_meta.name
    output_name = output_meta.name

    in_layout = infer_layout_from_shape(input_meta.shape)
    out_layout = infer_layout_from_shape(output_meta.shape)

    if args.verbose:
        print(f"Providers: {providers}")
        print(f"Input:  name={input_name}, shape={input_meta.shape}, inferred_layout={in_layout}")
        print(f"Output: name={output_name}, shape={output_meta.shape}, inferred_layout={out_layout}")

    # Load & scale image
    x_hwc_255 = load_image_rgb(args.input)  # float32 0..255
    x_scaled = scale_to_range(x_hwc_255, args.input_scale)
    x_batch = ensure_batch_and_layout(x_scaled, in_layout)

    # Inference
    outputs = sess.run([output_name], {input_name: x_batch})
    y = outputs[0]  # numpy array

    # Back to HWC
    y_hwc = to_hwc_from_layout(y, out_layout)

    # If single-channel, repeat to 3 channels for saving nicely
    if y_hwc.ndim == 3 and y_hwc.shape[-1] == 1:
        y_hwc = np.repeat(y_hwc, 3, axis=-1)

    # Scale to uint8 image
    auto = (args.output_scale == "auto")
    y_uint8 = scale_from_range_to_uint8(y_hwc, args.output_scale, auto=auto)

    # Save
    out_img = Image.fromarray(y_uint8)
    out_img.save(args.output)
    if args.verbose:
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
