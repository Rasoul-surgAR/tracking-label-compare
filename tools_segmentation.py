"""Segment instruments in one image or a directory using instrumentMask.onnx."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL_PATH = Path(__file__).resolve().with_name("instrumentMask.onnx")
INPUT_SIZE = (512, 512)  # OpenCV order: width, height
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def preprocess(frame):
    """Resize BGR to RGB NCHW float32 with ImageNet normalization.

    Normalization must match the model's training/export pipeline.
    """
    image = cv2.resize(frame, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = (image.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None])


def postprocess(prediction, original_shape, tool_class=0):
    """Return an original-resolution uint8 mask (0 background, 255 tool).

    Assumes NCHW scores; channel 0 matches instruments in the supplied model
    based on visual inspection. Argmax works for
    both logits and probabilities, so softmax is unnecessary.
    """
    if prediction.ndim != 4 or prediction.shape[0] != 1 or prediction.shape[1] <= 1:
        raise ValueError(f"Unexpected output shape: {prediction.shape}")
    if not np.isfinite(prediction).all():
        raise ValueError("Model output contains NaN or infinite values")
    if not 0 <= tool_class < prediction.shape[1]:
        raise ValueError(f"Tool class {tool_class} is outside the output channel range")
    classes = np.argmax(prediction, axis=1)[0]
    mask = (classes == tool_class).astype(np.uint8) * 255
    h, w = original_shape[:2]
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def create_session(model_path, device="auto"):
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    available = ort.get_available_providers()
    if device == "cuda" and "CUDAExecutionProvider" not in available:
        raise ValueError("CUDA provider is unavailable; use --device cpu or install a compatible onnxruntime-gpu")
    providers = ["CPUExecutionProvider"]
    if device != "cpu" and "CUDAExecutionProvider" in available:
        providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(str(model_path), providers=providers)
    if device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA provider failed to initialize; use --device cpu")
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].shape != [1, 3, 512, 512] or inputs[0].type != "tensor(float)":
        raise ValueError("Expected one float32 model input with shape [1, 3, 512, 512]")
    return session


def segment_image(session, frame, tool_class=0):
    prediction = session.run(
        [session.get_outputs()[0].name],
        {session.get_inputs()[0].name: preprocess(frame)},
    )[0]
    return postprocess(prediction, frame.shape, tool_class)


def collect_images(source, recursive=False):
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Input not found: {source}")
    paths = source.rglob("*") if recursive else source.iterdir()
    images = sorted(p for p in paths if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No supported images found in {source}")
    return images


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Image file or directory of images")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--output", type=Path, default=Path("tool_segmentation"))
    parser.add_argument("--recursive", action="store_true", help="Include subdirectories")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tool-class", type=int, default=0, help="Instrument output channel (default: 0 for supplied model)")
    parser.add_argument("--limit", type=int, help="Process only the first N sorted images")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output masks and overlays")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    try:
        source = args.input.resolve()
        output = args.output.resolve()
        # Keep generated images out of subsequent folder runs.
        if source.is_dir() and (output == source or source in output.parents):
            raise ValueError("Output directory must be outside the input directory")
        images = collect_images(source, args.recursive)
        if args.limit is not None:
            images = images[:args.limit]
        jobs = []
        for path in images:
            relative = Path(path.name) if source.is_file() else path.relative_to(source)
            # Retain the extension so foo.jpg and foo.png cannot collide.
            base = output / relative.parent
            mask_path = base / (relative.name + "_mask.png")
            overlay_path = base / (relative.name + "_overlay.png")
            for destination in (mask_path, overlay_path):
                if destination == path:
                    raise ValueError(f"Output would replace input: {path}")
                if destination.exists() and not args.overwrite:
                    raise FileExistsError(f"Output exists: {destination}; use --overwrite to replace it")
            jobs.append((path, mask_path, overlay_path))

        session = create_session(args.model, args.device)
        print("Providers:", session.get_providers())
        for index, (path, mask_path, overlay_path) in enumerate(jobs, 1):
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Cannot decode image: {path}")
            mask = segment_image(session, frame, args.tool_class)
            colored = frame.copy()
            colored[mask > 0] = (0, 255, 0)
            overlay = cv2.addWeighted(frame, 0.6, colored, 0.4, 0)
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            for destination, image in ((mask_path, mask), (overlay_path, overlay)):
                if not cv2.imwrite(str(destination), image):
                    raise OSError(f"Failed to save {destination}")
            print(f"[{index}/{len(jobs)}] {path} -> {mask_path}")
        print(f"Saved {len(jobs)} masks and overlays to {output}")
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
