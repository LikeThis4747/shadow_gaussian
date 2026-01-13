
import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def _read_exr(path: Path) -> np.ndarray:
	"""Read an EXR into a float32 numpy array (H,W,C) or (H,W).

	Tries imageio first (commonly available in this repo), then OpenEXR, then OpenCV.
	"""
	# 1) imageio
	try:
		import imageio.v2 as imageio

		img = imageio.imread(path)
		arr = np.asarray(img)
		if arr.dtype != np.float32:
			arr = arr.astype(np.float32)
		return arr
	except Exception:
		pass

	# 2) OpenEXR (if installed)
	try:
		import OpenEXR  # type: ignore
		import Imath  # type: ignore

		exr = OpenEXR.InputFile(str(path))
		header = exr.header()
		dw = header["dataWindow"]
		width = int(dw.max.x - dw.min.x + 1)
		height = int(dw.max.y - dw.min.y + 1)

		channels = list(header["channels"].keys())
		# Prefer RGB(A) order if present
		preferred = [c for c in ("R", "G", "B", "A") if c in channels]
		if preferred:
			channels = preferred

		pt = Imath.PixelType(Imath.PixelType.FLOAT)
		ch_data = [np.frombuffer(exr.channel(c, pt), dtype=np.float32) for c in channels]
		ch_data = [c.reshape(height, width) for c in ch_data]

		if len(ch_data) == 1:
			return ch_data[0]
		return np.stack(ch_data, axis=-1)
	except Exception:
		pass

	# 3) OpenCV (if built with OpenEXR support)
	try:
		import cv2  # type: ignore

		img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
		if img is None:
			raise RuntimeError("cv2.imread returned None")
		# OpenCV returns BGR(A); convert to RGB(A)
		if img.ndim == 3 and img.shape[2] in (3, 4):
			img = img[:, :, ::-1]
		arr = np.asarray(img)
		if arr.dtype != np.float32:
			arr = arr.astype(np.float32)
		return arr
	except Exception as e:
		raise RuntimeError(
			f"Failed to read EXR: {path}. Tried imageio, OpenEXR, cv2. Last error: {e}"
		)


def _to_uint8_clamped(arr: np.ndarray, clip_max: float = 1.0) -> np.ndarray:
	"""Clamp to [0, clip_max] then map to [0,255] uint8."""
	x = np.asarray(arr, dtype=np.float32)
	x = np.nan_to_num(x, nan=0.0, posinf=clip_max, neginf=0.0)
	x = np.clip(x, 0.0, float(clip_max))
	if clip_max != 1.0:
		x = x / float(clip_max)
	x = np.clip(x, 0.0, 1.0)
	return (x * 255.0 + 0.5).astype(np.uint8)


def convert_exr_to_png(in_path: Path, out_path: Path, clip_max: float = 1.0) -> Tuple[Path, Tuple[int, ...]]:
	"""Convert one EXR file to PNG, clamping values >clip_max to clip_max."""
	in_path = Path(in_path)
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	arr = _read_exr(in_path)
	# If has alpha, keep RGB only (envmaps typically RGB)
	if arr.ndim == 3 and arr.shape[-1] >= 3:
		arr = arr[..., :3]
	img_u8 = _to_uint8_clamped(arr, clip_max=clip_max)

	try:
		import imageio.v2 as imageio
	except Exception as e:
		raise RuntimeError(f"imageio is required to write PNG, but import failed: {e}")
	imageio.imwrite(out_path, img_u8)
	return out_path, tuple(img_u8.shape)


def _iter_exr_files(path: Path) -> list[Path]:
	path = Path(path)
	if path.is_file():
		return [path]
	if not path.is_dir():
		return []
	return sorted([p for p in path.rglob("*.exr") if p.is_file()])


def main(argv: Optional[list[str]] = None) -> int:
	parser = argparse.ArgumentParser(description="Convert EXR environment maps to PNG with hard clamp.")
	parser.add_argument(
		"input",
		nargs="?",
		type=str,
		default="data/blender/bread1/envmap_1k.exr",
		help="Input .exr file or a directory containing .exr files (default: data/blender/bread1/envmap_1k.exr)",
	)
	parser.add_argument(
		"--output",
		"-o",
		type=str,
		default=None,
		help="Output .png path (when input is file) or output directory (when input is directory). Default: next to input.",
	)
	parser.add_argument(
		"--clip_max",
		type=float,
		default=1.0,
		help="Clamp values > clip_max to clip_max before mapping to 8-bit (default: 1.0)",
	)
	args = parser.parse_args(argv)

	in_path = Path(args.input)
	exr_files = _iter_exr_files(in_path)
	if not exr_files:
		raise FileNotFoundError(f"No .exr files found at: {in_path}")

	out_arg = Path(args.output) if args.output is not None else None

	if in_path.is_file():
		out_path = out_arg if out_arg is not None else in_path.with_suffix(".png")
		out_path, shape = convert_exr_to_png(in_path, out_path, clip_max=float(args.clip_max))
		print(f"[exr_to_png] {in_path} -> {out_path}  shape={shape}")
		return 0

	# Directory batch
	out_dir = out_arg if out_arg is not None else in_path
	out_dir.mkdir(parents=True, exist_ok=True)

	for p in exr_files:
		rel = p.relative_to(in_path)
		out_path = (out_dir / rel).with_suffix(".png")
		out_path, shape = convert_exr_to_png(p, out_path, clip_max=float(args.clip_max))
		print(f"[exr_to_png] {p} -> {out_path}  shape={shape}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

