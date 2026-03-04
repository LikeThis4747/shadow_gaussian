from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
from PIL import Image


def _iter_images(input_dir: Path) -> Iterable[Path]:
	exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
	for p in sorted(input_dir.iterdir()):
		if p.is_file() and p.suffix.lower() in exts:
			yield p


def _ensure_dir(p: Path) -> None:
	p.mkdir(parents=True, exist_ok=True)


def _rembg_foreground_mask(img_rgb: Image.Image, session, remove_fn) -> np.ndarray:
	"""Return a float mask in [0,1] (H,W), where 1 means foreground/object."""
	# rembg.remove expects encoded image bytes (e.g. PNG/JPEG), not raw RGB bytes.
	bio = io.BytesIO()
	img_rgb.convert("RGB").save(bio, format="PNG")
	in_bytes = bio.getvalue()

	out_bytes = remove_fn(in_bytes, session=session, only_mask=True)
	mask_img = Image.open(io.BytesIO(out_bytes)).convert("L")
	return np.asarray(mask_img, dtype=np.float32) / 255.0


def _simple_refine(mask01: np.ndarray, erode: int = 0, dilate: int = 0, blur: int = 0) -> np.ndarray:
	"""Optional morphological cleanup; returns mask in [0,1]."""
	if erode <= 0 and dilate <= 0 and blur <= 0:
		return mask01

	try:
		import cv2
	except Exception as e:  # pragma: no cover
		raise RuntimeError(
			"For erode/dilate/blur, install opencv-python: pip install opencv-python"
		) from e

	m = (mask01 * 255.0).astype(np.uint8)
	if blur > 0:
		k = max(1, int(blur) | 1)
		m = cv2.GaussianBlur(m, (k, k), 0)
	if erode > 0:
		k = max(1, int(erode) | 1)
		kernel = np.ones((k, k), np.uint8)
		m = cv2.erode(m, kernel, iterations=1)
	if dilate > 0:
		k = max(1, int(dilate) | 1)
		kernel = np.ones((k, k), np.uint8)
		m = cv2.dilate(m, kernel, iterations=1)
	return m.astype(np.float32) / 255.0


def _binary_object_black_background_white(mask01: np.ndarray, thr: float = 0.5) -> Image.Image:
	"""Object/foreground -> 0 (black), background -> 255 (white)."""
	fg = mask01 >= float(thr)
	out = np.where(fg, 0, 255).astype(np.uint8)
	return Image.fromarray(out, mode="L")


def run(
	input_dir: Path,
	output_dir: Path,
	model: str = "u2net",
	thr: float = 0.5,
	erode: int = 0,
	dilate: int = 0,
	blur: int = 0,
) -> Tuple[int, int]:
	_ensure_dir(output_dir)
	paths = list(_iter_images(input_dir))
	if not paths:
		raise FileNotFoundError(f"No images found in: {input_dir}")

	try:
		from rembg import new_session, remove
	except Exception as e:  # pragma: no cover
		raise RuntimeError(
			"Missing dependency 'rembg'. Install with: pip install rembg"
		) from e

	session = new_session(model)

	ok = 0
	failed = 0
	for img_path in paths:
		try:
			img = Image.open(img_path).convert("RGB")
			mask01 = _rembg_foreground_mask(img, session=session, remove_fn=remove)
			mask01 = _simple_refine(mask01, erode=erode, dilate=dilate, blur=blur)
			out_img = _binary_object_black_background_white(mask01, thr=thr)
			out_path = output_dir / f"{img_path.stem}.png"
			out_img.save(out_path)
			ok += 1
		except Exception as e:
			print(f"[WARN] Failed on {img_path.name}: {e}")
			failed += 1
	return ok, failed


def main() -> None:
	parser = argparse.ArgumentParser(description="Extract object mask (object=black, others=white) using rembg")
	parser.add_argument(
		"--input_dir",
		type=Path,
		default=Path("data/blender/bread1/shadow_free"),
		help="Input images directory",
	)
	parser.add_argument(
		"--output_dir",
		type=Path,
		default=Path("data/blender/bread1/edge"),
		help="Output directory for binary masks",
	)
	parser.add_argument(
		"--model",
		type=str,
		default="u2net",
		help="rembg model name (e.g. u2net, u2netp, u2net_human_seg)",
	)
	parser.add_argument("--thr", type=float, default=0.5, help="Foreground threshold in [0,1]")
	parser.add_argument("--erode", type=int, default=0, help="Optional morphology erode kernel size (odd int)")
	parser.add_argument("--dilate", type=int, default=0, help="Optional morphology dilate kernel size (odd int)")
	parser.add_argument("--blur", type=int, default=0, help="Optional gaussian blur kernel size (odd int)")
	args = parser.parse_args()

	ok, failed = run(
		input_dir=args.input_dir,
		output_dir=args.output_dir,
		model=args.model,
		thr=args.thr,
		erode=args.erode,
		dilate=args.dilate,
		blur=args.blur,
	)
	print(f"Done. ok={ok}, failed={failed}, out={args.output_dir}")


if __name__ == "__main__":
	main()

