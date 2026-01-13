
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def _load_rgb(path: Path) -> Image.Image:
	img = Image.open(path)
	if img.mode != "RGB":
		img = img.convert("RGB")
	return img


def _add_border(img: Image.Image, border: int = 6, color: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
	return ImageOps.expand(img, border=border, fill=color)


def _overlay_grid(
	img: Image.Image,
	cols: int = 8,
	rows: int = 4,
	line_rgba: tuple[int, int, int, int] = (0, 255, 0, 255),
	center_rgba: tuple[int, int, int, int] = (255, 0, 255, 255),
	line_width: int = 2,
) -> Image.Image:
	"""Overlay a simple wire grid for easier comparison.

	- cols: number of horizontal divisions (vertical lines at k/cols)
	- rows: number of vertical divisions (horizontal lines at k/rows)
	"""
	if cols <= 0 or rows <= 0:
		return img

	base = img.convert("RGBA")
	overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
	draw = ImageDraw.Draw(overlay)
	W, H = base.size

	# Regular grid lines
	for k in range(cols + 1):
		x = int(round(k * (W - 1) / cols))
		draw.line([(x, 0), (x, H - 1)], fill=line_rgba, width=line_width)
	for k in range(rows + 1):
		y = int(round(k * (H - 1) / rows))
		draw.line([(0, y), (W - 1, y)], fill=line_rgba, width=line_width)

	# Emphasize center meridian/equator
	cx = int(round(0.5 * (W - 1)))
	cy = int(round(0.5 * (H - 1)))
	draw.line([(cx, 0), (cx, H - 1)], fill=center_rgba, width=max(2, line_width + 1))
	draw.line([(0, cy), (W - 1, cy)], fill=center_rgba, width=max(2, line_width + 1))

	out = Image.alpha_composite(base, overlay).convert("RGB")
	return out


def main() -> int:
	# Inputs
	top_path = Path("data/blender/bread1/envmap_1k_flip.png")
	bottom_path = Path(
		"output/bread1/bread1-0112_1528_env16/visualize/"
		"debug_env_shadow_mask_chkpnt20000_sigmoid_latlong_envdir2.png"
	)

	# Output
	out_dir = Path("data/blender/bread1")
	out_path = out_dir / "envmap_1k_flip__stack_envShadowMask_latlong_envdir2.png"

	if not top_path.is_file():
		raise FileNotFoundError(f"Top image not found: {top_path}")
	if not bottom_path.is_file():
		raise FileNotFoundError(f"Bottom image not found: {bottom_path}")

	top = _load_rgb(top_path)
	bottom = _load_rgb(bottom_path)

	# Resize bottom to match top resolution (you said scale to the first image).
	if bottom.size != top.size:
		bottom = bottom.resize(top.size, resample=Image.Resampling.BICUBIC)

	# Overlay identical grid lines on both images (after resizing).
	top = _overlay_grid(top)
	bottom = _overlay_grid(bottom)

	# Add border to distinguish the two images.
	border_px = 6
	sep_px = 10
	border_color = (0, 0, 0)
	sep_color = (255, 0, 0)

	top_b = _add_border(top, border=border_px, color=border_color)
	bottom_b = _add_border(bottom, border=border_px, color=border_color)

	W = top_b.size[0]
	H = top_b.size[1] + sep_px + bottom_b.size[1]
	canvas = Image.new("RGB", (W, H), sep_color)
	canvas.paste(top_b, (0, 0))
	canvas.paste(bottom_b, (0, top_b.size[1] + sep_px))

	out_dir.mkdir(parents=True, exist_ok=True)
	canvas.save(out_path)
	print(f"Saved: {out_path}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
