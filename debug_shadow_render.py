import argparse
import math
import os
from pathlib import Path
from typing import Optional, Tuple

import imageio.v2 as imageio
import numpy as np
import torch

from arguments import ModelParams, OptimizationParams, PipelineParams, get_combined_args
from gaussian_renderer import render_surfel
from scene import Scene, GaussianModel
from scene.light import EnvShadowMask, inverse_sigmoid


FACE_NAMES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
FACE_TAGS = ["pX", "mX", "pY", "mY", "pZ", "mZ"]


def _resolve_ckpt_path(model_path: Path, ckpt: str) -> Path:
	p = Path(ckpt)
	if p.is_absolute():
		return p
	return model_path / p


def _find_latest_test_ply(model_path: Path) -> Optional[Tuple[Path, int]]:
	cands = sorted(model_path.glob("test_*.ply"))
	if not cands:
		return None
	# test_XXXXXX.ply
	best = cands[-1]
	stem = best.stem
	try:
		it = int(stem.split("_")[-1])
	except Exception:
		it = -1
	return best, it


def _save_shadow_mask_png(path: Path, shadow_mask_1hw: torch.Tensor):
	# shadow_mask returned by render_surfel is (1,H,W)
	x = shadow_mask_1hw.detach().float().clamp(0.0, 1.0).cpu().numpy()
	if x.ndim == 3 and x.shape[0] == 1:
		x = x[0]
	img = (x * 255.0 + 0.5).astype(np.uint8)
	imageio.imwrite(path, img)


def _make_custom_env_shadow_mask(
	res: int,
	white_face: str = "+Z",
	device: str = "cuda",
	eps: float = 1e-4,
) -> EnvShadowMask:
	"""Create EnvShadowMask where sigmoid(base)=1 on one face and ~0 on others."""
	res = int(res)
	eps = float(eps)
	eps = max(1e-8, min(1e-2, eps))

	if white_face not in FACE_NAMES:
		raise ValueError(f"white_face must be one of {FACE_NAMES}, got {white_face}")
	face_idx = FACE_NAMES.index(white_face)

	env = EnvShadowMask(device=device, max_res=res, trainable=False)
	with torch.no_grad():
		target = torch.full((6, res, res, 1), eps, device=device, dtype=torch.float32)
		target[face_idx, :, :, 0] = 1.0 - eps
		env.base.copy_(inverse_sigmoid(target))
	return env


def _save_cubemap_visualization(out_dir: Path, env_shadow_mask: EnvShadowMask, prefix: str):
	def _to_uint8(img: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
		x = (img - vmin) / (vmax - vmin)
		x = np.clip(x, 0.0, 1.0)
		return (x * 255.0 + 0.5).astype(np.uint8)

	def _save_cube_net(
		tiles: dict,
		out_dir: Path,
		prefix: str,
		value_mode: str,
		sep: int = 1,
		sep_color: int | Tuple[int, int, int] = 128,
	) -> Path:
		"""Save a single cube-net image:
		     +Y
		-X, +Z, +X, -Z
		     -Y
		Tiles must be uint8 (H,W) or (H,W,3) and same size.
		"""
		layout = {
			(0, 1): "+Y",
			(1, 0): "-X",
			(1, 1): "+Z",
			(1, 2): "+X",
			(1, 3): "-Z",
			(2, 1): "-Y",
		}

		sample = next(iter(tiles.values()))
		tile_h, tile_w = sample.shape[0], sample.shape[1]
		is_rgb = sample.ndim == 3

		sep = max(0, int(sep))
		H = 3 * tile_h + 2 * sep
		W = 4 * tile_w + 3 * sep
		if not is_rgb:
			canvas = np.full(
				(H, W),
				int(sep_color) if not isinstance(sep_color, tuple) else int(sep_color[0]),
				dtype=np.uint8,
			)
		else:
			fill = (
				np.array(sep_color, dtype=np.uint8)
				if isinstance(sep_color, tuple)
				else np.array([int(sep_color)] * 3, dtype=np.uint8)
			)
			canvas = np.empty((H, W, 3), dtype=np.uint8)
			canvas[...] = fill

		for (r, c), name in layout.items():
			tile = tiles[name]
			y0 = r * (tile_h + sep)
			x0 = c * (tile_w + sep)
			canvas[y0 : y0 + tile_h, x0 : x0 + tile_w, ...] = tile

		out_dir.mkdir(parents=True, exist_ok=True)
		out_path = out_dir / f"{prefix}_{value_mode}_cube_net.png"
		imageio.imwrite(out_path, canvas)
		return out_path

	with torch.no_grad():
		cubemap = torch.sigmoid(env_shadow_mask.base).detach().float().cpu().numpy()  # (6,R,R,1)

	# Only save one combined cube-net image (no per-face PNGs).
	vmin, vmax = 0.0, 1.0
	tiles_by_name = {}
	for s in range(6):
		face = cubemap[s]
		img = _to_uint8(face[..., 0], vmin, vmax)
		tiles_by_name[FACE_NAMES[s]] = img

	sep_color = 128  # visible on both dark and bright
	out_path = _save_cube_net(
		tiles_by_name,
		out_dir=out_dir,
		prefix=prefix,
		value_mode="sigmoid",
		sep=1,
		sep_color=sep_color,
	)
	print(f"Saved cubemap cube-net: {out_path}")


def main():
	parser = argparse.ArgumentParser(description="Debug shadow_render with a custom cubemap env_shadow_mask")

	lp = ModelParams(parser)
	op = OptimizationParams(parser)
	pp = PipelineParams(parser)

	# NOTE: --model_path is already defined by ModelParams(parser).
	# Set a convenient default here so running `python debug_shadow_render.py`
	# works out of the box. Change this default to your target run directory.
	parser.set_defaults(model_path="output/snake/snake-1226_1205_cubemap64")

	parser.add_argument(
		"--checkpoint",
		type=str,
		default="chkpnt10000.pth",
		help="Checkpoint path (absolute or relative to --model_path)",
	)
	parser.add_argument(
		"--mesh_iter",
		type=int,
		default=None,
		help="Iteration id for mesh ply test_XXXXXX.ply (default: try checkpoint iter, else latest)",
	)
	parser.add_argument(
		"--mesh_ply",
		type=str,
		default=None,
		help="Explicit mesh ply path (absolute or relative to --model_path). Overrides --mesh_iter.",
	)
	parser.add_argument("--camera_idx", type=int, default=0, help="Index into train/test camera list")
	parser.add_argument("--use_test", action="store_true", help="Use test cameras instead of train")
	parser.add_argument(
		"--save_dir",
		type=str,
		default=None,
		help="Output directory (default: --model_path/visualize)",
	)
	parser.add_argument("--custom_res", type=int, default=64, help="Resolution R of custom cubemap (6,R,R,1)")
	parser.add_argument("--custom_eps", type=float, default=1e-4, help="Clamp for 0/1 targets")
	parser.add_argument(
		"--white_face",
		type=str,
		default="+X",
		choices=FACE_NAMES,
		help="Which cubemap face should be white (others black)",
	)

	args = get_combined_args(parser)
	# Runtime default: if not specified, save to <model_path>/visualize
	if getattr(args, "save_dir", None) in (None, ""):
		args.save_dir = str(Path(args.model_path) / "visualize")

	# ------------------------------------------------------------------
	# IMPORTANT: get_combined_args() merges cfg_args + cmdline by treating
	# "v != None" as "provided". Many args have non-None defaults (e.g. ""/False),
	# so cfg values can be accidentally overwritten.
	# For this debug script we only need a few dataset fields to be correct.
	# We therefore re-load cfg_args and patch back critical fields when they
	# were not explicitly provided on the command line.
	# ------------------------------------------------------------------
	repo_root = Path(__file__).resolve().parent
	cfg_path = Path(getattr(args, "model_path", "")) / "cfg_args"
	cfg_ns = None
	if cfg_path.exists():
		try:
			from argparse import Namespace

			cfg_ns = eval(cfg_path.read_text(), {"Namespace": Namespace})
		except Exception as e:
			print(f"[debug_shadow_render] WARN: failed to eval cfg_args: {cfg_path} ({e})")

	argv = set(os.sys.argv[1:])
	def _not_provided(*flags: str) -> bool:
		return all(f not in argv for f in flags)

	if cfg_ns is not None:
		# Patch back only what we need for Scene/dataset.
		if _not_provided("--source_path", "-s"):
			cfg_source = getattr(cfg_ns, "source_path", None)
			if (getattr(args, "source_path", None) in (None, "")) and cfg_source:
				setattr(args, "source_path", cfg_source)
		if _not_provided("--images", "-i"):
			cfg_images = getattr(cfg_ns, "images", None)
			if getattr(args, "images", None) in (None, "") and cfg_images:
				setattr(args, "images", cfg_images)
		if _not_provided("--eval"):
			# eval is store_true; default False can wrongly override cfg's True.
			if hasattr(cfg_ns, "eval"):
				setattr(args, "eval", bool(getattr(cfg_ns, "eval")))
		if _not_provided("--white_background"):
			if hasattr(cfg_ns, "white_background"):
				setattr(args, "white_background", bool(getattr(cfg_ns, "white_background")))
		if _not_provided("--resolution"):
			cfg_res = getattr(cfg_ns, "resolution", None)
			if (getattr(args, "resolution", None) in (None, -1)) and (cfg_res is not None):
				setattr(args, "resolution", cfg_res)
		if _not_provided("--sh_degree"):
			cfg_sh = getattr(cfg_ns, "sh_degree", None)
			if (cfg_sh is not None) and (getattr(args, "sh_degree", None) is not None):
				setattr(args, "sh_degree", cfg_sh)

	# Resolve source_path so Scene() can recognize dataset type.
	src = Path(getattr(args, "source_path", ""))
	if str(src) != "":
		# Interpret relative paths w.r.t repo root.
		if not src.is_absolute():
			src = (repo_root / src).resolve()
		# Fix common path prefix mismatch in saved cfg_args.
		if (not src.exists()) and ("/data/origin/" in str(src)):
			src2 = Path(str(src).replace("/data/origin/", "/origin/")).resolve()
			src = src2 if src2.exists() else src
		if (not src.exists()) and ("/data/ref_real/" in str(src)):
			src2 = Path(str(src).replace("/data/ref_real/", "/ref_real/")).resolve()
			src = src2 if src2.exists() else src
		setattr(args, "source_path", str(src))

	if not torch.cuda.is_available():
		raise RuntimeError("CUDA required")

	model_path = Path(args.model_path)
	if not model_path.exists():
		raise FileNotFoundError(f"model_path not found: {model_path}")

	save_dir_arg = getattr(args, "save_dir", None)
	save_dir = Path(save_dir_arg) if save_dir_arg is not None else (model_path / "visualize")
	save_dir.mkdir(parents=True, exist_ok=True)

	# Build dataset/scene/gaussians the same way as training.
	dataset = lp.extract(args)
	pipe = pp.extract(args)
	opt = op.extract(args)

	# Force-enable shadow renderer for this debug render.
	opt.lambda_shadow = float(getattr(opt, "lambda_shadow", 0.0))
	if opt.lambda_shadow <= 0:
		opt.lambda_shadow = 0.1

	# Keep n_samples consistent with training knob.
	if not hasattr(opt, "n_samples_shadow"):
		opt.n_samples_shadow = 128

	# Create gaussians + scene
	gaussians = GaussianModel(dataset.sh_degree)

	# Match train's para init if available.
	try:
		from train import set_gaussian_para

		set_gaussian_para(gaussians, opt, vol=(getattr(opt, "volume_render_until_iter", 0) > getattr(opt, "init_until_iter", 0)))
	except Exception:
		pass

	# Scene() shuffles cameras by default (random.shuffle), which makes camera_idx unstable across runs.
	# For debugging, keep a deterministic camera ordering.
	scene = Scene(dataset, gaussians, shuffle=False)
	gaussians.training_setup(opt)

	# Restore checkpoint (weights)
	ckpt_path = _resolve_ckpt_path(model_path, str(args.checkpoint))
	if not ckpt_path.exists():
		raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
	model_params, ckpt_iter = torch.load(ckpt_path, weights_only=False)
	gaussians.restore(model_params, opt)

	# Build raytracer from mesh ply (same gaussians.update_mesh path as training)
	mesh_ply: Optional[Path]
	mesh_ply_arg = getattr(args, "mesh_ply", None)
	mesh_iter_arg = getattr(args, "mesh_iter", None)
	if mesh_ply_arg is not None:
		mesh_ply = Path(mesh_ply_arg)
		if not mesh_ply.is_absolute():
			mesh_ply = model_path / mesh_ply
		if not mesh_ply.exists():
			raise FileNotFoundError(f"mesh_ply not found: {mesh_ply}")
		import open3d as o3d

		mesh = o3d.io.read_triangle_mesh(str(mesh_ply))
		gaussians.update_mesh(mesh)
		mesh_iter = -1
	else:
		mesh_iter = int(mesh_iter_arg) if mesh_iter_arg is not None else int(ckpt_iter)
		# If that ply doesn't exist, fall back to latest.
		ply_guess = model_path / f"test_{mesh_iter:06d}.ply"
		if not ply_guess.exists():
			latest = _find_latest_test_ply(model_path)
			if latest is None:
				raise FileNotFoundError(
					f"no mesh ply found. tried {ply_guess} and no test_*.ply in {model_path}"
				)
			ply_guess, mesh_iter = latest
		gaussians.load_mesh_from_ply(str(model_path), int(mesh_iter))
		mesh_ply = model_path / f"test_{mesh_iter:06d}.ply"

	if getattr(gaussians, "ray_tracer", None) is None:
		raise RuntimeError("gaussians.ray_tracer is None; mesh/raytracer build failed")

	# Replace env_shadow_mask with our custom cubemap.
	gaussians.env_shadow_mask = _make_custom_env_shadow_mask(
		res=int(args.custom_res),
		white_face=str(getattr(args, "white_face", "+Z")),
		device="cuda",
		eps=float(args.custom_eps),
	)
	white_face = str(getattr(args, "white_face", "+Z"))
	white_tag = FACE_TAGS[FACE_NAMES.index(white_face)]
	prefix = f"debug_shadow_render_{white_tag}white_ckpt{Path(ckpt_path).stem}"
	_save_cubemap_visualization(save_dir, gaussians.env_shadow_mask, prefix=prefix)

	# Select camera
	cams = scene.getTestCameras() if bool(args.use_test) else scene.getTrainCameras()
	if not cams:
		raise RuntimeError("no cameras found")
	cam_idx = int(args.camera_idx)
	cam_idx = max(0, min(cam_idx, len(cams) - 1))
	viewpoint_cam = cams[cam_idx]

	bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
	background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

	# Render once via render_surfel so that it uses the exact same data flow as training:
	# regularizations -> normal_map/surf_depth -> ShadowRenderer.get_single_camera_shadow
	with torch.no_grad():
		results = render_surfel(viewpoint_cam, gaussians, pipe, background, srgb=bool(getattr(opt, "srgb", False)), opt=opt)

	if "shadow_mask" not in results or results["shadow_mask"] is None:
		raise RuntimeError(
			"shadow_mask not produced. Check: opt.lambda_shadow>0 and gaussians.ray_tracer is not None."
		)

	out_path = save_dir / f"{prefix}_cam{cam_idx:03d}_mesh{mesh_iter:06d}_shadow_mask.png"
	_save_shadow_mask_png(out_path, results["shadow_mask"])
	print(f"Saved shadow_mask: {out_path}")
	print(f"Used checkpoint: {ckpt_path} (iter={int(ckpt_iter)})")
	print(f"Used mesh ply: {mesh_ply}")
	print(f"Used camera: {'test' if bool(args.use_test) else 'train'}[{cam_idx}] name={getattr(viewpoint_cam, 'image_name', 'n/a')}")


if __name__ == "__main__":
	main()

