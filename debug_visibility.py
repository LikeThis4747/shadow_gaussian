import argparse
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from arguments import ModelParams, OptimizationParams, PipelineParams, get_combined_args
from gaussian_renderer import render_surfel
from scene import Scene, GaussianModel
from scene.light import EnvShadowMask, inverse_sigmoid
from shadow_renderer import ShadowRenderer, sample_hemisphere_directions, sample_sphere_directions
from utils.refl_utils import sample_camera_rays_unnormalize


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
	best = cands[-1]
	stem = best.stem
	try:
		it = int(stem.split("_")[-1])
	except Exception:
		it = -1
	return best, it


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


def _compute_visibility_for_pixel(
	pc: GaussianModel,
	HWK,
	R,
	T,
	surf_depth_1hw: torch.Tensor,
	normal_map_hw3: torch.Tensor,
	render_alpha_hw1: torch.Tensor,
	px: int,
	py: int,
	n_samples: int = 128,
):
	"""Replicate ShadowRenderer.get_single_camera_shadow() visibility path for one pixel.

	Returns:
		origin_world: (3,) float64
		normal_world: (3,) float64
		rays_d: (S,3) float64
		visible: (S,) bool
		depth: (S,) float64 (raytracer depth)
	"""
	H, W, _K = HWK
	if not (0 <= px < int(W) and 0 <= py < int(H)):
		raise ValueError(f"pixel out of bounds: (px,py)=({px},{py}) but (W,H)=({W},{H})")

	# Must match get_single_camera_shadow exactly
	rays_cam, rays_o = sample_camera_rays_unnormalize(HWK, R, T)  # rays_cam: (H,W,3), rays_o: (3,)
	mask_hw = (render_alpha_hw1 > 0)[..., 0]  # (H,W)
	if not bool(mask_hw[py, px].item()):
		raise RuntimeError(f"chosen pixel is invalid (alpha<=0) at (px,py)=({px},{py})")

	# intersections = rays_o + surf_depth.permute(1,2,0) * rays_cam
	surf_depth_hw1 = surf_depth_1hw.permute(1, 2, 0)  # (H,W,1)
	intersections = rays_o + surf_depth_hw1 * rays_cam  # (H,W,3)
	origin = intersections[py, px]  # (3,)

	# Use the same hemisphere sampler as shadow_renderer
	# rays_samples = sample_hemisphere_directions(normal_map_hw3, int(n_samples), min_elevation_deg=5.0)  # (S,H,W,3)
	rays_samples = sample_sphere_directions(normal_map_hw3, int(n_samples), min_elevation_deg=5.0)  # (S,H,W,3)
	rays_d = rays_samples[:, py, px, :]  # (S,3)

	# Trace
	rays_o_masked = origin[None, :].expand(rays_d.shape[0], -1)
	positions, face_normals, depth = pc.ray_tracer.trace(rays_o_masked, rays_d)

	# visibility path in get_single_camera_shadow:
	# vis_masked = (depth >= 10)
	visible = (depth >= 10)

	origin_np = origin.detach().double().cpu().numpy()
	normal_np = normal_map_hw3[py, px].detach().double().cpu().numpy()
	n = float(np.linalg.norm(normal_np))
	if n > 0:
		normal_np = normal_np / n
	rays_np = rays_d.detach().double().cpu().numpy()
	visible_np = visible.detach().cpu().numpy().astype(bool)
	depth_np = depth.detach().double().cpu().numpy()
	return origin_np, normal_np, rays_np, visible_np, depth_np


def _build_lineset(
	origin: np.ndarray,
	dirs: np.ndarray,
	visible: np.ndarray,
	depth: np.ndarray,
	ray_length: float,
):
	import open3d as o3d

	origin = origin.astype(np.float64)
	dirs = dirs.astype(np.float64)
	visible = visible.astype(bool)
	depth = depth.astype(np.float64)

	points = []
	lines = []
	colors = []

	for i, d in enumerate(dirs):
		p0 = origin
		if visible[i]:
			p1 = origin + d * float(ray_length)
			c = (0.0, 1.0, 0.0)  # green
		else:
			# For blocked rays, draw to the hit distance (clamped).
			d = float(depth[i])
			if not np.isfinite(d) or d <= 0:
				d = 0.0
			p1 = origin + d * dirs[i]
			# Clamp extremely long segments just in case.
			max_len = float(ray_length)
			if np.linalg.norm(p1 - origin) > max_len:
				p1 = origin + dirs[i] * max_len
			c = (1.0, 0.0, 0.0)  # red

		idx0 = len(points)
		points.append(p0)
		points.append(p1)
		lines.append([idx0, idx0 + 1])
		colors.append(c)

	ls = o3d.geometry.LineSet(
		points=o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64)),
		lines=o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32)),
	)
	ls.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
	return ls


def _rotation_from_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
	"""Return 3x3 rotation matrix that rotates unit vector a to unit vector b."""
	a = a.astype(np.float64)
	b = b.astype(np.float64)
	a = a / (np.linalg.norm(a) + 1e-12)
	b = b / (np.linalg.norm(b) + 1e-12)

	v = np.cross(a, b)
	c = float(np.dot(a, b))
	s = float(np.linalg.norm(v))

	if s < 1e-8:
		# Parallel or anti-parallel
		if c > 0:
			return np.eye(3, dtype=np.float64)
		# 180 deg rotation around any axis orthogonal to a
		axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
		if abs(float(np.dot(axis, a))) > 0.9:
			axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
		axis = axis - a * float(np.dot(axis, a))
		axis = axis / (np.linalg.norm(axis) + 1e-12)
		K = np.array(
			[
				[0.0, -axis[2], axis[1]],
				[axis[2], 0.0, -axis[0]],
				[-axis[1], axis[0], 0.0],
			],
			dtype=np.float64,
		)
		return np.eye(3, dtype=np.float64) + 2.0 * (K @ K)

	K = np.array(
		[
			[0.0, -v[2], v[1]],
			[v[2], 0.0, -v[0]],
			[-v[1], v[0], 0.0],
		],
		dtype=np.float64,
	)
	R = np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / (s * s))
	return R


def _build_normal_arrow(origin: np.ndarray, normal: np.ndarray, length: float):
	"""Draw normal as a thick yellow arrow."""
	import open3d as o3d

	origin = origin.astype(np.float64)
	normal = normal.astype(np.float64)
	n = float(np.linalg.norm(normal))
	if n <= 1e-12:
		normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
	else:
		normal = normal / n

	length = float(length)
	# Make it visually thick (relative to length)
	cyl_h = length * 0.75
	cone_h = length * 0.25
	cyl_r = max(1e-6, length * 0.02)
	cone_r = max(1e-6, length * 0.04)
	arrow = o3d.geometry.TriangleMesh.create_arrow(
		cylinder_radius=cyl_r,
		cone_radius=cone_r,
		cylinder_height=cyl_h,
		cone_height=cone_h,
	)
	arrow.paint_uniform_color([1.0, 1.0, 0.0])  # yellow

	# create_arrow points along +Z by default
	R = _rotation_from_a_to_b(np.array([0.0, 0.0, 1.0], dtype=np.float64), normal)
	arrow.rotate(R, center=(0.0, 0.0, 0.0))
	arrow.translate(origin)
	return arrow


def main():
	parser = argparse.ArgumentParser(description="Debug per-sample visibility for one pixel in get_single_camera_shadow")

	lp = ModelParams(parser)
	op = OptimizationParams(parser)
	pp = PipelineParams(parser)

	# NOTE: --model_path is already defined by ModelParams(parser).
	# parser.set_defaults(model_path="output/snake/snake-1226_1205_cubemap64")
	parser.set_defaults(model_path="output/snake/snake-0105_1453_sphere16")

	parser.add_argument("--checkpoint", type=str, default="chkpnt10000.pth")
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
		"--pixel",
		type=int,
		nargs=2,
		default=[-1, -1],
		# default=[200, 200],
		help="Pixel (x y) in image coords. Default (-1 -1) uses image center.",
	)
	parser.add_argument("--n_samples", type=int, default=128, help="Number of hemisphere samples (default 128)")
	parser.add_argument(
		"--ray_length",
		type=float,
		default=None,
		help="Ray draw length in world units (default: mesh AABB diagonal * 0.5)",
	)
	parser.add_argument(
		"--normal_length",
		type=float,
		default=None,
		help="Normal draw length in world units (default: ray_length * 0.2)",
	)
	parser.add_argument(
		"--white_face",
		type=str,
		default=None,
		choices=FACE_NAMES,
		help="Optional: replace env_shadow_mask with a single white face (others black).",
	)
	parser.add_argument(
		"--normal_source",
		type=str,
		default="rend_normal",
		# default="surf_normal",
		choices=["rend_normal", "surf_normal"],
		help="Which normal buffer to use for hemisphere sampling: rend_normal (from raster normal) or surf_normal (from depth).",
	)
	parser.add_argument("--custom_res", type=int, default=64, help="Resolution if --white_face is used")
	parser.add_argument("--custom_eps", type=float, default=1e-4, help="Clamp for 0/1 targets if --white_face is used")

	args = get_combined_args(parser)

	# Patch back critical cfg fields like debug_shadow_render.py (avoid cfg overwritten by non-None defaults)
	repo_root = Path(__file__).resolve().parent
	cfg_path = Path(getattr(args, "model_path", "")) / "cfg_args"
	cfg_ns = None
	if cfg_path.exists():
		try:
			from argparse import Namespace

			cfg_ns = eval(cfg_path.read_text(), {"Namespace": Namespace})
		except Exception as e:
			print(f"[debug_visibility] WARN: failed to eval cfg_args: {cfg_path} ({e})")

	argv = set(os.sys.argv[1:])

	def _not_provided(*flags: str) -> bool:
		return all(f not in argv for f in flags)

	if cfg_ns is not None:
		if _not_provided("--source_path", "-s"):
			cfg_source = getattr(cfg_ns, "source_path", None)
			if (getattr(args, "source_path", None) in (None, "")) and cfg_source:
				setattr(args, "source_path", cfg_source)
		if _not_provided("--images", "-i"):
			cfg_images = getattr(cfg_ns, "images", None)
			if getattr(args, "images", None) in (None, "") and cfg_images:
				setattr(args, "images", cfg_images)
		if _not_provided("--eval") and hasattr(cfg_ns, "eval"):
			setattr(args, "eval", bool(getattr(cfg_ns, "eval")))
		if _not_provided("--white_background") and hasattr(cfg_ns, "white_background"):
			setattr(args, "white_background", bool(getattr(cfg_ns, "white_background")))
		if _not_provided("--resolution"):
			cfg_res = getattr(cfg_ns, "resolution", None)
			if (getattr(args, "resolution", None) in (None, -1)) and (cfg_res is not None):
				setattr(args, "resolution", cfg_res)
		if _not_provided("--sh_degree"):
			cfg_sh = getattr(cfg_ns, "sh_degree", None)
			if (cfg_sh is not None) and (getattr(args, "sh_degree", None) is not None):
				setattr(args, "sh_degree", cfg_sh)

	# Resolve source_path so Scene() recognizes dataset type
	src = Path(getattr(args, "source_path", ""))
	if str(src) != "":
		if not src.is_absolute():
			src = (repo_root / src).resolve()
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

	# Build dataset/scene/gaussians like training
	dataset = lp.extract(args)
	pipe = pp.extract(args)
	opt = op.extract(args)

	# Shadow renderer must be enabled for render_surfel to produce shadow-related buffers consistently
	opt.lambda_shadow = float(getattr(opt, "lambda_shadow", 0.0))
	if opt.lambda_shadow <= 0:
		opt.lambda_shadow = 0.1
	n_samples = int(getattr(args, "n_samples", 128))
	if not hasattr(opt, "n_samples_shadow"):
		opt.n_samples_shadow = n_samples

	gaussians = GaussianModel(dataset.sh_degree)
	try:
		from train import set_gaussian_para

		set_gaussian_para(
			gaussians,
			opt,
			vol=(getattr(opt, "volume_render_until_iter", 0) > getattr(opt, "init_until_iter", 0)),
		)
	except Exception:
		pass

	# Deterministic camera ordering (Scene shuffles by default)
	scene = Scene(dataset, gaussians, shuffle=False)
	gaussians.training_setup(opt)

	# Restore checkpoint
	ckpt_path = _resolve_ckpt_path(model_path, str(args.checkpoint))
	if not ckpt_path.exists():
		raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
	model_params, ckpt_iter = torch.load(ckpt_path, weights_only=False)
	gaussians.restore(model_params, opt)

	# Build raytracer from mesh ply
	mesh_ply: Optional[Path]
	mesh_iter: int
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
		ply_guess = model_path / f"test_{mesh_iter:06d}.ply"
		if not ply_guess.exists():
			latest = _find_latest_test_ply(model_path)
			if latest is None:
				raise FileNotFoundError(f"no mesh ply found under {model_path}")
			ply_guess, mesh_iter = latest
		gaussians.load_mesh_from_ply(str(model_path), int(mesh_iter))
		mesh_ply = model_path / f"test_{mesh_iter:06d}.ply"

	if getattr(gaussians, "ray_tracer", None) is None:
		raise RuntimeError("gaussians.ray_tracer is None; mesh/raytracer build failed")

	# Optional: replace env_shadow_mask with a controlled cubemap (does not affect visibility, but keeps parity with debug_shadow_render)
	if getattr(args, "white_face", None):
		gaussians.env_shadow_mask = _make_custom_env_shadow_mask(
			res=int(args.custom_res),
			white_face=str(args.white_face),
			device="cuda",
			eps=float(args.custom_eps),
		)

	# Select camera
	cams = scene.getTestCameras() if bool(args.use_test) else scene.getTrainCameras()
	if not cams:
		raise RuntimeError("no cameras found")
	cam_idx = int(args.camera_idx)
	cam_idx = max(0, min(cam_idx, len(cams) - 1))
	viewpoint_cam = cams[cam_idx]

	bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
	background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

	# Render once to get surf_depth/normal/alpha buffers
	with torch.no_grad():
		rets = render_surfel(
			viewpoint_cam,
			gaussians,
			pipe,
			background,
			srgb=bool(getattr(opt, "srgb", False)),
			opt=opt,
		)

	if "surf_depth" not in rets or "surf_normal" not in rets or "rend_normal" not in rets or "rend_alpha" not in rets:
		raise RuntimeError("render_surfel did not return required buffers (surf_depth/surf_normal/rend_normal/rend_alpha)")

	surf_depth_1hw = rets["surf_depth"]
	render_alpha_hw1 = rets["rend_alpha"].permute(1, 2, 0)

	normal_source = str(getattr(args, "normal_source", "rend_normal"))
	normal_3hw = rets[normal_source]
	# get_single_camera_shadow expects normal_map in (H,W,3)
	normal_map_hw3 = normal_3hw.permute(1, 2, 0)

	H = int(viewpoint_cam.image_height)
	W = int(viewpoint_cam.image_width)
	pixel = getattr(args, "pixel", [-1, -1])
	px, py = int(pixel[0]), int(pixel[1])
	if px < 0 or py < 0:
		px = W // 2
		py = H // 2

	# Call the original function once (as requested) to ensure the pipeline is exercised.
	# Note: it does not return per-sample visibility, so we replicate the visibility computation below.
	env_map = getattr(gaussians, "env_shadow_mask", None)
	if env_map is None:
		# Fallback: constant 0.5 env
		env_map = EnvShadowMask(device="cuda", max_res=16, trainable=False)
	with torch.no_grad():
		_ = ShadowRenderer.get_single_camera_shadow(
			pc=gaussians,
			env_map=env_map,
			HWK=viewpoint_cam.HWK,
			R=viewpoint_cam.R,
			T=viewpoint_cam.T,
			surf_depth=surf_depth_1hw,
			normal_map=normal_map_hw3,
			render_alpha=render_alpha_hw1,
			n_samples=n_samples,
		)

	# Compute the same visibility for the chosen pixel
	origin, normal, rays_d, visible, depth = _compute_visibility_for_pixel(
		pc=gaussians,
		HWK=viewpoint_cam.HWK,
		R=viewpoint_cam.R,
		T=viewpoint_cam.T,
		surf_depth_1hw=surf_depth_1hw,
		normal_map_hw3=normal_map_hw3,
		render_alpha_hw1=render_alpha_hw1,
		px=px,
		py=py,
		n_samples=n_samples,
	)

	# Compute default draw scales from mesh AABB
	import open3d as o3d

	mesh = o3d.io.read_triangle_mesh(str(mesh_ply))
	mesh.compute_vertex_normals()
	aabb = mesh.get_axis_aligned_bounding_box()
	diag = float(np.linalg.norm(aabb.get_extent()))
	ray_length_arg = getattr(args, "ray_length", None)
	ray_length = float(ray_length_arg) if ray_length_arg is not None else (0.5 * diag)
	normal_length_arg = getattr(args, "normal_length", None)
	normal_length = float(normal_length_arg) if normal_length_arg is not None else (0.2 * ray_length)

	rays_ls = _build_lineset(origin=origin, dirs=rays_d, visible=visible, depth=depth, ray_length=ray_length)
	normal_arrow = _build_normal_arrow(origin=origin, normal=normal, length=normal_length)

	frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25 * diag)

	print(
		f"[debug_visibility] cam={'test' if bool(args.use_test) else 'train'}[{cam_idx}] "
		f"name={getattr(viewpoint_cam, 'image_name', 'n/a')}  pixel=(x={px}, y={py})"
	)
	print(f"[debug_visibility] normal_source={normal_source}")
	print(f"[debug_visibility] visible={int(visible.sum())}/{int(visible.size)} (criterion: depth>=10)")
	print(f"[debug_visibility] mesh={mesh_ply} (iter={mesh_iter})  ckpt={ckpt_path} (iter={int(ckpt_iter)})")

	# Show in Open3D
	o3d.visualization.draw_geometries([mesh, frame, rays_ls, normal_arrow])


if __name__ == "__main__":
	main()

