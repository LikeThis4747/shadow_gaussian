
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import trimesh
from tqdm import tqdm

# NOTE about conventions (this file is meant to match training-side gaussian_renderer):
# - In the CUDA rasterizer (diff-surfel-rasterization), a per-Gaussian normal is already transformed by `viewmatrix`
#   (world->camera) in preprocess, and then accumulated into aux buffer NORMAL (allmap[2:5]) with alpha weights.
# - In gaussian_renderer.compute_2dgs_normal_and_regularizations(), the code further multiplies
#   `allmap[2:5]` by `world_view_transform[:3,:3].T`. Because `world_view_transform` is stored transposed for CUDA
#   (column-major), this multiplication converts camera-space normals back to world space.
# - Therefore, training-side `render_pkg['rend_normal']` is effectively WORLD-space (but still alpha-weighted; divide by
#   alpha then normalize to get the unit normal map).
# - This script can export normals in world or camera spaces; use `--out_space world` to match `rend_normal`.


def _resolve_frame_image_path(base_dir: Path, file_path: str) -> Path | None:
	if not file_path:
		return None

	cleaned = file_path.replace('\\', '/').lstrip('./')
	candidate = base_dir / cleaned
	if candidate.is_file():
		return candidate

	if candidate.suffix == "":
		for ext in (".png", ".jpg", ".jpeg", ".JPG", ".PNG"):
			c = candidate.with_suffix(ext)
			if c.is_file():
				return c
	return None


def _infer_wh_from_images(meta: dict, base_dir: Path) -> tuple[int, int]:
	frames = meta.get("frames", [])
	for frame in frames:
		img_path = _resolve_frame_image_path(base_dir, frame.get("file_path", ""))
		if img_path is None:
			continue
		img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
		if img is None:
			continue
		h, w = img.shape[:2]
		return int(w), int(h)

	raise FileNotFoundError(
		"无法从 transforms 的 frames[file_path] 找到任何可读图片来推断 w/h。"
		"请检查 transforms_train.json 的 file_path，或用 --width/--height 手动指定。"
	)


def _build_ray_directions_cam(w: int, h: int, fl_x: float, fl_y: float, cx: float, cy: float) -> np.ndarray:
	i, j = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
	dirs = np.stack(
		[
			(i - cx) / fl_x,
			-(j - cy) / fl_y,
			-np.ones_like(i, dtype=np.float32),
		],
		axis=-1,
	)
	dirs = dirs / (np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12)
	return dirs.reshape(-1, 3).astype(np.float32)


def _build_ray_directions_cam_colmap(w: int, h: int, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
	"""Ray directions in COLMAP/OpenCV camera coords: x right, y down, z forward."""
	i, j = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
	dirs = np.stack(
		[
			(i - cx) / fx,
			(j - cy) / fy,
			np.ones_like(i, dtype=np.float32),
		],
		axis=-1,
	)
	dirs = dirs / (np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12)
	return dirs.reshape(-1, 3).astype(np.float32)


def _frame_stem(file_path: str) -> str:
	cleaned = (file_path or "").replace('\\', '/').lstrip('./')
	name = Path(cleaned).name
	if not name:
		return "frame"
	p = Path(name)
	return p.stem if p.suffix else p.name


def _interpolate_vertex_normals(
	mesh: trimesh.Trimesh,
	index_tri: np.ndarray,
	locations: np.ndarray,
) -> np.ndarray:
	faces = mesh.faces[index_tri]
	v0 = mesh.vertices[faces[:, 0]].astype(np.float32)
	v1 = mesh.vertices[faces[:, 1]].astype(np.float32)
	v2 = mesh.vertices[faces[:, 2]].astype(np.float32)
	p = locations.astype(np.float32)

	v0v1 = v1 - v0
	v0v2 = v2 - v0
	v0p = p - v0

	d00 = np.sum(v0v1 * v0v1, axis=1)
	d01 = np.sum(v0v1 * v0v2, axis=1)
	d11 = np.sum(v0v2 * v0v2, axis=1)
	d20 = np.sum(v0p * v0v1, axis=1)
	d21 = np.sum(v0p * v0v2, axis=1)

	denom = d00 * d11 - d01 * d01
	valid = np.abs(denom) > 1e-20

	v = np.zeros_like(denom, dtype=np.float32)
	w = np.zeros_like(denom, dtype=np.float32)
	v[valid] = (d11[valid] * d20[valid] - d01[valid] * d21[valid]) / denom[valid]
	w[valid] = (d00[valid] * d21[valid] - d01[valid] * d20[valid]) / denom[valid]
	u = 1.0 - v - w

	vn = mesh.vertex_normals.astype(np.float32)
	n0 = vn[faces[:, 0]]
	n1 = vn[faces[:, 1]]
	n2 = vn[faces[:, 2]]
	n = u[:, None] * n0 + v[:, None] * n1 + w[:, None] * n2

	# 退化三角形/数值不稳时，fallback 到 face normal
	if np.any(~valid):
		fn = mesh.face_normals[index_tri].astype(np.float32)
		n[~valid] = fn[~valid]

	n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
	return n


def main() -> None:
	parser = argparse.ArgumentParser(description="Export GT normal maps from a mesh")
	parser.add_argument("--mesh_path", default="data/blender/reflect/points3d.ply")
	parser.add_argument(
		"--input_mode",
		choices=("transforms", "colmap"),
		default="transforms",
		help="Camera source. transforms=NeRF/Blender transforms_*.json; colmap=COLMAP sparse model.",
	)
	parser.add_argument("--transforms_json", default="data/blender/reflect/transforms_train.json")
	parser.add_argument(
		"--colmap_sparse_dir",
		default="",
		help="When input_mode=colmap: path to COLMAP sparse model folder (e.g. <scene>/sparse/0).",
	)
	parser.add_argument(
		"--out_dir",
		default="data/blender/reflect/normal",
		help="Output directory for normal PNGs.",
	)
	parser.add_argument("--width", type=int, default=-1, help="Optional. Override image width")
	parser.add_argument("--height", type=int, default=-1, help="Optional. Override image height")
	parser.add_argument("--downscale", type=int, default=1, help="Downscale factor for faster export (e.g. 2/4)")
	parser.add_argument("--chunk_size", type=int, default=200000, help="Rays per chunk to avoid huge memory/time spikes")
	parser.add_argument(
		"--normal_mode",
		choices=("face", "vertex"),
		default="vertex",
		help="Normal type: face=flat shading (faceted), vertex=interpolated vertex normals (smoother)",
	)
	# my add: output space convention
	# - world: store normals in world space (default, backward-compatible)
	# - cam_nerf: store normals in the NeRF camera space used by this script (x right, y up, z back)
	# - cam_colmap: store normals in COLMAP/OpenCV camera space (x right, y down, z forward)
	#   This matches gaussian_renderer render_pkg["rend_normal"] convention:
	#     compute_2dgs_normal_and_regularizations() rotates world normals by world_view_transform (world->cam).
	parser.add_argument(
		"--out_space",
		choices=("world", "cam_nerf", "cam_colmap"),
		default="world",
		help="Output normal space. Default world aligns with training-side render_pkg['rend_normal'].",
	)
	parser.add_argument("--max_frames", type=int, default=-1, help="Optional. Only process first N frames")
	args = parser.parse_args()

	transforms_path = Path(args.transforms_json)
	base_dir = transforms_path.parent

	out_dir = Path(args.out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	meta = None
	frames = None
	colmap_images = None
	colmap_cameras = None
	
	if args.input_mode == "transforms":
		with transforms_path.open("r") as f:
			meta = json.load(f)

		if args.width > 0 and args.height > 0:
			orig_w, orig_h = int(args.width), int(args.height)
		else:
			orig_w, orig_h = _infer_wh_from_images(meta, base_dir)

		scale = int(args.downscale) if int(args.downscale) > 0 else 1
		w = max(1, int(orig_w // scale))
		h = max(1, int(orig_h // scale))

		camera_angle_x = float(meta.get("camera_angle_x", 0.0))
		if camera_angle_x <= 0.0:
			raise ValueError("transforms_json 里缺少 camera_angle_x，且未提供 fl_x。")

		fl_x_orig = float(meta.get("fl_x", 0.5 * orig_w / math.tan(0.5 * camera_angle_x)))
		fl_y_orig = float(meta.get("fl_y", fl_x_orig))
		cx_orig = float(meta.get("cx", orig_w * 0.5))
		cy_orig = float(meta.get("cy", orig_h * 0.5))

		fl_x = fl_x_orig / scale
		fl_y = fl_y_orig / scale
		cx = cx_orig / scale
		cy = cy_orig / scale

		dirs_cam = _build_ray_directions_cam(w=w, h=h, fl_x=fl_x, fl_y=fl_y, cx=cx, cy=cy)
		frames = meta.get("frames", [])
		if args.max_frames > 0:
			frames = frames[: args.max_frames]

	elif args.input_mode == "colmap":
		if not args.colmap_sparse_dir:
			raise ValueError("input_mode=colmap requires --colmap_sparse_dir (e.g. <scene>/sparse/0)")
		sparse_dir = Path(args.colmap_sparse_dir)
		from scene.colmap_loader import read_extrinsics_binary, read_extrinsics_text, read_intrinsics_binary, read_intrinsics_text, qvec2rotmat

		img_bin = sparse_dir / "images.bin"
		cam_bin = sparse_dir / "cameras.bin"
		img_txt = sparse_dir / "images.txt"
		cam_txt = sparse_dir / "cameras.txt"
		if img_bin.is_file() and cam_bin.is_file():
			colmap_images = read_extrinsics_binary(str(img_bin))
			colmap_cameras = read_intrinsics_binary(str(cam_bin))
		elif img_txt.is_file() and cam_txt.is_file():
			colmap_images = read_extrinsics_text(str(img_txt))
			colmap_cameras = read_intrinsics_text(str(cam_txt))
		else:
			raise FileNotFoundError(f"Cannot find COLMAP model in {sparse_dir}")

		# Use the first camera to determine image size / intrinsics.
		first_im = next(iter(colmap_images.values()))
		cam = colmap_cameras[first_im.camera_id]
		orig_w, orig_h = int(cam.width), int(cam.height)

		scale = int(args.downscale) if int(args.downscale) > 0 else 1
		w = max(1, int(orig_w // scale))
		h = max(1, int(orig_h // scale))

		# Parse intrinsics. Keep it simple for pinhole-like models.
		params = np.array(cam.params, dtype=np.float32).reshape(-1)
		if cam.model in ("PINHOLE",):
			fx, fy, cx0, cy0 = float(params[0]), float(params[1]), float(params[2]), float(params[3])
		elif cam.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
			fx = fy = float(params[0])
			cx0, cy0 = float(params[1]), float(params[2])
		else:
			raise ValueError(f"Unsupported COLMAP camera model for this exporter: {cam.model}")

		fx /= scale
		fy /= scale
		cx = cx0 / scale
		cy = cy0 / scale
		dirs_cam = _build_ray_directions_cam_colmap(w=w, h=h, fx=fx, fy=fy, cx=cx, cy=cy)
	else:
		raise ValueError(f"Unknown input_mode: {args.input_mode}")

	mesh = trimesh.load(args.mesh_path, force="mesh")
	mesh.remove_unreferenced_vertices()

	try:
		ray_engine = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
	except Exception:
		try:
			import rtree  # noqa: F401
			ray_engine = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
		except ModuleNotFoundError as e:
			raise ModuleNotFoundError(
				"当前环境无法使用 pyembree，且缺少 rtree，trimesh 的 RayMeshIntersector 无法构建加速结构。\n"
				"建议在你的 conda 环境里安装其一：\n"
				"  - conda install -c conda-forge rtree\n"
				"或\n"
				"  - pip install rtree\n"
				"（rtree 依赖 libspatialindex，conda-forge 通常最省事）"
			) from e
		except Exception:
			ray_engine = mesh.ray

	chunk_size = int(args.chunk_size) if int(args.chunk_size) > 0 else (h * w)

	if args.input_mode == "transforms":
		iter_items = frames
	else:
		# Deterministic order for COLMAP.
		iter_items = sorted(colmap_images.values(), key=lambda im: im.name)

	for idx, frame in enumerate(tqdm(iter_items)):
		t0 = time.perf_counter()
		if args.input_mode == "transforms":
			c2w = np.array(frame["transform_matrix"], dtype=np.float32)
			r_c2w = c2w[:3, :3]
			t_c2w = c2w[:3, 3]
			stem = _frame_stem(frame.get("file_path", ""))
			# Ray directions: OpenGL-like camera coords -> world
			# (row vector) d_world = d_cam @ R_c2w^T
			# Our chunk code uses `@ r.T`, so keep r_c2w.
			r = r_c2w
			t = t_c2w
		else:
			# COLMAP: w2c from qvec/tvec; convert to c2w
			from scene.colmap_loader import qvec2rotmat
			w2c_R = qvec2rotmat(frame.qvec).astype(np.float32)  # world->cam
			w2c_t = np.array(frame.tvec, dtype=np.float32)
			c2w_R = w2c_R.T
			c2w_t = (-c2w_R @ w2c_t).astype(np.float32)
			stem = Path(frame.name).stem
			# For ray casting, we need world rays
			# (row vector) d_world = d_cam @ R_c2w^T = d_cam @ w2c_R
			r = c2w_R  # so rd = dirs_cam @ r.T == dirs_cam @ w2c_R
			t = c2w_t

		n_rays = dirs_cam.shape[0]
		normal_img = np.zeros((n_rays, 3), dtype=np.float32)

		chunk_iter = range(0, n_rays, chunk_size)
		chunk_iter = tqdm(chunk_iter, desc=f"cast {stem}", leave=False)
		for start in chunk_iter:
			end = min(n_rays, start + chunk_size)
			rd = (dirs_cam[start:end] @ r.T).astype(np.float32)
			ro = np.broadcast_to(t, rd.shape).astype(np.float32)

			index_ray = None
			index_tri = None
			locations = None
			try:
				index_tri, index_ray, locations = ray_engine.intersects_id(ro, rd, multiple_hits=False, return_locations=True)
			except Exception:
				try:
					locations, index_ray, index_tri = ray_engine.intersects_location(ro, rd, multiple_hits=False)
				except Exception:
					index_ray = np.array([], dtype=np.int64)
					index_tri = np.array([], dtype=np.int64)
					locations = None

			if index_ray is not None and len(index_ray) > 0:
				if args.normal_mode == "vertex" and locations is not None:
					tri_normals = _interpolate_vertex_normals(mesh, index_tri, locations)
				else:
					tri_normals = mesh.face_normals[index_tri].astype(np.float32)
					tri_normals = tri_normals / (np.linalg.norm(tri_normals, axis=1, keepdims=True) + 1e-12)

				dot = np.sum(tri_normals * rd[index_ray], axis=1)
				tri_normals[dot > 0] *= -1.0

				# Convert to the requested output space.
				# World-space normal: tri_normals
				# NeRF camera-space normal (OpenGL-like): n_cam_nerf = n_world @ R_c2w
				# COLMAP/OpenCV camera-space normal: n_cam_colmap = n_cam_nerf * diag([1,-1,-1])
				# For COLMAP input_mode, the native camera space is already COLMAP.
				if args.out_space == "world":
					n_out = tri_normals
				elif args.out_space == "cam_nerf":
					if args.input_mode == "transforms":
						n_out = (tri_normals @ r).astype(np.float32)
					else:
						# colmap -> nerf (inverse of diag([1,-1,-1])) is itself
						n_cam_colmap = (tri_normals @ w2c_R.T).astype(np.float32)
						n_out = n_cam_colmap * np.array([1.0, -1.0, -1.0], dtype=np.float32)[None]
				elif args.out_space == "cam_colmap":
					if args.input_mode == "transforms":
						n_cam_nerf = (tri_normals @ r).astype(np.float32)
						n_out = n_cam_nerf * np.array([1.0, -1.0, -1.0], dtype=np.float32)[None]
					else:
						# world -> colmap camera
						n_out = (tri_normals @ w2c_R.T).astype(np.float32)
				else:
					raise ValueError(f"Unknown out_space: {args.out_space}")

				n_out = n_out / (np.linalg.norm(n_out, axis=1, keepdims=True) + 1e-12)
				normal_img[start + index_ray] = n_out

		normal_img = normal_img.reshape(h, w, 3)
		normal_01 = np.clip((normal_img + 1.0) * 0.5, 0.0, 1.0)
		normal_png = (normal_01 * 255.0).astype(np.uint8)

		out_path = out_dir / f"{stem}.png"
		# Keep cv2.imwrite for speed; OpenCV expects BGR arrays, so we convert RGB->BGR before saving.
		# The resulting PNG on disk is standard RGB; imageio will read it as RGB, cv2.imread reads BGR.
		cv2.imwrite(str(out_path), cv2.cvtColor(normal_png, cv2.COLOR_RGB2BGR))
		elapsed = time.perf_counter() - t0
		print(f"frame {idx:04d} -> {out_path.name} done in {elapsed:.2f}s")

	print(f"Normal PNG export finished: {out_dir}")


if __name__ == "__main__":
	main()

