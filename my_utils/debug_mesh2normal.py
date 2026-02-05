
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def _frame_stem(file_path: str) -> str:
	cleaned = (file_path or "").replace("\\", "/").lstrip("./")
	name = Path(cleaned).name
	if not name:
		return "frame"
	p = Path(name)
	return p.stem if p.suffix else p.name


def _load_c2w(transforms_json: Path, frame_idx: int) -> tuple[np.ndarray, str]:
	meta = json.loads(transforms_json.read_text())
	frames = meta.get("frames", [])
	if not frames:
		raise ValueError(f"No frames found in {transforms_json}")
	if frame_idx < 0 or frame_idx >= len(frames):
		raise IndexError(f"frame_idx={frame_idx} out of range (0..{len(frames)-1})")

	frame = frames[frame_idx]
	c2w = np.array(frame["transform_matrix"], dtype=np.float32)
	return c2w, _frame_stem(frame.get("file_path", ""))


def _load_normal_image(path: Path) -> np.ndarray:
	img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
	if img is None:
		raise FileNotFoundError(f"Failed to read normal image: {path}")
	if img.ndim == 2:
		img = np.repeat(img[..., None], 3, axis=-1)
	if img.shape[2] == 4:
		img = img[:, :, :3]

	# cv2.imread returns BGR; convert to RGB for normal decoding.
	img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
	n01 = img_rgb.astype(np.float32) / 255.0
	n = n01 * 2.0 - 1.0
	n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)
	return n


def _build_rays_cam(w: int, h: int, fov_x: float) -> np.ndarray:
	# Backward-compatible fallback (center principal point + fov_x).
	cx = 0.5 * float(w)
	cy = 0.5 * float(h)
	fl_x = 0.5 * float(w) / math.tan(0.5 * float(fov_x))
	fl_y = fl_x
	return _build_rays_cam_intrinsics(w=w, h=h, fl_x=fl_x, fl_y=fl_y, cx=cx, cy=cy)


def _build_rays_cam_intrinsics(w: int, h: int, fl_x: float, fl_y: float, cx: float, cy: float) -> np.ndarray:
	"""NeRF/OpenGL-like camera coords used by transforms JSON: x right, y up, z back."""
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


def _make_lineset(points: np.ndarray, normals: np.ndarray, scale: float) -> o3d.geometry.LineSet:
	# points: (N,3), normals: (N,3)
	n = points.shape[0]
	pts = np.empty((2 * n, 3), dtype=np.float32)
	pts[0::2] = points
	pts[1::2] = points + normals * float(scale)

	lines = np.empty((n, 2), dtype=np.int32)
	lines[:, 0] = np.arange(0, 2 * n, 2, dtype=np.int32)
	lines[:, 1] = np.arange(1, 2 * n, 2, dtype=np.int32)

	colors = np.tile(np.array([[1.0, 0.2, 0.2]], dtype=np.float32), (n, 1))

	ls = o3d.geometry.LineSet()
	ls.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
	ls.lines = o3d.utility.Vector2iVector(lines)
	ls.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
	return ls


def main() -> None:
	parser = argparse.ArgumentParser(description="Debug mesh2normal: visualize normals with Open3D")
	parser.add_argument("--mesh_path", default="data/blender/reflect/points3d.ply")
	parser.add_argument("--transforms_json", default="data/blender/reflect/transforms_train.json")
	parser.add_argument("--normal_dir", default="data/blender/reflect/normal")
	parser.add_argument("--normal_path", default="", help="Optional explicit normal png path")
	parser.add_argument("--frame_idx", type=int, default=0)
	parser.add_argument("--stride", type=int, default=8, help="Sample 1 pixel every N pixels for visualization")
	parser.add_argument("--max_lines", type=int, default=20000)
	parser.add_argument("--normal_scale", type=float, default=0.05)
	parser.add_argument("--world_axis_size", type=float, default=0.5)
	parser.add_argument("--camera_axis_size", type=float, default=0.25)
	parser.add_argument(
		"--normal_space",
		choices=("world", "cam_nerf", "cam_colmap"),
		default="world",
		help=(
			"How to interpret the normal PNG. "
			"world matches training-side render_pkg['rend_normal'] and my_mesh2normal.py default."
		),
	)
	args = parser.parse_args()

	transforms_path = Path(args.transforms_json)
	meta = json.loads(transforms_path.read_text())
	fov_x = float(meta.get("camera_angle_x", 0.0))
	if fov_x <= 0.0:
		raise ValueError("transforms_train.json missing camera_angle_x")

	c2w_nerf, stem = _load_c2w(transforms_path, int(args.frame_idx))
	# Convert NeRF/OpenGL-like camera to COLMAP/OpenCV camera by flipping Y and Z.
	c2w_colmap = c2w_nerf.copy()
	c2w_colmap[:3, 1:3] *= -1.0

	if args.normal_path:
		normal_path = Path(args.normal_path)
	else:
		normal_path = Path(args.normal_dir) / f"{stem}.png"
	n_img = _load_normal_image(normal_path)

	h, w = n_img.shape[:2]
	# Prefer explicit intrinsics if present in transforms JSON (to match my_mesh2normal.py).
	fl_x = float(meta.get("fl_x", 0.5 * float(w) / math.tan(0.5 * float(fov_x))))
	fl_y = float(meta.get("fl_y", fl_x))
	cx = float(meta.get("cx", 0.5 * float(w)))
	cy = float(meta.get("cy", 0.5 * float(h)))
	dirs_cam = _build_rays_cam_intrinsics(w=w, h=h, fl_x=fl_x, fl_y=fl_y, cx=cx, cy=cy)

	r = c2w_nerf[:3, :3].astype(np.float32)
	t = c2w_nerf[:3, 3].astype(np.float32)

	# sample pixels
	stride = max(1, int(args.stride))
	jj, ii = np.meshgrid(np.arange(0, h, stride, dtype=np.int32), np.arange(0, w, stride, dtype=np.int32), indexing="ij")
	pix_j = jj.reshape(-1)
	pix_i = ii.reshape(-1)
	flat_idx = pix_j * w + pix_i

	dirs_sel = dirs_cam[flat_idx]
	n_sel = n_img[pix_j, pix_i]
	# Convert normals (from PNG space) into WORLD space for visualization.
	if args.normal_space == "world":
		n_sel_world = n_sel
	elif args.normal_space == "cam_nerf":
		# row-vector: n_world = n_cam @ R_c2w^T
		n_sel_world = (n_sel @ r.T).astype(np.float32)
	elif args.normal_space == "cam_colmap":
		# cam_colmap -> cam_nerf via diag([1,-1,-1]) (self-inverse), then to world.
		d = np.array([1.0, -1.0, -1.0], dtype=np.float32)
		n_cam_nerf = n_sel * d[None, :]
		n_sel_world = (n_cam_nerf @ r.T).astype(np.float32)
	else:
		raise ValueError(f"Unknown normal_space: {args.normal_space}")
	n_sel_world = n_sel_world / (np.linalg.norm(n_sel_world, axis=-1, keepdims=True) + 1e-12)

	# rays in world space
	rd = (dirs_sel @ r.T).astype(np.float32)
	ro = np.broadcast_to(t[None, :], rd.shape).astype(np.float32)

	# build raycasting scene
	mesh_legacy = o3d.io.read_triangle_mesh(str(Path(args.mesh_path)))
	if mesh_legacy.is_empty():
		raise FileNotFoundError(f"Failed to load mesh: {args.mesh_path}")
	mesh_legacy.compute_vertex_normals()

	try:
		mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh_legacy)
		scene = o3d.t.geometry.RaycastingScene()
		_ = scene.add_triangles(mesh_t)
		rays = np.concatenate([ro, rd], axis=1).astype(np.float32)
		ans = scene.cast_rays(o3d.core.Tensor(rays))
		t_hit = ans["t_hit"].numpy().reshape(-1)
		hit = np.isfinite(t_hit) & (t_hit > 0)
		pts = ro[hit] + rd[hit] * t_hit[hit][:, None]
		n_vis = n_sel_world[hit]
	except Exception as e:
		raise RuntimeError(
			"Open3D RaycastingScene 不可用或 cast_rays 失败。\n"
			"你可以升级 open3d (>=0.14) 或改用更小的 stride。\n"
			f"Original error: {type(e).__name__}: {e}"
		) from e

	if pts.shape[0] == 0:
		raise RuntimeError("No ray hits. Check camera pose convention, mesh scale, or normal image path.")

	if pts.shape[0] > int(args.max_lines):
		sel = np.random.choice(pts.shape[0], size=int(args.max_lines), replace=False)
		pts = pts[sel]
		n_vis = n_vis[sel]

	line_set = _make_lineset(pts, n_vis, scale=float(args.normal_scale))

	# world axis
	world = o3d.geometry.TriangleMesh.create_coordinate_frame(size=float(args.world_axis_size), origin=[0, 0, 0])
	# camera axes
	cam_nerf_axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=float(args.camera_axis_size), origin=[0, 0, 0])
	cam_nerf_axis.transform(c2w_nerf.astype(np.float64))
	cam_colmap_axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=float(args.camera_axis_size), origin=[0, 0, 0])
	cam_colmap_axis.transform(c2w_colmap.astype(np.float64))

	# color mesh
	mesh_legacy.paint_uniform_color([0.7, 0.7, 0.7])

	print(f"mesh: {args.mesh_path}")
	print(f"normal: {normal_path} (H={h}, W={w})")
	print(f"visualized lines: {len(pts)} (stride={stride})")
	print(f"Red lines = normals from normal PNG (interpreted as {args.normal_space}, drawn in world).")
	print("Camera axis (NeRF/OpenGL-like) and camera axis (COLMAP/OpenCV) are both shown.")

	o3d.visualization.draw_geometries(
		[mesh_legacy, world, cam_nerf_axis, cam_colmap_axis, line_set],
		window_name=f"mesh2normal debug: {stem}",
		width=1280,
		height=720,
	)


if __name__ == "__main__":
	main()

