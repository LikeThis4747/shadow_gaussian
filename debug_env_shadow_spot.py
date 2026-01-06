import argparse
import os
from pathlib import Path
import math
from typing import Optional, Tuple

import numpy as np
import imageio.v2 as imageio


def _load_env_shadow_mask_grid(png_path: Path, padding: int = 10):
    """Load the saved `*_env_shadow_mask.png` grid and split into env1/env2 panels.

    The training code saves two panels (env1, env2) with `torchvision.make_grid(nrow=1, padding=10)`.
    So the layout is a single column with two rows and outer padding.

    Returns:
        env1: (H, W) float32 in [0,1]
        env2: (H, W) float32 in [0,1]
    """
    img = imageio.imread(png_path)
    if img.ndim == 2:
        img = img[..., None]
    if img.shape[-1] == 4:
        img = img[..., :3]

    img = img.astype(np.float32) / 255.0

    if img.shape[0] <= 2 * padding or img.shape[1] <= 2 * padding:
        raise ValueError(f"Image too small for padding={padding}: {img.shape}")

    img = img[padding:-padding, padding:-padding, :]
    Hc, Wc, _ = img.shape

    if Hc <= padding:
        raise ValueError(f"Cropped image too small to split: {img.shape}")

    # Expect two panels separated by a horizontal padding strip.
    Hp = (Hc - padding) // 2
    if Hp <= 0 or (2 * Hp + padding) != Hc:
        raise ValueError(
            f"Unexpected grid layout after crop: Hc={Hc}, padding={padding}, Hp={(Hc - padding) / 2}"
        )

    env1 = img[:Hp, :, 0]
    env2 = img[Hp + padding : Hp + padding + Hp, :, 0]

    if env1.shape != env2.shape:
        raise ValueError(f"Panel shapes mismatch: env1={env1.shape}, env2={env2.shape}")

    return env1, env2


def _dir_from_env1_pixel(x: int, y: int, H: int, W: int) -> np.ndarray:
    """Match `scene/gaussian_model.py::get_env_direction1` exactly (CPU version)."""
    gy = np.linspace(0.0 + 1.0 / H, 1.0 - 1.0 / H, H, dtype=np.float64)[y]
    gx = np.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, dtype=np.float64)[x]

    theta = gy * np.pi
    phi = gx * np.pi
    
    sintheta, costheta = np.sin(theta), np.cos(theta)
    sinphi, cosphi = np.sin(phi), np.cos(phi)

    d = np.array([sintheta * sinphi, costheta, -sintheta * cosphi], dtype=np.float64)
    n = np.linalg.norm(d)
    return d / (n + 1e-12)


def _dir_from_env2_pixel(x: int, y: int, H: int, W: int) -> np.ndarray:
    """Match `scene/gaussian_model.py::get_env_direction2` exactly (CPU version)."""
    phi = np.linspace(-np.pi, np.pi, W, dtype=np.float64)[x]
    theta = np.linspace(0.0, np.pi, H, dtype=np.float64)[y]

    d = np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ], dtype=np.float64)
    n = np.linalg.norm(d)
    return d / (n + 1e-12)


def _pick_topk(env: np.ndarray, k: int, threshold: float | None, percentile: float | None):
    vals = env
    if percentile is not None:
        thr = float(np.percentile(vals, percentile))
    elif threshold is not None:
        thr = float(threshold)
    else:
        thr = float(np.percentile(vals, 99.5))

    mask = vals >= thr
    ys, xs = np.where(mask)

    if ys.size == 0:
        flat = vals.reshape(-1)
        order = np.argsort(flat)[::-1][:k]
        ys = (order // vals.shape[1]).astype(np.int64)
        xs = (order % vals.shape[1]).astype(np.int64)
    else:
        # sort by value desc
        order = np.argsort(vals[ys, xs])[::-1]
        ys, xs = ys[order], xs[order]

    ys = ys[:k]
    xs = xs[:k]
    picked = [(int(x), int(y), float(vals[y, x])) for x, y in zip(xs, ys)]
    return thr, picked


def _load_colmap_camera_centers(colmap_sparse0: Path) -> np.ndarray:
    """Load camera centers from COLMAP sparse/0.

    Returns: (N,3) float64 in COLMAP/world coordinates used by the project.
    """
    from scene.colmap_loader import read_extrinsics_binary, read_extrinsics_text, qvec2rotmat

    images_bin = colmap_sparse0 / "images.bin"
    images_txt = colmap_sparse0 / "images.txt"

    if images_bin.exists():
        images = read_extrinsics_binary(str(images_bin))
    elif images_txt.exists():
        images = read_extrinsics_text(str(images_txt))
    else:
        raise FileNotFoundError(f"No images.bin/images.txt under: {colmap_sparse0}")

    centers = []
    for _, img in images.items():
        R = qvec2rotmat(img.qvec)
        t = np.array(img.tvec, dtype=np.float64)
        C = -R.T @ t
        centers.append(C)

    return np.stack(centers, axis=0)


def _inspect_checkpoint(checkpoint_path: Path):
    """Best-effort inspection of this repo's checkpoint tuple.

    This repo stores checkpoints as: torch.save((gaussians.capture(), iteration), path)
    and `GaussianModel.capture()` appends env_map/env_map_2 state dicts at the end.
    """
    try:
        import torch

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not (isinstance(ckpt, tuple) and len(ckpt) == 2):
            return {"ok": False, "reason": f"unexpected checkpoint top-level type: {type(ckpt)}"}

        model_args, it = ckpt
        info = {
            "ok": True,
            "iter": int(it),
            "num_fields": len(model_args) if hasattr(model_args, "__len__") else None,
            "env_state_present": False,
            "env2_state_present": False,
            "env_shadow_mask_state_present": False,
            "env_base_shape": None,
            "env2_base_shape": None,
            "env_shadow_mask_base_shape": None,
        }

        if isinstance(model_args, tuple):
            env_state = _extract_env_state_by_channels(model_args, channels=3, skip_first=0)
            env2_state = _extract_env_state_by_channels(model_args, channels=3, skip_first=1)
            env_shadow_mask_state = _extract_env_state_by_channels(model_args, channels=1, skip_first=0)

            if isinstance(env_state, dict) and ("base" in env_state):
                info["env_state_present"] = True
                try:
                    info["env_base_shape"] = tuple(env_state["base"].shape)
                except Exception:
                    info["env_base_shape"] = None

            if isinstance(env2_state, dict) and ("base" in env2_state):
                info["env2_state_present"] = True
                try:
                    info["env2_base_shape"] = tuple(env2_state["base"].shape)
                except Exception:
                    info["env2_base_shape"] = None

            if isinstance(env_shadow_mask_state, dict) and ("base" in env_shadow_mask_state):
                info["env_shadow_mask_state_present"] = True
                try:
                    info["env_shadow_mask_base_shape"] = tuple(env_shadow_mask_state["base"].shape)
                except Exception:
                    info["env_shadow_mask_base_shape"] = None

        return info
    except Exception as e:
        return {"ok": False, "reason": str(e)}


def _extract_env_state_by_channels(model_args, channels: int, skip_first: int = 0) -> Optional[dict]:
    """Heuristically find a state_dict-like item with key 'base' and shape (6,R,R,C)."""
    if not isinstance(model_args, (tuple, list)):
        return None
    matches = []
    for item in reversed(model_args):
        if not isinstance(item, dict):
            continue
        base = item.get("base", None)
        if base is None or not hasattr(base, "shape"):
            continue
        try:
            shape = tuple(base.shape)
        except Exception:
            continue
        if len(shape) == 4 and shape[0] == 6 and shape[-1] == channels:
            matches.append(item)
    if len(matches) <= skip_first:
        return None
    return matches[skip_first]


def _get_env_direction1_torch(H: int, W: int, device):
    theta = torch.linspace(0.0, math.pi, H, device=device)
    phi = torch.linspace(0.0, 2.0 * math.pi, W, device=device)
    theta, phi = torch.meshgrid(theta, phi, indexing='ij')
    dirs = torch.stack(
        [
            -torch.sin(theta) * torch.sin(phi),
            torch.cos(theta),
            -torch.sin(theta) * torch.cos(phi),
        ],
        dim=-1,
    )
    return dirs


def _get_env_direction2_torch(H: int, W: int, device):
    theta = torch.linspace(0.0, math.pi, H, device=device)
    phi = torch.linspace(0.0, 2.0 * math.pi, W, device=device)
    theta, phi = torch.meshgrid(theta, phi, indexing='ij')
    dirs = torch.stack(
        [
            torch.sin(theta) * torch.cos(phi),
            torch.sin(theta) * torch.sin(phi),
            torch.cos(theta),
        ],
        dim=-1,
    )
    return dirs


def _topk_dirs_from_ckpt_env_shadow_mask(
    checkpoint_path: Path,
    which: str,
    H: int,
    W: int,
    k: int,
) -> Tuple[Optional[np.ndarray], str, Optional[Tuple[int, int, int, int]]]:
    """Return (dirs_world, debug_text, base_shape). Best-effort; returns None on failure."""
    try:
        import torch
    except Exception as e:
        return None, f"torch import failed: {e}", None

    try:
        import nvdiffrast.torch as dr
    except Exception as e:
        return None, f"nvdiffrast import failed: {e}", None

    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not (isinstance(ckpt, tuple) and len(ckpt) == 2):
            return None, f"unexpected checkpoint top-level type: {type(ckpt)}", None
        model_args, _it = ckpt

        if not isinstance(model_args, tuple):
            return None, f"unexpected model_args type: {type(model_args)}", None

        state = _extract_env_state_by_channels(model_args, channels=1, skip_first=0)
        if state is None or "base" not in state:
            return None, "env_shadow_mask_state not found in checkpoint", None

        base = state["base"]
        if not hasattr(base, "shape"):
            return None, "env_shadow_mask_state['base'] has no shape", None
        base_shape = tuple(base.shape)
        if len(base_shape) != 4 or base_shape[0] != 6 or base_shape[-1] != 1:
            return None, f"env_shadow_mask_state['base'] unexpected shape={base_shape}", base_shape

        if not torch.cuda.is_available():
            return None, "CUDA not available (nvdiffrast dr.texture requires CUDA)", base_shape
        device = torch.device("cuda")

        # Match `scene/light.py::EnvShadowMask.__call__` usage:
        # tex: (B, 6, R, R, 1), l: (B, H, W, 3)
        tex = base.to(device=device, dtype=torch.float32).unsqueeze(0).contiguous()

        if which == "env1":
            dirs = _get_env_direction1_torch(H, W, device)
        else:
            dirs = _get_env_direction2_torch(H, W, device)

        sampled = dr.texture(tex, dirs[None, ...].contiguous(), filter_mode='linear', boundary_mode='cube')
        vals = torch.sigmoid(sampled)[0, ..., 0]  # (H,W)
        flat = vals.reshape(-1)
        kk = min(int(k), int(flat.numel()))
        v, idx = torch.topk(flat, k=kk, largest=True, sorted=True)
        ys = (idx // W).to(torch.int64)
        xs = (idx % W).to(torch.int64)
        top_dirs = dirs[ys, xs, :]
        top_dirs = top_dirs / (top_dirs.norm(dim=-1, keepdim=True) + 1e-12)
        top_dirs_np = top_dirs.detach().cpu().numpy()

        dbg_vals = ", ".join([f"{x:.6f}" for x in v.detach().cpu().tolist()])
        dbg = f"ckpt env_shadow_mask sampled on {which} grid; top{kk} values=[{dbg_vals}]"
        return top_dirs_np, dbg, base_shape
    except Exception as e:
        return None, f"ckpt env_shadow_mask sampling failed: {e}", None


def _make_rays_lineset(
    dirs_world: np.ndarray,
    origin: np.ndarray,
    scale: float,
    color_rgb: Tuple[float, float, float] = (1.0, 0.0, 0.0),
):
    import open3d as o3d

    pts = []
    lines = []
    colors = []

    for i, d in enumerate(dirs_world):
        p0 = origin
        p1 = origin + d * scale
        pts.append(p0)
        pts.append(p1)
        lines.append([2 * i, 2 * i + 1])
        colors.append([float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2])])

    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64)),
        lines=o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32)),
    )
    ls.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return ls


def _make_ray_endpoints_pcd(dirs_world: np.ndarray, origin: np.ndarray, scale: float):
    import open3d as o3d

    pts = origin[None, :] + dirs_world * float(scale)
    pcd = o3d.geometry.PointCloud(points=o3d.utility.Vector3dVector(pts.astype(np.float64)))
    pcd.paint_uniform_color([1.0, 0.0, 0.0])
    return pcd


def _make_ray_endpoints_pcd_colored(
    dirs_world: np.ndarray,
    origin: np.ndarray,
    scale: float,
    color_rgb: Tuple[float, float, float],
):
    import open3d as o3d

    pts = origin[None, :] + dirs_world * float(scale)
    pcd = o3d.geometry.PointCloud(points=o3d.utility.Vector3dVector(pts.astype(np.float64)))
    pcd.paint_uniform_color([float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2])])
    return pcd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output/snake/snake-1226_1205_cubemap64" \
        "",
        help="Training output dir containing visualize/ and test_*.ply",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="data/origin/snake",
        help="Dataset input dir containing sparse/0 for COLMAP",
    )
    parser.add_argument(
        "--env_png",
        type=str,
        default="visualize/015000_env_shadow_mask.png",
        help="Relative to output_dir (or absolute path)",
    )
    parser.add_argument(
        "--mesh_ply",
        type=str,
        default="test_014000.ply",
        help="Relative to output_dir (or absolute path)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="chkpnt10000.pth",
        help="Optional checkpoint to inspect for saved env_map/env_map_2 (relative to output_dir or absolute)",
    )
    parser.add_argument(
        "--which",
        type=str,
        default="env1",
        choices=["env1", "env2"],
        help="Use env1(direction1) or env2(direction2) panel for pixel->direction mapping",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Brightness threshold in [0,1]")
    parser.add_argument("--percentile", type=float, default=99.9, help="Percentile threshold (0-100)")
    parser.add_argument("--num_rays", type=int, default=50)
    parser.add_argument("--padding", type=int, default=10, help="Grid padding used in training visualize")
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Ray length in world units; default uses mesh AABB diagonal*0.5",
    )
    parser.add_argument("--origin", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="Ray origin in world")
    parser.add_argument("--save_dir", type=str, default=None, help="Where to write outputs; default output_dir/visualize")
    parser.add_argument("--show", action="store_true", help="Visualize mesh + rays + camera centers in Open3D")
    parser.add_argument(
        "--axes",
        action="store_true",
        help="Draw a world coordinate frame axes (X=red,Y=green,Z=blue) in Open3D",
    )
    parser.add_argument(
        "--axes_size",
        type=float,
        default=None,
        help="Axes size in world units; default uses mesh AABB diagonal*0.25",
    )
    parser.add_argument("--no_cameras", action="store_true", help="Skip loading COLMAP cameras")

    args = parser.parse_args()

    # Lazy imports for optional ckpt sampling
    global torch
    try:
        import torch  # type: ignore
    except Exception:
        torch = None  # type: ignore

    output_dir = Path(args.output_dir)
    input_dir = Path(args.input_dir)

    env_png = Path(args.env_png)
    if not env_png.is_absolute():
        env_png = output_dir / env_png

    # Used as a stable filename prefix for all artifacts derived from this env png.
    tag = env_png.stem.replace("_env_shadow_mask", "")

    mesh_ply = Path(args.mesh_ply)
    if not mesh_ply.is_absolute():
        mesh_ply = output_dir / mesh_ply

    save_dir = Path(args.save_dir) if args.save_dir is not None else (output_dir / "visualize")
    save_dir.mkdir(parents=True, exist_ok=True)

    if not env_png.exists():
        raise FileNotFoundError(f"env png not found: {env_png}")
    if not mesh_ply.exists():
        raise FileNotFoundError(f"mesh ply not found: {mesh_ply}")

    # 1) Load env panels
    env1, env2 = _load_env_shadow_mask_grid(env_png, padding=int(args.padding))
    env = env1 if args.which == "env1" else env2
    H, W = env.shape

    # 2) Threshold and pick top-k
    thr, picked = _pick_topk(env, k=int(args.num_rays), threshold=args.threshold, percentile=args.percentile)

    # 3) Pixel -> direction
    dirs = []
    for x, y, v in picked:
        if args.which == "env1":
            d = _dir_from_env1_pixel(x, y, H, W)
        else:
            d = _dir_from_env2_pixel(x, y, H, W)
        dirs.append(d)
    dirs = np.stack(dirs, axis=0)

    # 4) Load mesh and compute default scale
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(mesh_ply))
    mesh.compute_vertex_normals()
    aabb = mesh.get_axis_aligned_bounding_box()
    extent = aabb.get_extent()
    diag = float(np.linalg.norm(extent))

    scale = float(args.scale) if args.scale is not None else (0.5 * diag)
    origin = np.array(args.origin, dtype=np.float64)

    # World coordinate axes: show by default when --show.
    axes_mesh = None
    axes_size = float(args.axes_size) if args.axes_size is not None else (0.25 * diag)
    if args.show or args.axes:
        axes_origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        axes_mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=float(axes_size), origin=axes_origin
        )
        axes_path = save_dir / f"{tag}_world_axes.ply"
        o3d.io.write_triangle_mesh(str(axes_path), axes_mesh)

    # 4.5) Inspect checkpoint (env_map/env_shadow_mask restore path)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = output_dir / ckpt_path
    ckpt_info = None

    ckpt_resolved_reason = None
    if not ckpt_path.exists():
        # Robust fallback: pick latest chkpnt*.pth in output_dir
        candidates = sorted(output_dir.glob("chkpnt*.pth"))
        if len(candidates) > 0:
            def _iter_from_name(p: Path) -> int:
                s = p.stem
                digits = "".join([c for c in s if c.isdigit()])
                return int(digits) if digits else -1

            candidates = sorted(candidates, key=_iter_from_name)
            ckpt_path = candidates[-1]
            ckpt_resolved_reason = f"requested checkpoint not found; auto-selected latest: {ckpt_path.name}"
        else:
            ckpt_resolved_reason = "requested checkpoint not found; no chkpnt*.pth under output_dir"

    if ckpt_path.exists():
        ckpt_info = _inspect_checkpoint(ckpt_path)

    # 5) Save debug txt
    txt_path = save_dir / f"{tag}_light_rays_{args.which}.txt"
    with open(txt_path, "w") as f:
        f.write(f"env_png={env_png}\n")
        f.write(f"mesh_ply={mesh_ply}\n")
        f.write(f"panel={args.which}\n")
        f.write(f"panel_size(H,W)=({H},{W})\n")
        f.write(f"threshold_used={thr:.6f}\n")
        f.write(f"num_rays={len(picked)}\n")
        f.write(f"origin={origin.tolist()}\n")
        f.write(f"scale={scale:.6f}\n")
        f.write(f"mesh_aabb_min={aabb.min_bound.tolist()}\n")
        f.write(f"mesh_aabb_max={aabb.max_bound.tolist()}\n")
        f.write(f"mesh_aabb_extent={extent.tolist()}\n")

        if ckpt_resolved_reason is not None:
            f.write("\n# checkpoint resolve\n")
            f.write(f"checkpoint_resolve={ckpt_resolved_reason}\n")

        if ckpt_info is not None:
            f.write("\n# checkpoint inspection\n")
            f.write(f"checkpoint={ckpt_path}\n")
            for k, v in ckpt_info.items():
                f.write(f"{k}={v}\n")
        else:
            f.write("\n# checkpoint inspection\n")
            f.write(f"checkpoint={ckpt_path}\n")
            f.write("ok=False\n")
            if ckpt_resolved_reason is not None:
                f.write(f"reason={ckpt_resolved_reason}\n")
        f.write("\n# rays (ranked by brightness)\n")
        for i, ((x, y, v), d) in enumerate(zip(picked, dirs)):
            f.write(f"[{i:02d}] pixel(x={x}, y={y}) value={v:.6f} dir_world=[{d[0]:.6f}, {d[1]:.6f}, {d[2]:.6f}]\n")

    # 6) Save rays as LineSet (red: derived from PNG)
    rays_ls = _make_rays_lineset(dirs_world=dirs, origin=origin, scale=scale, color_rgb=(1.0, 0.0, 0.0))
    rays_path = save_dir / f"{tag}_light_rays_{args.which}.ply"
    o3d.io.write_line_set(str(rays_path), rays_ls)

    # 6.5) Save endpoints as PointCloud (often easier to overlay in viewers)
    endpoints_pcd = _make_ray_endpoints_pcd_colored(dirs_world=dirs, origin=origin, scale=scale, color_rgb=(1.0, 0.0, 0.0))
    endpoints_path = save_dir / f"{tag}_light_ray_endpoints_{args.which}.ply"
    o3d.io.write_point_cloud(str(endpoints_path), endpoints_pcd)

    # 6.8) Green rays: derived from checkpoint env_shadow_mask cubemap parameters (if available)
    green_rays_ls = None
    green_endpoints_pcd = None
    green_rays_path = None
    green_endpoints_path = None
    green_dbg = None
    if ckpt_path.exists():
        print("ckpt path exists; attempting to load env_shadow_mask directions...")
        k = int(args.num_rays)
        green_dirs, green_dbg, _base_shape = _topk_dirs_from_ckpt_env_shadow_mask(
            checkpoint_path=ckpt_path,
            which=args.which,
            H=H,
            W=W,
            k=k,
        )
        # Append to txt
        with open(txt_path, "a") as f:
            f.write("\n# ckpt env_shadow_mask (green rays)\n")
            f.write(f"checkpoint_env_shadow_mask_status={green_dbg}\n")

        if green_dirs is not None:
            green_rays_ls = _make_rays_lineset(
                dirs_world=green_dirs,
                origin=origin,
                scale=scale,
                color_rgb=(0.0, 1.0, 0.0),
            )
            green_endpoints_pcd = _make_ray_endpoints_pcd_colored(
                dirs_world=green_dirs,
                origin=origin,
                scale=scale,
                color_rgb=(0.0, 1.0, 0.0),
            )
            green_rays_path = save_dir / f"{tag}_light_rays_ckpt_env_shadow_mask_{args.which}.ply"
            green_endpoints_path = save_dir / f"{tag}_light_ray_endpoints_ckpt_env_shadow_mask_{args.which}.ply"
            o3d.io.write_line_set(str(green_rays_path), green_rays_ls)
            o3d.io.write_point_cloud(str(green_endpoints_path), green_endpoints_pcd)
    else:
        # Always record why green rays were skipped.
        with open(txt_path, "a") as f:
            f.write("\n# ckpt env_shadow_mask (green rays)\n")
            f.write("checkpoint_env_shadow_mask_status=skipped (checkpoint not found)\n")

    # 7) Optionally load camera centers
    cam_pcd = None
    if not args.no_cameras:
        try:
            centers = _load_colmap_camera_centers(input_dir / "sparse" / "0")
            cam_min = centers.min(axis=0)
            cam_max = centers.max(axis=0)
            cam_extent = cam_max - cam_min
            cam_pcd = o3d.geometry.PointCloud(points=o3d.utility.Vector3dVector(centers.astype(np.float64)))
            cam_pcd.paint_uniform_color([0.0, 0.6, 1.0])
            cams_path = save_dir / f"{tag}_colmap_camera_centers.ply"
            o3d.io.write_point_cloud(str(cams_path), cam_pcd)

            # Append camera stats to txt for coordinate sanity check
            with open(txt_path, "a") as f:
                f.write("\n# colmap camera centers aabb\n")
                f.write(f"colmap_centers_count={centers.shape[0]}\n")
                f.write(f"colmap_aabb_min={cam_min.tolist()}\n")
                f.write(f"colmap_aabb_max={cam_max.tolist()}\n")
                f.write(f"colmap_aabb_extent={cam_extent.tolist()}\n")
        except Exception as e:
            print(f"[WARN] Failed to load COLMAP camera centers: {e}")

    print(f"Saved: {txt_path}")
    print(f"Saved: {rays_path}")
    print(f"Saved: {endpoints_path}")
    if green_rays_path is not None:
        print(f"Saved: {green_rays_path}")
    if green_endpoints_path is not None:
        print(f"Saved: {green_endpoints_path}")
    if cam_pcd is not None:
        print(f"Saved: {save_dir / f'{tag}_colmap_camera_centers.ply'}")
    if axes_mesh is not None:
        print(f"Saved: {save_dir / f'{tag}_world_axes.ply'}")

    if args.show:
        # Open3D's interactive window needs an available display.
        if os.environ.get("DISPLAY", "") == "":
            print(
                "[WARN] DISPLAY is not set; cannot open Open3D window. "
                "Use a machine/session with GUI/X11, or view the exported PLYs in MeshLab/CloudCompare."
            )
            return
        geoms = [mesh, rays_ls]
        if cam_pcd is not None:
            geoms.append(cam_pcd)
        geoms.append(endpoints_pcd)
        if green_rays_ls is not None:
            geoms.append(green_rays_ls)
        if green_endpoints_pcd is not None:
            geoms.append(green_endpoints_pcd)
        if axes_mesh is not None:
            geoms.append(axes_mesh)
        o3d.visualization.draw_geometries(geoms)


if __name__ == "__main__":
    main()
