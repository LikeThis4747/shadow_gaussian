import argparse
import math
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import imageio.v2 as imageio


def _get_env_direction2(H: int, W: int, device: str = "cuda"):
    """Match scene/gaussian_model.py::get_env_direction2.

    Returns: (H, W, 3) world directions.
    """
    import torch

    gx, gy = torch.meshgrid(
        torch.linspace(-torch.pi, torch.pi, W, device=device),
        torch.linspace(0, torch.pi, H, device=device),
        indexing="xy",
    )
    env_directions = torch.stack(
        (
            torch.sin(gy) * torch.cos(gx),
            torch.sin(gy) * torch.sin(gx),
            torch.cos(gy),
        ),
        dim=-1,
    )
    return env_directions


FACE_NAMES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
FACE_TAGS = ["pX", "mX", "pY", "mY", "pZ", "mZ"]


def _extract_env_state_by_channels(model_args, channels: int, skip_first: int = 0) -> Optional[dict]:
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


def _load_cubemap_from_checkpoint(ckpt_path: Path, which: str) -> Tuple[Optional[Any], str]:
    """Return cubemap base tensor shaped (6,R,R,C) on CUDA, and debug msg."""
    try:
        import torch
    except Exception as e:
        return None, f"torch import failed: {e}"

    if not torch.cuda.is_available():
        return None, "CUDA not available (this repo's nvdiffrast path is CUDA-only)"

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as e:
        return None, f"torch.load failed: {e}"

    if not (isinstance(ckpt, tuple) and len(ckpt) == 2):
        return None, f"unexpected checkpoint top-level type: {type(ckpt)}"
    model_args, it = ckpt
    if not isinstance(model_args, tuple):
        return None, f"unexpected model_args type: {type(model_args)}"

    if which == "env_shadow_mask":
        state = _extract_env_state_by_channels(model_args, channels=1, skip_first=0)
    elif which == "env":
        state = _extract_env_state_by_channels(model_args, channels=3, skip_first=0)
    elif which == "env2":
        state = _extract_env_state_by_channels(model_args, channels=3, skip_first=1)
    else:
        return None, f"unknown which={which}"

    if state is None or "base" not in state:
        return None, f"{which} state not found in checkpoint"

    base = state["base"]
    try:
        shape = tuple(base.shape)
    except Exception:
        shape = None

    base = base.to(device="cuda", dtype=torch.float32).contiguous()
    return base, f"loaded {which} from ckpt iter={int(it)}, base shape={shape}"


def _robust_minmax(arr: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> Tuple[float, float]:
    lo = float(np.percentile(arr, lo_pct))
    hi = float(np.percentile(arr, hi_pct))
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
    if abs(hi - lo) < 1e-12:
        hi = lo + 1.0
    return lo, hi


def _to_uint8(img: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    x = (img - vmin) / (vmax - vmin)
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0 + 0.5).astype(np.uint8)


def _try_draw_text(tile: np.ndarray, text: str) -> np.ndarray:
    """Optionally draw text label onto tile. If PIL is missing, returns tile unchanged."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return tile

    if tile.ndim == 2:
        tile_rgb = np.repeat(tile[..., None], 3, axis=-1)
    elif tile.shape[-1] == 1:
        tile_rgb = np.repeat(tile, 3, axis=-1)
    else:
        tile_rgb = tile

    im = Image.fromarray(tile_rgb)
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, im.size[0], 18], fill=(0, 0, 0))
    draw.text((4, 2), text, fill=(255, 255, 255))
    return np.asarray(im)


def _save_cube_net(
    tiles: dict,
    out_dir: Path,
    prefix: str,
    value_mode: str,
    sep: int = 1,
    sep_color: int | Tuple[int, int, int] = 128,
):
    """Save a single cube-net image:
         +Y
    -X, +Z, +X, -Z
         -Y
    Tiles must be uint8 (H,W) or (H,W,3) and same size.
    """
    # Layout grid: 3 rows x 4 cols
    # row0 col1: +Y
    # row1 col0..3: -X, +Z, +X, -Z
    # row2 col1: -Y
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

    # IMPORTANT: do not draw into tiles (no text/border). Only add separators between faces.
    sep = max(0, int(sep))
    H = 3 * tile_h + 2 * sep
    W = 4 * tile_w + 3 * sep
    if not is_rgb:
        canvas = np.full((H, W), int(sep_color) if not isinstance(sep_color, tuple) else int(sep_color[0]), dtype=np.uint8)
    else:
        if isinstance(sep_color, tuple):
            fill = np.array(sep_color, dtype=np.uint8)
        else:
            fill = np.array([int(sep_color)] * 3, dtype=np.uint8)
        canvas = np.empty((H, W, 3), dtype=np.uint8)
        canvas[...] = fill

    for (r, c), name in layout.items():
        tile = tiles[name]
        y0 = r * (tile_h + sep)
        x0 = c * (tile_w + sep)
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w, ...] = tile

    out_path = out_dir / f"{prefix}_{value_mode}_cube_net.png"
    imageio.imwrite(out_path, canvas)
    return out_path


def _save_faces_and_grid(
    cubemap: np.ndarray,
    out_dir: Path,
    prefix: str,
    value_mode: str,
    lo_pct: float,
    hi_pct: float,
):
    """cubemap: (6,R,R,C) numpy float32."""
    out_dir.mkdir(parents=True, exist_ok=True)
    C = cubemap.shape[-1]
    if C not in (1, 3):
        raise ValueError(f"Unsupported channels: {C}")

    # Normalize for visualization
    if value_mode == "sigmoid":
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = _robust_minmax(cubemap, lo_pct=lo_pct, hi_pct=hi_pct)

    tiles_by_name = {}
    for s in range(6):
        face = cubemap[s]
        if C == 1:
            img = _to_uint8(face[..., 0], vmin, vmax)
        else:
            img = _to_uint8(face, vmin, vmax)

        # Do NOT draw any text/border into face pixels. Keep face as-is.
        tiles_by_name[FACE_NAMES[s]] = img

        face_path = out_dir / f"{prefix}_{value_mode}_face_{s:02d}_{FACE_TAGS[s]}.png"
        imageio.imwrite(face_path, img)

    # Use a separator color that is visible on both dark and bright faces.
    # - grayscale: mid-gray 128
    # - rgb: magenta
    sample = next(iter(tiles_by_name.values()))
    sep_color = 128 if sample.ndim == 2 else (255, 0, 255)

    cube_net_path = _save_cube_net(
        tiles_by_name,
        out_dir=out_dir,
        prefix=prefix,
        value_mode=value_mode,
        sep=1,
        sep_color=sep_color,
    )
    return vmin, vmax, cube_net_path


def _write_face_orientation_report(out_dir: Path, prefix: str):
    """Print a small orientation guide consistent with cube_to_dir() in scene/light_utils.py."""
    try:
        import torch
        from scene.light_utils import cube_to_dir, safe_normalize
    except Exception as e:
        (out_dir / f"{prefix}_orientation.txt").write_text(f"Import failed: {e}\n")
        return

    # Probe directions at face center and corners in the same x/y convention as latlong_to_cubemap.
    # In latlong_to_cubemap: gy (vertical), gx (horizontal), and cube_to_dir(s, gx, gy).
    eps = 0.999
    probes = [
        ("center", 0.0, 0.0),
        ("top_left", -eps, -eps),
        ("top_right", eps, -eps),
        ("bot_left", -eps, eps),
        ("bot_right", eps, eps),
    ]

    lines = []
    lines.append("Face order used by this repo (see scene/light_utils.py::cube_to_dir):")
    for s in range(6):
        lines.append(f"- s={s} => {FACE_NAMES[s]} ({FACE_TAGS[s]})")
    lines.append("")
    lines.append("Probe directions v = normalize(cube_to_dir(s, gx, gy))")
    for s in range(6):
        lines.append(f"\n[s={s}] {FACE_NAMES[s]}:")
        for name, gx, gy in probes:
            x = torch.tensor(gx, device="cuda")
            y = torch.tensor(gy, device="cuda")
            v = safe_normalize(cube_to_dir(s, x, y)).detach().cpu().numpy().tolist()
            lines.append(f"  - {name:9s} gx={gx:+.3f} gy={gy:+.3f} -> dir={v}")

    (out_dir / f"{prefix}_orientation.txt").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="output/bread1/bread1-0112_1528_env16")
    parser.add_argument("--checkpoint", type=str, default="chkpnt20000.pth")
    parser.add_argument(
        "--which",
        type=str,
        default="env_shadow_mask",
        choices=["env_shadow_mask", "env", "env2"],
        help="Which cubemap state to visualize from checkpoint",
    )
    parser.add_argument(
        "--value_mode",
        type=str,
        default="sigmoid",
        choices=["sigmoid", "raw"],
        help="sigmoid: visualize sigmoid(base) in [0,1]; raw: visualize base with percentile normalization",
    )
    parser.add_argument("--lo_pct", type=float, default=1.0)
    parser.add_argument("--hi_pct", type=float, default=99.0)
    parser.add_argument("--latlong_h", type=int, default=256)
    parser.add_argument("--latlong_w", type=int, default=512)
    parser.add_argument("--save_dir", type=str, default=None, help="Default: output_dir/visualize")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = output_dir / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    save_dir = Path(args.save_dir) if args.save_dir is not None else (output_dir / "visualize")
    save_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from scene.light_utils import cubemap_to_latlong

    base, msg = _load_cubemap_from_checkpoint(ckpt_path, which=args.which)
    print(msg)
    if base is None:
        raise RuntimeError(msg)

    prefix = f"debug_{args.which}_{ckpt_path.stem}"
    # Convert to values we want to visualize
    if args.value_mode == "sigmoid":
        cubemap = torch.sigmoid(base)
    else:
        cubemap = base

    # Save raw cubemap values exactly (6,R,R,C)
    cubemap_np = cubemap.detach().float().cpu().numpy()

    raw_path = save_dir / f"{prefix}_{args.value_mode}_cubemap.npy"
    np.save(raw_path, cubemap_np.astype(np.float32))
    print(f"Saved raw cubemap: {raw_path}")

    # Save 6 faces and a cube-net visualization (no text, no in-face border)
    vmin, vmax, grid_path = _save_faces_and_grid(
        cubemap_np,
        out_dir=save_dir,
        prefix=prefix,
        value_mode=args.value_mode,
        lo_pct=float(args.lo_pct),
        hi_pct=float(args.hi_pct),
    )
    print(f"Saved faces+cube-net: {grid_path} (vmin={vmin:.6f}, vmax={vmax:.6f})")

    # Save a latlong view with the SAME sampling order as training code:
    # - sample in logit space (base) using dr.texture
    # - then apply sigmoid
    # This matches scene/light.py::EnvLight.__call__(mode='pure_env')
    latlong_logits = cubemap_to_latlong(base.to(device="cuda"), (int(args.latlong_h), int(args.latlong_w)), device="cuda")
    latlong = torch.sigmoid(latlong_logits) if args.value_mode == "sigmoid" else latlong_logits
    latlong_np = latlong.detach().float().cpu().numpy()

    if latlong_np.shape[-1] == 1:
        lat_img = (np.clip(latlong_np[..., 0], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    else:
        lat_img = (np.clip(latlong_np, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    lat_path = save_dir / f"{prefix}_{args.value_mode}_latlong.png"
    imageio.imwrite(lat_path, lat_img)
    print(f"Saved latlong: {lat_path}")

    # Additionally, save a view sampled with the same direction grid as
    # scene/gaussian_model.py::get_env_direction2 (used by GaussianModel.render_env_map*).
    # Keep the same sampling order (sample base/logits, then apply sigmoid optionally).
    import nvdiffrast.torch as dr

    dirs2 = _get_env_direction2(int(args.latlong_h), int(args.latlong_w), device="cuda")
    latlong2_logits = dr.texture(
        base.to(device="cuda")[None, ...],
        dirs2[None, ...].contiguous(),
        filter_mode="linear",
        boundary_mode="cube",
    )[0]
    latlong2 = torch.sigmoid(latlong2_logits) if args.value_mode == "sigmoid" else latlong2_logits
    latlong2_np = latlong2.detach().float().cpu().numpy()

    if latlong2_np.shape[-1] == 1:
        lat2_img = (np.clip(latlong2_np[..., 0], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    else:
        lat2_img = (np.clip(latlong2_np, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    lat2_path = save_dir / f"{prefix}_{args.value_mode}_latlong_envdir2.png"
    imageio.imwrite(lat2_path, lat2_img)
    print(f"Saved latlong (env_direction2): {lat2_path}")

    # Save orientation guide (which face is which + corner directions)
    _write_face_orientation_report(save_dir, prefix)
    print(f"Saved orientation: {save_dir / (prefix + '_orientation.txt')}")


if __name__ == "__main__":
    main()