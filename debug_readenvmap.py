import os
import argparse

import numpy as np
import torch
import imageio

from scene.light import EnvLight


# my add: read_envmap
# This script debugs GT EXR envmap reading + latlong->cubemap conversion + resampling.
# It follows the same code paths as training:
# - imageio.imread(.exr)
# - optional horizontal flip (to match direction2 convention in this repo)
# - HDR branch: inverse_softplus on linear HDR -> latlong_to_cubemap -> sampling -> softplus


def _read_exr_level0_openexr(path: str) -> np.ndarray:
    """Read EXR level0 as float32 HxWx3 using OpenEXR.

    This avoids imageio/opencv sometimes returning a lower mip level.
    """
    import OpenEXR  # type: ignore
    import Imath  # type: ignore

    f = OpenEXR.InputFile(path)
    header = f.header()
    dw = header["dataWindow"]
    width = int(dw.max.x - dw.min.x + 1)
    height = int(dw.max.y - dw.min.y + 1)

    # Request float32 output regardless of stored HALF/FLOAT.
    pt = Imath.PixelType(Imath.PixelType.FLOAT)

    ch_names = set(header.get("channels", {}).keys())
    # Most HDRIs are RGB; accept lowercase too.
    candidates = [("R", "G", "B"), ("r", "g", "b")]
    rgb = None
    for r, g, b in candidates:
        if r in ch_names and g in ch_names and b in ch_names:
            rgb = (r, g, b)
            break
    if rgb is None:
        raise ValueError(f"EXR missing RGB channels, found: {sorted(ch_names)}")

    r = np.frombuffer(f.channel(rgb[0], pt), dtype=np.float32).reshape(height, width)
    g = np.frombuffer(f.channel(rgb[1], pt), dtype=np.float32).reshape(height, width)
    b = np.frombuffer(f.channel(rgb[2], pt), dtype=np.float32).reshape(height, width)
    img = np.stack([r, g, b], axis=-1)
    return img


def _read_latlong_hdr(path: str) -> np.ndarray:
    """Read HDR latlong (.exr or .hdr) as float32 HxWx3."""
    p = str(path)
    if p.lower().endswith(".exr"):
        try:
            img = _read_exr_level0_openexr(p)
            return img.astype(np.float32, copy=False)
        except Exception as e:
            print(f"[WARN] OpenEXR read failed, fallback to imageio.imread: {e}")

    # Fallback: imageio (may use opencv plugin).
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    img = imageio.imread(p)
    if isinstance(img, np.ndarray) and (img.dtype != np.float32):
        img = img.astype(np.float32, copy=False)
    if isinstance(img, np.ndarray) and (img.ndim == 3) and (img.shape[-1] > 3):
        img = img[..., :3]
    return img


def _tonemap_env_for_vis(x_hwc: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Match train_debug.py::_tonemap_env_for_vis (for PNG visualization only)."""
    x = x_hwc
    x = np.clip(x, 0.0, None)
    x = x * float(exposure)
    x = x / (1.0 + x)  # Reinhard
    x = np.power(x, 1.0 / 2.2)  # display gamma
    x = np.clip(x, 0.0, 1.0)
    return x


def _save_png(path: str, img_hwc_01: np.ndarray) -> None:
    arr = np.clip(img_hwc_01 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    imageio.imwrite(path, arr)


def _print_stats(name: str, x: np.ndarray) -> None:
    x = np.asarray(x)
    finite = np.isfinite(x)
    if not finite.all():
        x = x[finite]
    if x.size == 0:
        print(f"[{name}] empty")
        return
    p = np.percentile(x, [0.0, 50.0, 90.0, 99.0, 99.9, 100.0])
    print(
        f"[{name}] dtype={x.dtype} shape={tuple(x.shape)} "
        f"min={p[0]:.6g} med={p[1]:.6g} p90={p[2]:.6g} p99={p[3]:.6g} p99.9={p[4]:.6g} max={p[5]:.6g}"
    )


def _print_quality(name: str, x: np.ndarray) -> None:
    x = np.asarray(x)
    total = x.size
    if total == 0:
        return
    finite = np.isfinite(x)
    finite_ratio = float(finite.mean())
    neg_ratio = float((x < 0).mean()) if np.issubdtype(x.dtype, np.floating) else 0.0
    print(f"[{name}] finite_ratio={finite_ratio:.6f} neg_ratio={neg_ratio:.6f}")


def _find_single_exr(source_path: str) -> str:
    env_dir = os.path.join(source_path, "envmap")
    if not os.path.isdir(env_dir):
        raise FileNotFoundError(f"envmap folder not found: {env_dir}")
    exrs = [
        os.path.join(env_dir, f)
        for f in os.listdir(env_dir)
        if os.path.isfile(os.path.join(env_dir, f)) and f.lower().endswith(".exr")
    ]
    exrs.sort()
    if len(exrs) == 0:
        raise FileNotFoundError(f"no .exr found under: {env_dir}")
    if len(exrs) > 1:
        print(f"[WARN] multiple .exr found under {env_dir}, using first: {exrs[0]}")
    return exrs[0]


# Copied from scene/gaussian_model.py (keep identical).
def get_env_direction1(H: int, W: int, device: str = "cuda"):
    gy, gx = torch.meshgrid(
        torch.linspace(0.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=device),
        torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=device),
        indexing="ij",
    )
    sintheta, costheta = torch.sin(gy * np.pi), torch.cos(gy * np.pi)
    sinphi, cosphi = torch.sin(gx * np.pi), torch.cos(gx * np.pi)
    env_directions = torch.stack((sintheta * sinphi, costheta, -sintheta * cosphi), dim=-1)
    return env_directions


# Copied from scene/gaussian_model.py (keep identical).
def get_env_direction2(H: int, W: int, device: str = "cuda"):
    gx, gy = torch.meshgrid(
        torch.linspace(-torch.pi, torch.pi, W, device=device),
        torch.linspace(0, torch.pi, H, device=device),
        indexing="xy",
    )
    env_directions = torch.stack(
        (torch.sin(gy) * torch.cos(gx), torch.sin(gy) * torch.sin(gx), torch.cos(gy)),
        dim=-1,
    )
    return env_directions


def main() -> int:
    parser = argparse.ArgumentParser("debug_readenvmap")
    # my add: read_envmap
    # Default to the user's GT EXR path for quick debugging.
    parser.add_argument(
        "--exr_path",
        type=str,
        default="data/blender/diffuse/envmap/kloofendal_48d_partly_cloudy_puresky_2k.exr",
        help="Path to a single latlong HDR EXR envmap.",
    )
    parser.add_argument(
        "-s",
        "--source_path",
        type=str,
        default="",
        help="Dataset root (used only when --exr_path is empty; will search under <source_path>/envmap/*.exr).",
    )
    parser.add_argument("--H", type=int, default=512)
    parser.add_argument("--max_res", type=int, default=128)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--exposure", type=float, default=1.0)
    parser.add_argument("--out_dir", type=str, default="")
    args = parser.parse_args()

    # my add: read_envmap
    exr_path = str(getattr(args, "exr_path", "") or "").strip()
    if not exr_path:
        source_path = str(getattr(args, "source_path", "") or "").strip()
        if not source_path:
            raise ValueError("Please provide --exr_path or -s/--source_path")
        exr_path = _find_single_exr(source_path)

    out_dir = args.out_dir
    if not out_dir:
        base = os.path.splitext(os.path.basename(exr_path))[0]
        # Write into a stable directory (no timestamps) so repeated runs overwrite.
        out_dir = os.path.join("./output", f"debug_readenvmap_{base}")
    os.makedirs(out_dir, exist_ok=True)

    # --- A) EXR direct read (no cubemap conversion) ---
    raw = _read_latlong_hdr(exr_path)

    flipped = np.flip(raw, axis=1).copy()

    _print_stats("exr_raw", raw)
    _print_stats("exr_flipped", flipped)
    _print_quality("exr_raw", raw)
    _print_quality("exr_flipped", flipped)

    _save_png(os.path.join(out_dir, "exr_raw_tonemap.png"), _tonemap_env_for_vis(raw, exposure=args.exposure))
    _save_png(os.path.join(out_dir, "exr_flipped_tonemap.png"), _tonemap_env_for_vis(flipped, exposure=args.exposure))

    # --- B) Load into EnvLight (same as training), then resample to latlong via direction1/2 ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("This debug script expects CUDA (nvdiffrast).")

    with torch.no_grad():
        env = EnvLight(
            path=None,
            device=device,
            scale=float(args.scale),
            max_res=int(args.max_res),
            trainable=False,
            env_HDR=True,
        ).cuda()
        # mimic training: flip at read time
        setattr(env, "flip_latlong", True)
        env.load(exr_path)
        env.build_mips()
        env.trainable = False
        env.base.requires_grad_(False)

        H = int(args.H)
        W = H * 2
        dirs1 = get_env_direction1(H, W, device=device)
        dirs2 = get_env_direction2(H, W, device=device)

        env1 = env(dirs1, mode="pure_env").detach().float().cpu().numpy()
        env2 = env(dirs2, mode="pure_env").detach().float().cpu().numpy()

    _print_stats("resample_env1(direction1)", env1)
    _print_stats("resample_env2(direction2)", env2)
    _print_quality("resample_env1(direction1)", env1)
    _print_quality("resample_env2(direction2)", env2)

    _save_png(os.path.join(out_dir, "resample_env1_direction1_tonemap.png"), _tonemap_env_for_vis(env1, exposure=args.exposure))
    _save_png(os.path.join(out_dir, "resample_env2_direction2_tonemap.png"), _tonemap_env_for_vis(env2, exposure=args.exposure))

    print(f"\n[OK] wrote outputs to: {out_dir}")
    print(f"- EXR direct: exr_raw_tonemap.png, exr_flipped_tonemap.png")
    print(f"- Resampled:  resample_env1_direction1_tonemap.png, resample_env2_direction2_tonemap.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
