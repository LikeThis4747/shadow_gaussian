import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import imageio.v2 as imageio

import torch
import nvdiffrast.torch as dr

def probe_cubemap_face_order(res=8, device="cuda"):
    # tex: (1, 6, H, W, C)  (注意 batch 维)
    tex = torch.zeros((1, 6, res, res, 1), device=device, dtype=torch.float32)
    for i in range(6):
        tex[0, i, :, :, 0] = float(i)  # face i 整面填 i

    # 6个标准方向：+X,-X,+Y,-Y,+Z,-Z
    dirs = torch.tensor([
        [ 1, 0, 0],
        [-1, 0, 0],
        [ 0, 1, 0],
        [ 0,-1, 0],
        [ 0, 0, 1],
        [ 0, 0,-1],
    ], device=device, dtype=torch.float32).view(1, 6, 1, 3)  # (1,N,1,3)

    out = dr.texture(tex.contiguous(), dirs.contiguous(), filter_mode="nearest", boundary_mode="cube")
    # out: (1, 6, 1, 1)
    face_ids = out.view(-1).detach().cpu().tolist()
    return face_ids


def _build_uv_cubemap(res: int, device: str = "cuda") -> torch.Tensor:
    """Return cubemap where each face encodes (u,v,face_id) as RGB.

    Shape: (1, 6, res, res, 3)
    u,v in [0,1]. face_id in [0,1].
    """
    tex = torch.empty((1, 6, res, res, 3), device=device, dtype=torch.float32)
    # gx,gy in [-1,1] at pixel centers.
    gy, gx = torch.meshgrid(
        torch.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res, device=device),
        torch.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res, device=device),
        indexing="ij",
    )
    u = (gx + 1.0) * 0.5
    v = (gy + 1.0) * 0.5
    for s in range(6):
        tex[0, s, :, :, 0] = u
        tex[0, s, :, :, 1] = v
        tex[0, s, :, :, 2] = float(s) / 5.0
    return tex


def _draw_marker_rgb(img: np.ndarray, px: int, py: int, color=(255, 0, 0), r: int = 4) -> np.ndarray:
    """Draw a small cross marker into an RGB uint8 image."""
    out = img.copy()
    h, w = out.shape[:2]
    for dx in range(-r, r + 1):
        x = px + dx
        if 0 <= x < w and 0 <= py < h:
            out[py, x, :] = np.array(color, dtype=np.uint8)
    for dy in range(-r, r + 1):
        y = py + dy
        if 0 <= px < w and 0 <= y < h:
            out[y, px, :] = np.array(color, dtype=np.uint8)
    return out


def _inv_project_to_plus_x_face(direction_xyz: Tuple[float, float, float]) -> Tuple[float, float]:
    """Given direction (x,y,z) with +X major axis, compute (gx,gy) on +X face.

    This matches scene/light_utils.py::cube_to_dir for s=0 (+X):
      dir = normalize([1, -gy, -gx]).
    Inverse for a direction with |x| major axis and x>0:
      gx = -z/|x|, gy = -y/|x|.
    """
    x, y, z = direction_xyz
    ax, ay, az = abs(x), abs(y), abs(z)
    if not (ax >= ay and ax >= az and x > 0):
        raise ValueError(f"direction is not on +X face (need x>0 and |x| major): got (x,y,z)={direction_xyz}")
    m = ax if ax > 0 else 1e-8
    gx = -z / m
    gy = -y / m
    return float(gx), float(gy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--x", type=float, default=1.0)
    parser.add_argument("--y", type=float, default=-0.6)
    parser.add_argument("--z", type=float, default=-0.8)
    parser.add_argument("--res", type=int, default=256)
    parser.add_argument("--out_dir", type=str, default="debug_dr")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = str(args.device)
    if device == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA not available")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    direction = (float(args.x), float(args.y), float(args.z))
    gx, gy = _inv_project_to_plus_x_face(direction)
    u = (gx + 1.0) * 0.5
    v = (gy + 1.0) * 0.5

    # Pixel coordinate on a res x res face.
    px = int(np.clip(round(u * (args.res - 1)), 0, args.res - 1))
    py = int(np.clip(round(v * (args.res - 1)), 0, args.res - 1))

    print("[input] direction (x,y,z) =", direction)
    print("[+X inv] gx, gy =", (gx, gy), "  (expected: right/down if gx>0, gy>0)")
    print("[+X inv] u, v =", (u, v), "  pixel(x,y)=", (px, py))

    # 1) Face order sanity check.
    face_order = probe_cubemap_face_order(res=8, device=device)
    print("[dr.texture] face order for dirs [+X,-X,+Y,-Y,+Z,-Z] => tex indices:", face_order)

    # 2) Build UV-coded cubemap and sample with dr.texture.
    uv_tex = _build_uv_cubemap(int(args.res), device=device)
    d = torch.tensor(direction, device=device, dtype=torch.float32)
    d = d / (torch.norm(d) + 1e-8)
    d = d.view(1, 1, 1, 3).contiguous()

    sampled = dr.texture(uv_tex.contiguous(), d, filter_mode="linear", boundary_mode="cube")
    sampled = sampled.view(-1).detach().cpu().numpy()
    print("[dr.texture] sampled (u,v,face_id_norm) =", sampled.tolist())

    # 3) Save the +X face signal image and overlay marker.
    #    We visualize the +X face (index 0) from uv_tex: R=u, G=v, B=0.
    plus_x = uv_tex[0, 0].detach().cpu().numpy()  # (res,res,3)
    plus_x_img = np.zeros((args.res, args.res, 3), dtype=np.uint8)
    plus_x_img[..., 0] = np.clip(plus_x[..., 0] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    plus_x_img[..., 1] = np.clip(plus_x[..., 1] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    plus_x_img[..., 2] = 0

    plus_x_marked = _draw_marker_rgb(plus_x_img, px=px, py=py, color=(255, 0, 0), r=6)
    out_path = out_dir / "plus_x_face_uv_with_marker.png"
    imageio.imwrite(out_path, plus_x_marked)
    print("[save] +X face UV signal with marker:", str(out_path))

    # Helpful interpretation.
    print("\n[interpretation]")
    print("- +X face: right is gx>0 => u>0.5, down is gy>0 => v>0.5")
    print("- Your dir has y<0,z<0 so (-y)>0,(-z)>0 => should land in bottom-right on +X face")


if __name__ == "__main__":
    main()