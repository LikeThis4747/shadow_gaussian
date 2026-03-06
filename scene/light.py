import torch
import os  #my add: read_envmap
import imageio
import numpy as np
from . import renderutils as ru
from .light_utils import *
import nvdiffrast.torch as dr
import imageio
import numpy as np


def linear_to_srgb(linear):
    """Assumes `linear` is in [0, 1], see https://en.wikipedia.org/wiki/SRGB."""

    srgb0 = 323 / 25 * linear
    srgb1 = (211 * np.clip(linear,1e-4,255) ** (5 / 12) - 11) / 200
    return np.where(linear <= 0.0031308, srgb0, srgb1)

def inverse_sigmoid(x):
    return torch.log(x/(1-x))


def inverse_softplus(y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    #my add: env_HDR
    """Stable inverse of softplus.

    softplus(x) = log(1 + exp(x)) maps R -> (0, +inf)
    inverse_softplus(y) = log(exp(y) - 1)
    For large y, inverse_softplus(y) ~ y (avoid exp overflow).
    """
    y = torch.clamp(y, min=eps)
    # threshold chosen to avoid expm1 overflow while keeping accuracy
    return torch.where(y > 20.0, y, torch.log(torch.expm1(y)))

class EnvLight(torch.nn.Module):

    def __init__(self, path=None, device=None, scale=1.0, min_res=16, max_res=128, min_roughness=0.08, max_roughness=0.5, trainable=False, env_HDR: bool = False):
        super().__init__()
        self.device = device if device is not None else 'cuda' # only supports cuda
        self.scale = scale # scale of the hdr values
        self.min_res = min_res # minimum resolution for mip-map
        self.max_res = max_res # maximum resolution for mip-map
        self.min_roughness = min_roughness
        self.max_roughness = max_roughness
        self.trainable = trainable
        self.env_HDR = bool(env_HDR)  #my add: env_HDR

        # init an empty cubemap
        self.base = torch.nn.Parameter(
            torch.zeros(6, self.max_res, self.max_res, 3, dtype=torch.float32, device=self.device),
            requires_grad=self.trainable,
        )

        # initialize to match the old default output (~0.5) for fair comparison
        if path is None and self.env_HDR:
            #my add: env_HDR
            with torch.no_grad():
                self.base.data.fill_(float(inverse_softplus(torch.tensor(0.5, device=self.device)).item()))
        
        # try to load from file (.hdr or .exr)
        if path is not None:
            self.load(path)
        
        self.build_mips()


    def load(self, path):
        """
        Load an .hdr or .exr environment light map file and convert it to cubemap.
        """
        # # load latlong env map from file
        # image = imageio.imread(path)  # Load .hdr file
        # if image.dtype != np.float32:
        #     image = image.astype(np.float32) / 255.0  # Scale to [0,1] if not already in float
        # 从文件中加载图像
        #my add: read_envmap
        # Prefer OpenEXR for .exr to reliably read level0 (full resolution).
        # imageio/opencv plugin can sometimes return a lower mip level, causing blur.
        hdr_image = None
        path_str = str(path)
        if path_str.lower().endswith(".exr"):
            try:
                import OpenEXR  # type: ignore
                import Imath  # type: ignore

                f = OpenEXR.InputFile(path_str)
                header = f.header()
                dw = header["dataWindow"]
                width = int(dw.max.x - dw.min.x + 1)
                height = int(dw.max.y - dw.min.y + 1)

                pt = Imath.PixelType(Imath.PixelType.FLOAT)
                ch_names = set(header.get("channels", {}).keys())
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
                hdr_image = np.stack([r, g, b], axis=-1)
            except Exception as e:
                hdr_image = None
                print(f"[WARN] OpenEXR read failed for {path_str}, fallback to imageio: {e}")

        if hdr_image is None:
            # OpenCV EXR codec is often built but disabled by default.
            # Enable at runtime so imageio's opencv plugin can read .exr.
            os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
            hdr_image = imageio.imread(path_str)

        #my add: read_envmap
        # EXR might be loaded as float16/float64 depending on backend; convert to float32.
        # Do NOT normalize by 255 here; we want to preserve linear HDR values (>1).
        if isinstance(hdr_image, np.ndarray) and (hdr_image.dtype != np.float32):
            if np.issubdtype(hdr_image.dtype, np.floating):
                hdr_image = hdr_image.astype(np.float32, copy=False)
            else:
                # Unexpected for HDR EXR; keep raw numeric range.
                hdr_image = hdr_image.astype(np.float32, copy=False)

        #my add: read_envmap
        # If EXR has alpha channel, drop it.
        if isinstance(hdr_image, np.ndarray) and (hdr_image.ndim == 3) and (hdr_image.shape[-1] > 3):
            hdr_image = hdr_image[..., :3]

        #my add: read_envmap
        # Some GT envmaps are mirrored vs our direction2 convention; flip latlong horizontally.
        # Enable by setting: env.flip_latlong = True before calling load().
        if bool(getattr(self, "flip_latlong", False)):
            hdr_image = np.flip(hdr_image, axis=1).copy()
        
        #my add: read_envmap
        if not (isinstance(hdr_image, np.ndarray) and (hdr_image.dtype == np.float32)):
            raise ValueError(f"HDR image should be a float32 numpy array, got: {type(hdr_image)} dtype={getattr(hdr_image, 'dtype', None)}")

        if self.env_HDR:
            #my add: env_HDR
            # Keep linear HDR values (do NOT convert to srgb / clamp to [0,1]).
            image = torch.from_numpy(hdr_image).to(self.device) * self.scale
            image = torch.clamp(image, min=1e-6)
            image = inverse_softplus(image)
        else:
            ldr_image = linear_to_srgb(hdr_image)
            # 确保图像为浮点类型
            image = torch.from_numpy(ldr_image).to(self.device) *  self.scale
            image = torch.clamp(image, 0.001 , 1-0.001)
            image = inverse_sigmoid(image)

        # Convert from latlong to cubemap format
        cubemap = latlong_to_cubemap(image, [self.max_res, self.max_res], self.device)

        # Assign the cubemap to the base parameter
        self.base.data = cubemap 

    def build_mips(self, cutoff=0.99):
        """
        Build mip-maps for specular reflection based on cubemap.
        """
        self.specular = [self.base]
        while self.specular[-1].shape[1] > self.min_res:
            self.specular += [cubemap_mip.apply(self.specular[-1])]

        self.diffuse = ru.diffuse_cubemap(self.specular[-1])

        for idx in range(len(self.specular) - 1):
            roughness = (idx / (len(self.specular) - 2)) * (self.max_roughness - self.min_roughness) + self.min_roughness
            self.specular[idx] = ru.specular_cubemap(self.specular[idx], roughness, cutoff) 

        self.specular[-1] = ru.specular_cubemap(self.specular[-1], 1.0, cutoff)

    def get_mip(self, roughness):
        """
        Map roughness to mip level.
        """
        return torch.where(
            roughness < self.max_roughness, 
            (torch.clamp(roughness, self.min_roughness, self.max_roughness) - self.min_roughness) / (self.max_roughness - self.min_roughness) * (len(self.specular) - 2), 
            (torch.clamp(roughness, self.max_roughness, 1.0) - self.max_roughness) / (1.0 - self.max_roughness) + len(self.specular) - 2
        )
        

    def __call__(self, l, mode=None, roughness=None):
        """
        Query the environment light based on direction and roughness.
        """
        prefix = l.shape[:-1]
        if len(prefix) != 3:  # Reshape to [B, H, W, -1] if necessary
            l = l.reshape(1, 1, -1, l.shape[-1])
            if roughness is not None:
                roughness = roughness.reshape(1, 1, -1, 1)

        # nvdiffrast requires contiguous uv/direction (and tex/mips)
        l = l.contiguous()
        if roughness is not None:
            roughness = roughness.contiguous()

        if mode == "diffuse":
            # Diffuse lighting
            light = dr.texture(self.diffuse[None, ...].contiguous(), l, filter_mode='linear', boundary_mode='cube')
        elif mode == "pure_env":
            # Pure environment light (no mip-map)
            # light = dr.texture(self.base[None, ...], l, filter_mode='linear', boundary_mode='cube')

            # Pure environment light (no mip-map) 扩展以适应批量输入
            if l.dim() == 4:  # (B,H,W,3)
                B = l.shape[0]
                tex = self.base.unsqueeze(0)  # (1,6,128,128,3)
                if B > 1:
                    # 注意：expand 返回非连续视图，nvdiffrast 需要 contiguous
                    tex = tex.expand(B, -1, -1, -1, -1).contiguous()  # (B,6,128,128,3)
            else:
                # 之前的压平情况，保持原逻辑
                tex = self.base[None, ...]
            # nvdiffrast 要求 tex 与 uv/direction 连续
            tex = tex.contiguous()
            l = l.contiguous()
            light = dr.texture(tex, l, filter_mode='linear', boundary_mode='cube')
        else:
            # Specular lighting with mip-mapping
            miplevel = self.get_mip(roughness).contiguous()
            light = dr.texture(
                self.specular[0][None, ...].contiguous(), 
                l,
                mip=list(m[None, ...].contiguous() for m in self.specular[1:]), 
                mip_level_bias=miplevel[..., 0], 
                filter_mode='linear-mipmap-linear', 
                boundary_mode='cube'
            )

        light = light.view(*prefix, -1)

        #my add: env_HDR
        # - LDR mode: sigmoid -> (0,1)
        # - HDR mode: softplus -> (0,+inf)
        if self.env_HDR:
            return torch.nn.functional.softplus(light)
        return torch.sigmoid(light)


class EnvShadowMask(torch.nn.Module):
    """Single-channel learnable cubemap used for shadow mask rendering.

    This mimics `EnvLight(...).__call__(..., mode='pure_env')` sampling behavior.
    """

    def __init__(self, device=None, max_res=64, trainable=True):
        super().__init__()
        self.device = device if device is not None else 'cuda'
        self.max_res = int(max_res)
        self.trainable = bool(trainable)

        # (6, R, R, 1)
        self.base = torch.nn.Parameter(
            torch.zeros(6, self.max_res, self.max_res, 1, dtype=torch.float32, device=self.device),
            requires_grad=self.trainable,
        )

    def __call__(self, l, mode=None, roughness=None):
        prefix = l.shape[:-1]
        if len(prefix) != 3:
            l = l.reshape(1, 1, -1, l.shape[-1])

        if mode not in (None, 'pure_env'):
            raise ValueError(f"EnvShadowMask only supports mode='pure_env', got: {mode}")

        if l.dim() == 4:  # (B,H,W,3)
            B = l.shape[0]
            tex = self.base.unsqueeze(0)  # (1,6,R,R,1)
            if B > 1:
                tex = tex.expand(B, -1, -1, -1, -1).contiguous()
        else:
            tex = self.base[None, ...]

        tex = tex.contiguous()
        l = l.contiguous()

        # ===== DEBUG (removable) =====
        # Enable by: DEBUG_ENVMASK_CUBE=1
        # Prints which face dr.texture(boundary_mode='cube') samples for 6 axis directions
        # under this repo's cubemap convention (scene/light_utils.py::cube_to_dir).
        # This block does NOT modify `tex` and does not affect training outputs.
        # try:
        #     os_mod = __import__("os")
        #     debug_on = os_mod.environ.get("DEBUG_ENVMASK_CUBE", "0") == "1"
        # except Exception:
        #     debug_on = False
        # debug_on = True
        # if debug_on:
        #     self._dbg_envmask_cube_printed = True
        #     try:
        #         with torch.no_grad():
        #             # Face order must match cube_to_dir(s, gx, gy):
        #             # 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z
        #             face_names = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]

        #             def pick_face_and_xy(d: torch.Tensor):
        #                 # d: (3,) assumed normalized
        #                 x, y, z = float(d[0]), float(d[1]), float(d[2])
        #                 ax, ay, az = abs(x), abs(y), abs(z)
        #                 if ax >= ay and ax >= az:
        #                     m = ax if ax > 1e-12 else 1e-12
        #                     if x >= 0:
        #                         s = 0
        #                         gx = -z / m
        #                         gy = -y / m
        #                     else:
        #                         s = 1
        #                         gx = z / m
        #                         gy = -y / m
        #                 elif ay >= ax and ay >= az:
        #                     m = ay if ay > 1e-12 else 1e-12
        #                     if y >= 0:
        #                         s = 2
        #                         gx = x / m
        #                         gy = z / m
        #                     else:
        #                         s = 3
        #                         gx = x / m
        #                         gy = -z / m
        #                 else:
        #                     m = az if az > 1e-12 else 1e-12
        #                     if z >= 0:
        #                         s = 4
        #                         gx = x / m
        #                         gy = -y / m
        #                     else:
        #                         s = 5
        #                         gx = -x / m
        #                         gy = -y / m
        #                 return s, gx, gy

        #             def xy_to_pixel(gx: float, gy: float, res: int):
        #                 # approximate continuous pixel coords in [0, res-1]
        #                 u = (gx + 1.0) * 0.5 * (res - 1)
        #                 v = (gy + 1.0) * 0.5 * (res - 1)
        #                 return u, v

        #             B = int(tex.shape[0])
        #             R = int(tex.shape[2])
        #             print(f"[DEBUG_ENVMASK_CUBE] tex shape={tuple(tex.shape)} (B={B}, R={R})")
        #             # Probe directions (including (0,0,-1) asked)
        #             probe = torch.tensor(
        #                 [
        #                     [1.0, 0.0, 0.0],
        #                     [-1.0, 0.0, 0.0],
        #                     [0.0, 1.0, 0.0],
        #                     [0.0, -1.0, 0.0],
        #                     [0.0, 0.0, 1.0],
        #                     [0.0, 0.0, -1.0],
        #                 ],
        #                 device=tex.device,
        #                 dtype=torch.float32,
        #             )
        #             probe = probe / (probe.norm(dim=-1, keepdim=True) + 1e-12)

        #             # Verify actual face selection by sampling a synthetic face-id cubemap.
        #             # Use nearest to avoid interpolation.
        #             face_id_tex = torch.empty((1, 6, R, R, 1), device=tex.device, dtype=torch.float32)
        #             for s in range(6):
        #                 face_id_tex[0, s, :, :, 0] = float(s)
        #             face_id_tex = face_id_tex.contiguous()

        #             sampled_face_ids = dr.texture(
        #                 face_id_tex,
        #                 probe.view(1, 1, -1, 3).contiguous(),
        #                 filter_mode='nearest',
        #                 boundary_mode='cube',
        #             )[0, 0, :, 0].detach().cpu().numpy().tolist()

        #             # Also sample the real tex to show the actual values returned by dr.texture
        #             # for these directions.
        #             tex0 = tex[:1].contiguous()
        #             sampled_tex_nearest = dr.texture(
        #                 tex0,
        #                 probe.view(1, 1, -1, 3).contiguous(),
        #                 filter_mode='nearest',
        #                 boundary_mode='cube',
        #             )[0, 0, :, 0].detach().cpu().numpy().tolist()
        #             sampled_tex_linear = dr.texture(
        #                 tex0,
        #                 probe.view(1, 1, -1, 3).contiguous(),
        #                 filter_mode='linear',
        #                 boundary_mode='cube',
        #             )[0, 0, :, 0].detach().cpu().numpy().tolist()

        #             for i in range(6):
        #                 d = probe[i]
        #                 s, gx, gy = pick_face_and_xy(d)
        #                 u, v = xy_to_pixel(gx, gy, R)
        #                 sid = int(s)
        #                 sid_dr = float(sampled_face_ids[i])
        #                 print(
        #                     f"[DEBUG_ENVMASK_CUBE] dir={d.detach().cpu().numpy().tolist()} "
        #                     f"-> face={sid}({face_names[sid]}), gx={gx:+.3f}, gy={gy:+.3f}, "
        #                     f"pix(u={u:.2f}, v={v:.2f}); dr.texture(face_id)={sid_dr:.3f}; "
        #                     f"tex(nearest)={float(sampled_tex_nearest[i]):+.6f}; "
        #                     f"tex(linear)={float(sampled_tex_linear[i]):+.6f}"
        #                 )
        #     except Exception as e:
        #         print(f"[DEBUG_ENVMASK_CUBE] failed: {e}")
        # # ===== DEBUG END =====

        light = dr.texture(tex, l, filter_mode='linear', boundary_mode='cube')
        light = light.view(*prefix, -1)

        # Keep in [0,1]
        return torch.sigmoid(light)
