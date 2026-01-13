import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import imageio.v2 as imageio


FACE_NAMES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
FACE_TAGS = ["pX", "mX", "pY", "mY", "pZ", "mZ"]


_CUBE_NET_LAYOUT = {
    (0, 1): "+Y",
    (1, 0): "-X",
    (1, 1): "+Z",
    (1, 2): "+X",
    (1, 3): "-Z",
    (2, 1): "-Y",
}


def _configure_matplotlib_chinese_fonts():
    """Best-effort Matplotlib font config for Chinese labels on Linux.

    If no CJK font is installed, Matplotlib will fall back to its default
    and Chinese may show as tofu squares.
    """
    try:
        import matplotlib
        from matplotlib import font_manager
        from matplotlib.ft2font import FT2Font
    except Exception:
        return None

    # Allow minus sign and avoid unicode minus issues.
    try:
        matplotlib.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass

    # If your UI strings change, add the new Chinese characters here.
    required_chars = "应用选区清除重置渲染保存输出拖拽选择矩形已选个全黑"

    def _font_supports_chars(font_path: str) -> bool:
        try:
            ft = FT2Font(font_path)
            cmap = ft.get_charmap()
        except Exception:
            return False
        for ch in required_chars:
            if ch.strip() == "":
                continue
            if ord(ch) not in cmap:
                return False
        return True

    # Prefer well-known CJK font families, but verify by glyph coverage.
    preferred_markers = [
        "NotoSansCJK",
        "Noto Sans CJK",
        "SourceHanSans",
        "Source Han Sans",
        "WenQuanYi",
        "wqy",
        "DroidSansFallback",
        "AR PL",
        "SimHei",
        "YaHei",
        "PingFang",
    ]

    font_paths: List[str] = []
    try:
        font_paths = list(font_manager.findSystemFonts(fontext="ttf")) + list(
            font_manager.findSystemFonts(fontext="otf")
        )
    except Exception:
        font_paths = []

    # Reorder: likely CJK fonts first.
    def _score(p: str) -> int:
        lp = p.lower()
        s = 0
        for i, m in enumerate(preferred_markers):
            if m.lower() in lp:
                s += 100 - i
        return s

    font_paths = sorted(set(font_paths), key=_score, reverse=True)

    chosen_path = None
    # Avoid scanning an enormous font list; heuristic ordering should find CJK quickly.
    for p in font_paths[:300]:
        if _score(p) <= 0 and len(font_paths) > 300:
            # past the likely fonts
            break
        if _font_supports_chars(p):
            chosen_path = p
            break

    if chosen_path is not None:
        try:
            font_manager.fontManager.addfont(chosen_path)
        except Exception:
            pass

        try:
            prop = font_manager.FontProperties(fname=chosen_path)
            chosen_name = prop.get_name()
        except Exception:
            chosen_name = None

        if chosen_name:
            matplotlib.rcParams["font.sans-serif"] = [chosen_name, "DejaVu Sans"]
            matplotlib.rcParams["font.family"] = "sans-serif"
            print(f"[matplotlib] Using CJK font: {chosen_name} ({chosen_path})")
            return chosen_name
        else:
            print(f"[matplotlib] Using CJK font file: {chosen_path}")
            return chosen_path

    # No suitable CJK font found.
    print(
        "[matplotlib] WARN: No CJK font found that supports required Chinese glyphs. "
        "Install a Chinese font (e.g. Noto Sans CJK / WenQuanYi) to fix missing glyph warnings."
    )
    return None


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


def _build_cube_net_canvas_and_bounds(
    tiles: Dict[str, np.ndarray],
    sep: int = 1,
    sep_color: int | Tuple[int, int, int] = 128,
) -> Tuple[np.ndarray, Dict[str, Tuple[int, int, int, int]]]:
    """Build cube-net canvas and per-face bounds.

    Returns:
        canvas: uint8 image (H,W) or (H,W,3)
        bounds: dict face_name -> (x0, y0, w, h) in canvas pixel coords
    """
    sample = next(iter(tiles.values()))
    tile_h, tile_w = int(sample.shape[0]), int(sample.shape[1])
    is_rgb = sample.ndim == 3

    sep = max(0, int(sep))
    H = 3 * tile_h + 2 * sep
    W = 4 * tile_w + 3 * sep

    if not is_rgb:
        fill = int(sep_color) if not isinstance(sep_color, tuple) else int(sep_color[0])
        canvas = np.full((H, W), fill, dtype=np.uint8)
    else:
        fill = (
            np.array(sep_color, dtype=np.uint8)
            if isinstance(sep_color, tuple)
            else np.array([int(sep_color)] * 3, dtype=np.uint8)
        )
        canvas = np.empty((H, W, 3), dtype=np.uint8)
        canvas[...] = fill

    bounds: Dict[str, Tuple[int, int, int, int]] = {}
    for (r, c), name in _CUBE_NET_LAYOUT.items():
        tile = tiles[name]
        y0 = r * (tile_h + sep)
        x0 = c * (tile_w + sep)
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w, ...] = tile
        bounds[name] = (x0, y0, tile_w, tile_h)
    return canvas, bounds


def _cubemap_to_cube_net_uint8(
    cubemap: np.ndarray,
    value_mode: str = "sigmoid",
    lo_pct: float = 1.0,
    hi_pct: float = 99.0,
    sep: int = 1,
    sep_color: int | Tuple[int, int, int] = 128,
) -> Tuple[np.ndarray, Dict[str, Tuple[int, int, int, int]], float, float]:
    """Convert (6,R,R,C) float cubemap to a single cube-net uint8 canvas."""
    C = int(cubemap.shape[-1])
    if C not in (1, 3):
        raise ValueError(f"Unsupported channels: {C}")

    if value_mode == "sigmoid":
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = _robust_minmax(cubemap, lo_pct=lo_pct, hi_pct=hi_pct)

    tiles_by_name: Dict[str, np.ndarray] = {}
    for s in range(6):
        face = cubemap[s]
        if C == 1:
            img = _to_uint8(face[..., 0], vmin, vmax)
        else:
            img = _to_uint8(face, vmin, vmax)
        tiles_by_name[FACE_NAMES[s]] = img

    canvas, bounds = _build_cube_net_canvas_and_bounds(tiles_by_name, sep=sep, sep_color=sep_color)
    return canvas, bounds, float(vmin), float(vmax)


def _rect_intersection(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> Optional[Tuple[float, float, float, float]]:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    x0 = max(ax0, bx0)
    y0 = max(ay0, by0)
    x1 = min(ax1, bx1)
    y1 = min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _clamp_int(v: float, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, int(v))))


class InteractiveCubemapShadowDebugger:
    """Interactive editor for env_shadow_mask cubemap and shadow mask rendering.

    - Left: cube-net visualization of current cubemap.
    - Right: rendered shadow_mask for a fixed camera.
    - Drag on the left to add rectangles.
    - "Apply" sets selected rectangles to bright and everything else to dark.
    """

    def __init__(
        self,
        gaussians,
        scene,
        pipe,
        opt,
        dataset,
        cubemap_init: np.ndarray,
        ckpt_path: Optional[Path],
        ckpt_which: str,
        save_dir: Path,
        prefix: str,
        camera_idx: int,
        use_test: bool,
        eps: float = 1e-4,
    ):
        self.gaussians = gaussians
        self.scene = scene
        self.pipe = pipe
        self.opt = opt
        self.dataset = dataset

        self.ckpt_path = Path(ckpt_path) if ckpt_path is not None else None
        self.ckpt_which = str(ckpt_which)

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = str(prefix)
        self.camera_idx = int(camera_idx)
        self.use_test = bool(use_test)

        eps = float(eps)
        self.eps = max(1e-8, min(1e-2, eps))

        if cubemap_init.ndim != 4 or cubemap_init.shape[0] != 6:
            raise ValueError(f"cubemap_init must be (6,R,R,C), got {cubemap_init.shape}")
        if cubemap_init.shape[-1] != 1:
            raise ValueError(
                "This interactive tool currently targets env_shadow_mask (1-channel). "
                f"Got channels={cubemap_init.shape[-1]}"
            )

        self.R = int(cubemap_init.shape[1])
        self.cubemap = np.asarray(cubemap_init, dtype=np.float32).copy()  # (6,R,R,1), values in [0,1]
        self.cubemap_orig = self.cubemap.copy()

        self.selected_rects: List[Tuple[float, float, float, float]] = []
        self.rect_patches = []
        self.current_rect_patch = None
        self.start_point = None

        self.fig = None
        self.ax_env = None
        self.ax_shadow = None
        self.im_env = None
        self.im_shadow = None
        self.face_bounds: Dict[str, Tuple[int, int, int, int]] = {}

        self.env_canvas_hw: Optional[Tuple[int, int]] = None

        self.last_shadow_mask = None

    def _ensure_env_shadow_mask_on_model(self):
        import torch
        from scene.light import EnvShadowMask, inverse_sigmoid

        env = EnvShadowMask(device="cuda", max_res=int(self.R), trainable=False)
        target = torch.from_numpy(self.cubemap).to(device="cuda", dtype=torch.float32)
        target = target.clamp(min=self.eps, max=1.0 - self.eps)
        with torch.no_grad():
            env.base.copy_(inverse_sigmoid(target))
        self.gaussians.env_shadow_mask = env

    def _render_shadow_mask(self):
        import torch
        from gaussian_renderer import render_surfel

        cams = self.scene.getTestCameras() if self.use_test else self.scene.getTrainCameras()
        if not cams:
            raise RuntimeError("no cameras found")
        cam_idx = max(0, min(int(self.camera_idx), len(cams) - 1))
        viewpoint_cam = cams[cam_idx]

        bg_color = [1, 1, 1] if bool(self.dataset.white_background) else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        self._ensure_env_shadow_mask_on_model()

        with torch.no_grad():
            results = render_surfel(
                viewpoint_cam,
                self.gaussians,
                self.pipe,
                background,
                srgb=bool(getattr(self.opt, "srgb", False)),
                opt=self.opt,
            )
        shadow = results.get("shadow_mask", None)
        if shadow is None:
            raise RuntimeError(
                "shadow_mask not produced. Check: opt.lambda_shadow>0 and gaussians.ray_tracer is not None."
            )
        # shadow: (1,H,W)
        self.last_shadow_mask = shadow.detach().float().clamp(0.0, 1.0).cpu()
        return self.last_shadow_mask

    def _update_env_display(self):
        canvas, bounds, _vmin, _vmax = _cubemap_to_cube_net_uint8(
            self.cubemap,
            value_mode="sigmoid",
            sep=1,
            sep_color=128,
        )
        self.face_bounds = bounds
        self.env_canvas_hw = (int(canvas.shape[0]), int(canvas.shape[1]))
        if self.im_env is None:
            self.im_env = self.ax_env.imshow(canvas, cmap="gray", vmin=0, vmax=255, origin="upper")
            self.ax_env.set_title(f"env_shadow_mask cubemap (拖拽选择矩形)  已选 {len(self.selected_rects)} 个")
            self.ax_env.axis("off")
            # Keep data coords aligned to pixel edges so clamping is stable.
            h, w = self.env_canvas_hw
            self.ax_env.set_xlim(-0.5, w - 0.5)
            self.ax_env.set_ylim(h - 0.5, -0.5)
        else:
            self.im_env.set_data(canvas)
            self.ax_env.set_title(f"env_shadow_mask cubemap (拖拽选择矩形)  已选 {len(self.selected_rects)} 个")
        self.fig.canvas.draw_idle()

    def _update_shadow_display(self, shadow_mask_1hw):
        shadow = shadow_mask_1hw
        if shadow.ndim == 3 and shadow.shape[0] == 1:
            shadow = shadow[0]
        shadow_img = (shadow.numpy() * 255.0 + 0.5).astype(np.uint8)
        if self.im_shadow is None:
            self.im_shadow = self.ax_shadow.imshow(shadow_img, cmap="gray", vmin=0, vmax=255, origin="upper")
            self.ax_shadow.set_title(f"shadow_mask (cam={int(self.camera_idx)})")
            self.ax_shadow.axis("off")
        else:
            self.im_shadow.set_data(shadow_img)
            self.ax_shadow.set_title(f"shadow_mask (cam={int(self.camera_idx)})")
        self.fig.canvas.draw_idle()

    def _clear_selection_patches(self):
        for p in list(self.rect_patches):
            try:
                p.remove()
            except Exception:
                pass
        self.rect_patches.clear()
        if self.current_rect_patch is not None:
            try:
                self.current_rect_patch.remove()
            except Exception:
                pass
            self.current_rect_patch = None

    def clear_selections(self, _event=None):
        self.selected_rects.clear()
        self._clear_selection_patches()
        self._update_env_display()

    def load_cubemap(self, _event=None):
        """Load env_shadow_mask cubemap from checkpoint into GUI.

        This is intended to match debug_cubemap.py behavior for visualization:
        cubemap = sigmoid(base) in value space.
        """
        if self.ckpt_path is None:
            print("[interactive] 没有 checkpoint 路径，无法加载")
            return
        try:
            import torch
        except Exception as e:
            print(f"[interactive] torch import failed: {e}")
            return

        base, msg = _load_cubemap_from_checkpoint(self.ckpt_path, which=self.ckpt_which)
        print(f"[interactive] {msg}")
        if base is None:
            print("[interactive] 加载失败")
            return

        cubemap_np = torch.sigmoid(base).detach().float().cpu().numpy()  # (6,R,R,1)

        if cubemap_np.ndim != 4 or cubemap_np.shape[0] != 6 or cubemap_np.shape[-1] != 1:
            print(f"[interactive] cubemap shape 不支持: {cubemap_np.shape}")
            return

        # Allow resolution change (R may differ from current).
        self.R = int(cubemap_np.shape[1])
        self.cubemap = np.asarray(cubemap_np, dtype=np.float32).copy()
        self.cubemap_orig = self.cubemap.copy()

        self.clear_selections(None)
        print(f"[interactive] 已从 checkpoint 加载 cubemap, R={self.R}")

    def set_all_black(self, _event=None):
        self.cubemap[...] = self.eps
        self.clear_selections(None)

    def apply_selections(self, _event=None):
        if len(self.selected_rects) == 0:
            print("[interactive] 没有选区，忽略 apply")
            return

        # Build a new cubemap: dark everywhere, bright in selected rectangles.
        new_map = np.full_like(self.cubemap, self.eps, dtype=np.float32)

        # Convert each selection (canvas space) into face-local pixel ranges.
        for rect in self.selected_rects:
            rx0, ry0, rx1, ry1 = rect
            if rx1 <= rx0 or ry1 <= ry0:
                continue
            for face_name, (fx0, fy0, fw, fh) in self.face_bounds.items():
                face_rect = (float(fx0), float(fy0), float(fx0 + fw), float(fy0 + fh))
                inter = _rect_intersection((rx0, ry0, rx1, ry1), face_rect)
                if inter is None:
                    continue
                ix0, iy0, ix1, iy1 = inter
                # map to face-local [0,fw) / [0,fh)
                lx0 = _clamp_int(math.floor(ix0 - fx0), 0, fw)
                lx1 = _clamp_int(math.ceil(ix1 - fx0), 0, fw)
                ly0 = _clamp_int(math.floor(iy0 - fy0), 0, fh)
                ly1 = _clamp_int(math.ceil(iy1 - fy0), 0, fh)
                if lx1 <= lx0 or ly1 <= ly0:
                    continue
                s = FACE_NAMES.index(face_name)
                new_map[s, ly0:ly1, lx0:lx1, 0] = 1.0 - self.eps

        self.cubemap = new_map
        self._update_env_display()
        print(f"[interactive] 已应用 {len(self.selected_rects)} 个选区到 cubemap")

    def render_now(self, _event=None):
        print("[interactive] 开始渲染 shadow_mask...")
        shadow = self._render_shadow_mask()
        self._update_shadow_display(shadow)
        print("[interactive] 渲染完成")

    def save_outputs(self, _event=None):
        # Save current cubemap and latest shadow mask (if available).
        self.save_dir.mkdir(parents=True, exist_ok=True)
        cubemap_path = self.save_dir / f"{self.prefix}_edited_cubemap.npy"
        np.save(cubemap_path, self.cubemap.astype(np.float32))
        print(f"[interactive] Saved cubemap: {cubemap_path}")

        if self.last_shadow_mask is not None:
            shadow_path = self.save_dir / f"{self.prefix}_edited_shadow_mask.png"
            x = self.last_shadow_mask
            if x.ndim == 3 and x.shape[0] == 1:
                x = x[0]
            img = (x.numpy() * 255.0 + 0.5).astype(np.uint8)
            imageio.imwrite(shadow_path, img)
            print(f"[interactive] Saved shadow_mask: {shadow_path}")
        else:
            print("[interactive] 没有可保存的 shadow_mask（请先 Render）")

    def _setup_env_interaction(self):
        import matplotlib.patches as patches

        def _event_to_data_xy(event) -> Optional[Tuple[float, float]]:
            """Return (x,y) in ax_env data coordinates.

            Important: event.xdata/ydata becomes None when the cursor is outside axes
            (e.g. near the bottom buttons). In that case, we convert from display
            coordinates (event.x/event.y) to data space.
            """
            if event is None:
                return None
            if getattr(event, "xdata", None) is not None and getattr(event, "ydata", None) is not None:
                return float(event.xdata), float(event.ydata)
            if self.ax_env is None:
                return None
            if getattr(event, "x", None) is None or getattr(event, "y", None) is None:
                return None
            try:
                x_d, y_d = self.ax_env.transData.inverted().transform((float(event.x), float(event.y)))
            except Exception:
                return None
            return float(x_d), float(y_d)

        def _clamp_to_canvas(x: float, y: float) -> Tuple[float, float]:
            hw = self.env_canvas_hw
            if hw is None:
                return x, y
            h, w = hw
            # imshow default pixel edge coords are [-0.5, w-0.5] and [-0.5, h-0.5]
            x = float(np.clip(x, -0.5, w - 0.5))
            y = float(np.clip(y, -0.5, h - 0.5))
            return x, y

        def on_press(event):
            if event.inaxes != self.ax_env:
                return
            xy = _event_to_data_xy(event)
            if xy is None:
                return
            x0, y0 = _clamp_to_canvas(*xy)
            self.start_point = (x0, y0)
            if self.current_rect_patch is not None:
                try:
                    self.current_rect_patch.remove()
                except Exception:
                    pass
            self.current_rect_patch = None

        def on_motion(event):
            if self.start_point is None:
                return
            xy = _event_to_data_xy(event)
            if xy is None:
                return
            if event.button != 1:
                return
            x0, y0 = self.start_point
            x1, y1 = _clamp_to_canvas(*xy)
            x_min, x_max = (min(x0, x1), max(x0, x1))
            y_min, y_max = (min(y0, y1), max(y0, y1))
            w = x_max - x_min
            h = y_max - y_min
            if self.current_rect_patch is not None:
                try:
                    self.current_rect_patch.remove()
                except Exception:
                    pass
            self.current_rect_patch = patches.Rectangle(
                (x_min, y_min),
                w,
                h,
                linewidth=2,
                edgecolor="red",
                facecolor="none",
                alpha=0.7,
            )
            self.ax_env.add_patch(self.current_rect_patch)
            self.fig.canvas.draw_idle()

        def on_release(event):
            if self.start_point is None:
                return
            xy = _event_to_data_xy(event)
            if xy is None:
                self.start_point = None
                return
            x0, y0 = self.start_point
            x1, y1 = _clamp_to_canvas(*xy)
            x_min, x_max = (min(x0, x1), max(x0, x1))
            y_min, y_max = (min(y0, y1), max(y0, y1))
            if (x_max - x_min) > 1.0 and (y_max - y_min) > 1.0:
                self.selected_rects.append((x_min, y_min, x_max, y_max))

                # Replace current red patch with a green confirmed patch
                if self.current_rect_patch is not None:
                    try:
                        self.current_rect_patch.remove()
                    except Exception:
                        pass
                    self.current_rect_patch = None

                confirmed = patches.Rectangle(
                    (x_min, y_min),
                    x_max - x_min,
                    y_max - y_min,
                    linewidth=2,
                    edgecolor="green",
                    facecolor="none",
                    alpha=0.8,
                )
                self.ax_env.add_patch(confirmed)
                self.rect_patches.append(confirmed)
                self._update_env_display()
            else:
                # too small
                if self.current_rect_patch is not None:
                    try:
                        self.current_rect_patch.remove()
                    except Exception:
                        pass
                    self.current_rect_patch = None
                self.fig.canvas.draw_idle()

            self.start_point = None

        self.fig.canvas.mpl_connect("button_press_event", on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", on_motion)
        self.fig.canvas.mpl_connect("button_release_event", on_release)

    def start(self):
        # Configure fonts BEFORE importing pyplot so TkAgg picks it up cleanly.
        _configure_matplotlib_chinese_fonts()
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        self.fig = plt.figure(figsize=(14, 7))
        self.ax_env = self.fig.add_subplot(1, 2, 1)
        self.ax_shadow = self.fig.add_subplot(1, 2, 2)

        self._update_env_display()
        self._setup_env_interaction()

        # Buttons
        # [left, bottom, width, height] in figure coordinates
        ax_apply = plt.axes([0.06, 0.02, 0.12, 0.05])
        ax_clear = plt.axes([0.20, 0.02, 0.12, 0.05])
        ax_reset = plt.axes([0.34, 0.02, 0.12, 0.05])
        ax_black = plt.axes([0.48, 0.02, 0.12, 0.05])
        ax_render = plt.axes([0.62, 0.02, 0.12, 0.05])
        ax_save = plt.axes([0.76, 0.02, 0.12, 0.05])

        btn_apply = Button(ax_apply, "应用选区")
        btn_clear = Button(ax_clear, "清除选区")
        btn_reset = Button(ax_reset, "加载 cubemap")
        btn_black = Button(ax_black, "全黑")
        btn_render = Button(ax_render, "渲染 shadow")
        btn_save = Button(ax_save, "保存输出")

        btn_apply.on_clicked(self.apply_selections)
        btn_clear.on_clicked(self.clear_selections)
        btn_reset.on_clicked(self.load_cubemap)
        btn_black.on_clicked(self.set_all_black)
        btn_render.on_clicked(self.render_now)
        btn_save.on_clicked(self.save_outputs)

        # Render once initially so right panel isn't empty.
        try:
            shadow = self._render_shadow_mask()
            self._update_shadow_display(shadow)
        except Exception as e:
            print(f"[interactive] 初始渲染失败: {e}")

        plt.tight_layout(rect=[0, 0.08, 1, 1])
        plt.show()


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
    # First pass: detect whether user wants interactive shadow debugging.
    pre = argparse.ArgumentParser(add_help=False)

    # Default ON: `python debug_cubemap2.py` pops the GUI.
    # Can be disabled via `--no_interactive_shadow`.
    if hasattr(argparse, "BooleanOptionalAction"):
        pre.add_argument(
            "--interactive_shadow",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Enable/disable interactive GUI (default: enabled)",
        )
    else:
        # Fallback for older Python: default enabled; allow disabling with --no_interactive_shadow.
        pre.add_argument("--interactive_shadow", action="store_true", default=True)
        pre.add_argument("--no_interactive_shadow", action="store_false", dest="interactive_shadow")

    # pre.add_argument("--output_dir", type=str, default="output/snake/snake-1226_1205_cubemap64")
    pre.add_argument("--output_dir", type=str, default="output/snake/snake-0106_2037_edge16")

    pre_args, _unknown = pre.parse_known_args()

    if bool(getattr(pre_args, "interactive_shadow", False)):
        # Interactive mode: reuse the real shadow render path, only swapping env_shadow_mask.
        try:
            import torch
        except Exception as e:
            raise RuntimeError(f"torch import failed: {e}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")

        from arguments import ModelParams, OptimizationParams, PipelineParams, get_combined_args
        from scene import Scene, GaussianModel

        parser = argparse.ArgumentParser(description="Interactive cubemap editor for shadow mask debugging")
        lp = ModelParams(parser)
        op = OptimizationParams(parser)
        pp = PipelineParams(parser)

        parser.set_defaults(model_path=str(getattr(pre_args, "output_dir", "")))

        if hasattr(argparse, "BooleanOptionalAction"):
            parser.add_argument(
                "--interactive_shadow",
                action=argparse.BooleanOptionalAction,
                default=True,
                help="Enable/disable interactive GUI (default: enabled)",
            )
        else:
            parser.add_argument("--interactive_shadow", action="store_true", default=True)
            parser.add_argument("--no_interactive_shadow", action="store_false", dest="interactive_shadow")

        parser.add_argument("--output_dir", type=str, default=str(getattr(pre_args, "output_dir", "")), help="Alias of --model_path")

        parser.add_argument("--checkpoint", type=str, default="chkpnt20000.pth")
        parser.add_argument(
            "--which",
            type=str,
            default="env_shadow_mask",
            choices=["env_shadow_mask"],
            help="Interactive mode currently edits env_shadow_mask only",
        )
        parser.add_argument("--save_dir", type=str, default=None, help="Default: model_path/visualize")

        parser.add_argument("--mesh_iter", type=int, default=None, help="Iteration id for mesh ply test_XXXXXX.ply")
        parser.add_argument("--mesh_ply", type=str, default=None, help="Explicit mesh ply path")
        parser.add_argument("--camera_idx", type=int, default=12)
        parser.add_argument("--use_test", action="store_true")
        parser.add_argument("--eps", type=float, default=1e-4, help="Clamp for 0/1 env values")

        if hasattr(argparse, "BooleanOptionalAction"):
            parser.add_argument(
                "--start_black",
                action=argparse.BooleanOptionalAction,
                default=True,
                help="Start interactive env_shadow_mask from all-black (default: enabled)",
            )
        else:
            parser.add_argument("--start_black", action="store_true", default=True)
            parser.add_argument("--no_start_black", action="store_false", dest="start_black")

        args = get_combined_args(parser)

        # Respect legacy --output_dir
        if getattr(args, "output_dir", None) not in (None, ""):
            args.model_path = str(getattr(args, "output_dir"))

        model_path = Path(getattr(args, "model_path", ""))
        if not model_path.exists():
            raise FileNotFoundError(f"model_path not found: {model_path}")

        # Runtime default: if not specified, save to <model_path>/visualize
        if getattr(args, "save_dir", None) in (None, ""):
            args.save_dir = str(model_path / "visualize")

        # Patch-back critical dataset args from cfg_args (same approach as debug_shadow_render)
        repo_root = Path(__file__).resolve().parent
        cfg_path = model_path / "cfg_args"
        cfg_ns = None
        if cfg_path.exists():
            try:
                from argparse import Namespace

                cfg_ns = eval(cfg_path.read_text(), {"Namespace": Namespace})
            except Exception as e:
                print(f"[debug_cubemap2] WARN: failed to eval cfg_args: {cfg_path} ({e})")

        argv = set(sys.argv[1:])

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
            if _not_provided("--eval"):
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
            if not src.is_absolute():
                src = (repo_root / src).resolve()
            if (not src.exists()) and ("/data/origin/" in str(src)):
                src2 = Path(str(src).replace("/data/origin/", "/origin/")).resolve()
                src = src2 if src2.exists() else src
            if (not src.exists()) and ("/data/ref_real/" in str(src)):
                src2 = Path(str(src).replace("/data/ref_real/", "/ref_real/")).resolve()
                src = src2 if src2.exists() else src
            setattr(args, "source_path", str(src))

        # Build dataset/scene/gaussians same as training.
        dataset = lp.extract(args)
        pipe = pp.extract(args)
        opt = op.extract(args)

        # Force-enable shadow renderer.
        opt.lambda_shadow = float(getattr(opt, "lambda_shadow", 0.0))
        if opt.lambda_shadow <= 0:
            opt.lambda_shadow = 0.1
        if not hasattr(opt, "n_samples_shadow"):
            opt.n_samples_shadow = 128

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

        scene = Scene(dataset, gaussians, shuffle=False)
        gaussians.training_setup(opt)

        ckpt_path = Path(str(getattr(args, "checkpoint", "")))
        if not ckpt_path.is_absolute():
            ckpt_path = model_path / ckpt_path
        if not ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
        model_params, ckpt_iter = torch.load(ckpt_path, weights_only=False)
        gaussians.restore(model_params, opt)

        # Build raytracer from mesh ply
        mesh_ply_arg = getattr(args, "mesh_ply", None)
        mesh_iter_arg = getattr(args, "mesh_iter", None)
        mesh_iter = -1
        if mesh_ply_arg is not None:
            mesh_ply = Path(mesh_ply_arg)
            if not mesh_ply.is_absolute():
                mesh_ply = model_path / mesh_ply
            if not mesh_ply.exists():
                raise FileNotFoundError(f"mesh_ply not found: {mesh_ply}")
            import open3d as o3d

            mesh = o3d.io.read_triangle_mesh(str(mesh_ply))
            gaussians.update_mesh(mesh)
        else:
            # try test_XXXXXX.ply near ckpt iter, else latest
            def _find_latest_test_ply(mp: Path) -> Optional[Tuple[Path, int]]:
                cands = sorted(mp.glob("test_*.ply"))
                if not cands:
                    return None
                best = cands[-1]
                try:
                    it = int(best.stem.split("_")[-1])
                except Exception:
                    it = -1
                return best, it

            mesh_iter = int(mesh_iter_arg) if mesh_iter_arg is not None else int(ckpt_iter)
            ply_guess = model_path / f"test_{mesh_iter:06d}.ply"
            if not ply_guess.exists():
                latest = _find_latest_test_ply(model_path)
                if latest is None:
                    raise FileNotFoundError(
                        f"no mesh ply found. tried {ply_guess} and no test_*.ply in {model_path}"
                    )
                ply_guess, mesh_iter = latest
            gaussians.load_mesh_from_ply(str(model_path), int(mesh_iter))

        if getattr(gaussians, "ray_tracer", None) is None:
            raise RuntimeError("gaussians.ray_tracer is None; mesh/raytracer build failed")

        # Load env_shadow_mask cubemap values from checkpoint
        base, msg = _load_cubemap_from_checkpoint(ckpt_path, which="env_shadow_mask")
        print(msg)
        if base is None:
            raise RuntimeError(msg)
        cubemap_init = torch.sigmoid(base).detach().float().cpu().numpy()  # (6,R,R,1)

        # Default behavior: start from all-black, then paint white regions.
        if bool(getattr(args, "start_black", True)):
            cubemap_init[...] = float(getattr(args, "eps", 1e-4))

        save_dir = Path(getattr(args, "save_dir"))
        prefix = f"interactive_shadow_ckpt{ckpt_path.stem}_cam{int(getattr(args, 'camera_idx', 0)):03d}"

        # Start GUI
        dbg = InteractiveCubemapShadowDebugger(
            gaussians=gaussians,
            scene=scene,
            pipe=pipe,
            opt=opt,
            dataset=dataset,
            cubemap_init=cubemap_init,
            ckpt_path=ckpt_path,
            ckpt_which=str(getattr(args, "which", "env_shadow_mask")),
            save_dir=save_dir,
            prefix=prefix,
            camera_idx=int(getattr(args, "camera_idx", 0)),
            use_test=bool(getattr(args, "use_test", False)),
            eps=float(getattr(args, "eps", 1e-4)),
        )
        dbg.start()
        return

    # Non-interactive mode: keep original visualization tool behavior.
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="output/snake/snake-0106_2037_edge16")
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
    if args.value_mode == "sigmoid":
        cubemap = torch.sigmoid(base)
    else:
        cubemap = base

    cubemap_np = cubemap.detach().float().cpu().numpy()

    raw_path = save_dir / f"{prefix}_{args.value_mode}_cubemap.npy"
    np.save(raw_path, cubemap_np.astype(np.float32))
    print(f"Saved raw cubemap: {raw_path}")

    vmin, vmax, grid_path = _save_faces_and_grid(
        cubemap_np,
        out_dir=save_dir,
        prefix=prefix,
        value_mode=args.value_mode,
        lo_pct=float(args.lo_pct),
        hi_pct=float(args.hi_pct),
    )
    print(f"Saved faces+cube-net: {grid_path} (vmin={vmin:.6f}, vmax={vmax:.6f})")

    latlong = cubemap_to_latlong(cubemap.to(device="cuda"), (int(args.latlong_h), int(args.latlong_w)), device="cuda")
    latlong_np = latlong.detach().float().cpu().numpy()

    if latlong_np.shape[-1] == 1:
        lat_img = (np.clip(latlong_np[..., 0], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    else:
        lat_img = (np.clip(latlong_np, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    lat_path = save_dir / f"{prefix}_{args.value_mode}_latlong.png"
    imageio.imwrite(lat_path, lat_img)
    print(f"Saved latlong: {lat_path}")

    _write_face_orientation_report(save_dir, prefix)
    print(f"Saved orientation: {save_dir / (prefix + '_orientation.txt')}")


if __name__ == "__main__":
    main()