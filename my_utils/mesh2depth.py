import json
import numpy as np
import trimesh
import OpenEXR, Imath
from tqdm import tqdm
import cv2

# ============================================================
# EXR 保存（Z 通道）
# ============================================================
def save_exr(depth, path):
    h, w = depth.shape
    header = OpenEXR.Header(w, h)
    header['channels'] = {
        'Z': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
    }
    exr = OpenEXR.OutputFile(path, header)
    exr.writePixels({'Z': depth.astype(np.float32).tobytes()})
    exr.close()


# ============================================================
# 像素 → 射线（Blender / NeRF 相机，-Z forward）
# ============================================================
def generate_rays(H, W, fx, fy, cx, cy, c2w):
    i, j = np.meshgrid(np.arange(W), np.arange(H))

    dirs = np.stack([
        (i - cx) / fx,
        -(j - cy) / fy,
        -np.ones_like(i)
    ], axis=-1)

    # 单位化（非常重要）
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    rays_d = dirs @ c2w[:3, :3].T
    rays_o = np.broadcast_to(c2w[:3, 3], rays_d.shape)

    return rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)


# ============================================================
# 主程序
# ============================================================
def main():

    # ----------------------------
    # 参数
    # ----------------------------
    near_plane = 0.001
    far_plane  = 100.0
    batch_size = 50_000

    # ----------------------------
    # 加载 mesh
    # ----------------------------
    mesh = trimesh.load("mesh.ply", process=False)
    assert isinstance(mesh, trimesh.Trimesh)
    print("Ray backend:", type(mesh.ray).__name__)

    # ----------------------------
    # 相机参数
    # ----------------------------
    with open("transforms_train.json") as f:
        meta = json.load(f)

    H = int(meta["h"])
    W = int(meta["w"])
    fx = float(meta["fl_x"])
    fy = float(meta["fl_y"])
    cx = float(meta["cx"])
    cy = float(meta["cy"])

    # ----------------------------
    # 逐视角生成 depth
    # ----------------------------
    for vidx, frame in enumerate(meta["frames"]):
        print(f"\n=== View {vidx} ===")

        c2w = np.array(frame["transform_matrix"], dtype=np.float32)
        w2c = np.linalg.inv(c2w)

        rays_o, rays_d = generate_rays(H, W, fx, fy, cx, cy, c2w)
        N = rays_o.shape[0]

        depth = np.full(N, np.inf, dtype=np.float32)

        for i in tqdm(range(0, N, batch_size), desc="Ray casting"):
            ro = rays_o[i:i + batch_size]
            rd = rays_d[i:i + batch_size]

            loc, idx_ray, _ = mesh.ray.intersects_location(
                ro, rd, multiple_hits=False
            )

            if len(loc) == 0:
                continue

            # ray parameter t
            t = np.einsum('ij,ij->i', loc - ro[idx_ray], rd[idx_ray])

            valid = (t > near_plane) & (t < far_plane)
            if not np.any(valid):
                continue

            hit_idx = idx_ray[valid]
            pts_cam = (w2c[:3, :3] @ loc[valid].T + w2c[:3, 3:4]).T
            z = pts_cam[:, 2]          # Blender 相机坐标（前方为负）

            depth[i + hit_idx] = -z    # 转为正深度

        # ----------------------------
        # reshape & 统计
        # ----------------------------
        depth = depth.reshape(H, W)

        num_inf = np.isinf(depth).sum()
        total = depth.size
        print(f"INF pixels: {num_inf}/{total} ({num_inf/total*100:.2f}%)")

        finite = np.isfinite(depth)
        if np.any(finite):
            print(
                f"depth stats: "
                f"min={depth[finite].min():.4f}, "
                f"max={depth[finite].max():.4f}, "
                f"mean={depth[finite].mean():.4f}"
            )

        # ----------------------------
        # 保存
        # ----------------------------
        import os
        os.makedirs("gt_depth", exist_ok=True)
        save_exr(depth, f"gt_depth/{vidx:04d}.exr")

        # # PNG 仅作可视化（INF 拉到 0）
        # depth_vis = depth.copy()
        # depth_vis[~finite] = 0.0
        # depth_vis = (depth_vis / far_plane * 65535).astype(np.uint16)
        # cv2.imwrite(f"depth_{vidx:04d}.png", depth_vis)


if __name__ == "__main__":
    main()
