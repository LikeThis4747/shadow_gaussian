import json
import numpy as np
import trimesh
import cv2
from tqdm import tqdm
from pathlib import Path

# -----------------------------------
# 参数
# -----------------------------------
MESH_PATH = "data/blender/reflect/points3d.ply"
TRANSFORMS_JSON = "data/blender/reflect/transforms_train.json"
OUT_DIR = "data/blender/reflect/normal"


NEAR = 0.00001
FAR = 1000.0

Path(OUT_DIR).mkdir(exist_ok=True)

# -----------------------------------
# 1. 加载 mesh
# -----------------------------------
mesh = trimesh.load(MESH_PATH, force='mesh')
mesh.remove_unreferenced_vertices()

# trimesh 的 ray intersector：优先使用 pyembree（速度快），若不可用则回退到 ray_triangle 或 mesh.ray
try:
    ray_engine = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
except Exception:
    try:
        ray_engine = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    except Exception:
        # 最后回退到 mesh.ray（功能上兼容 intersects_location）
        ray_engine = mesh.ray

# -----------------------------------
# 2. 读取 transforms_train.json
# -----------------------------------
with open(TRANSFORMS_JSON, 'r') as f:
    meta = json.load(f)
# -----------------------------------
# 从 json 读取分辨率（别硬编码）
# -----------------------------------
W = int(meta["w"])
H = int(meta["h"])
cx = meta["cx"]
cy = meta["cy"]
fl_x = meta["fl_x"]
fl_y = meta["fl_y"]

frames = meta["frames"]

# -----------------------------------
# 3. 生成像素射线（camera space）
# -----------------------------------
i, j = np.meshgrid(np.arange(W), np.arange(H))

dirs_cam = np.stack([
    (i - cx) / fl_x,
    -(j - cy) / fl_y,
    -np.ones_like(i)
], axis=-1)

dirs_cam = dirs_cam / np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
dirs_cam = dirs_cam.reshape(-1, 3)
dirs_cam = - dirs_cam

# -----------------------------------
# 4. 遍历每一帧
# -----------------------------------
for idx, frame in enumerate(tqdm(frames)):
    c2w = np.array(frame["transform_matrix"], dtype=np.float32)

    R = c2w[:3, :3]
    t = c2w[:3, 3]

    # ⚠️ Blender / NeRF 常见坑：方向要反
    rays_d = -(dirs_cam @ R.T)
    rays_o = np.broadcast_to(t, rays_d.shape)

    # -----------------------------------
    # 5. Ray-Mesh 求交
    # -----------------------------------
    locations, index_ray, index_tri = ray_engine.intersects_location(
        rays_o,
        rays_d,
        multiple_hits=False
    )

    normal_img = np.zeros((H * W, 3), dtype=np.float32)

    if len(index_ray) > 0:
        tri_normals = mesh.face_normals[index_tri]

        # world space normal（单位化）
        tri_normals = tri_normals / np.linalg.norm(tri_normals, axis=1, keepdims=True)

        # -----------------------------
        # 保证法线朝向视线（锐角）
        # -----------------------------
        # rays_d[index_ray] shape: (N_hit, 3)
        # dot should be 1D (N_hit,), not (N_hit,1), so squeeze the summed result
        dot = np.sum(tri_normals * rays_d[index_ray], axis=1)
        tri_normals[dot > 0] *= -1

        # 保存到图片
        normal_img[index_ray] = tri_normals

    # -----------------------------------
    # 6. reshape + 映射到 [0,1]
    # -----------------------------------
    normal_img = normal_img.reshape(H, W, 3)

    normal_01 = (normal_img + 1.0) * 0.5
    normal_01 = np.clip(normal_01, 0.0, 1.0)

    normal_png = (normal_01 * 255).astype(np.uint8)

    out_path = Path(OUT_DIR) / f"{idx:04d}.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(normal_png, cv2.COLOR_RGB2BGR))

print("World-space normal PNG export finished.")
