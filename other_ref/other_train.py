#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import os


import matplotlib.pyplot as plt
import os
import numpy as np
from typing import cast
from scene.light import LightMLPBase, LightMLP1D
import subprocess
import random
cmd = 'nvidia-smi -q -d Memory |grep -A4 GPU|grep Used'
result = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE).stdout.decode().split('\n')
os.environ['CUDA_VISIBLE_DEVICES']=str(np.argmin([int(x.split()[2]) for x in result[:-1]]))
os.system('echo $CUDA_VISIBLE_DEVICES')
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import math


import torch
import torchvision
import json
import wandb
import time
from os import makedirs
import shutil, pathlib
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as tf
import contextlib
# from lpipsPyTorch import lpips
import lpips
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import prefilter_voxel, render, network_gui, get_cam_pos, get_world_pos
from renderer_indirect_nRand import render_irradiance_simple
from test_render_irradiance_simple import compute_and_save_irradiance

from renderer_specular_transport import compute_and_save_specular_transport
# Precompute helpers (moved to separate module)
from precompute_flashBRDF import (
    precompute_indirect_flash,
    load_cached_diff,
    load_cached_spec,
    ensure_precomp_for_iter,
    precompute_direct_flash_from_files,
)

import open3d as o3d
from utils.mesh_utils import GaussianExtractor, post_process_mesh

import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr, linear2srgb, srgb2linear
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from text_to_image.train_text_to_image import my_main
import imageio.v2 as imageio

import cv2

# Global caches for specular precompute interpolation
spec_L0_cache = {}
spec_L1_cache = {}
rough_bins_tensor = torch.tensor([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], device="cuda")


def _interp_spec(cam_idx: int, rough_map: torch.Tensor):
    """Interpolate precomputed spec transport L0/L1 for a given roughness map.

    rough_map: [1,H,W] or [H,W], values in [0,1]. Returns (L0,H,W),(L1,H,W) in linear domain or (None,None) if missing.
    """
    if cam_idx not in spec_L0_cache or cam_idx not in spec_L1_cache:
        return None, None
    L0_list = spec_L0_cache[cam_idx]
    L1_list = spec_L1_cache[cam_idx]
    if len(L0_list) != 6 or len(L1_list) != 6:
        return None, None
    # Stack to [6,3,H,W] on device
    L0_stack = torch.stack(L0_list, dim=0)  # [6,3,H,W]
    L1_stack = torch.stack(L1_list, dim=0)  # [6,3,H,W]

    rough = rough_map.to(L0_stack.device)
    if rough.dim() == 3 and rough.shape[0] == 1:
        rough = rough.squeeze(0)
    rough = torch.clamp(rough, 0.0, 1.0)
    H, W = rough.shape[-2], rough.shape[-1]
    rough_flat = rough.reshape(-1)

    # Find lower/upper bin indices
    idx_hi = torch.searchsorted(rough_bins_tensor, rough_flat, right=False)
    idx_hi = torch.clamp(idx_hi, 0, len(rough_bins_tensor) - 1)
    idx_lo = torch.clamp(idx_hi - 1, 0, len(rough_bins_tensor) - 1)
    # Ensure hi >= lo
    idx_hi = torch.maximum(idx_hi, idx_lo)

    bins_lo = rough_bins_tensor[idx_lo]
    bins_hi = rough_bins_tensor[idx_hi]
    denom = torch.clamp(bins_hi - bins_lo, min=1e-6)
    t = (rough_flat - bins_lo) / denom

    # Flatten stacks to gather: [6,3,N] -> [6,N,3]
    N = rough_flat.numel()
    L0_flat = L0_stack.view(6, 3, -1).permute(0, 2, 1)  # [6,N,3]
    L1_flat = L1_stack.view(6, 3, -1).permute(0, 2, 1)  # [6,N,3]

    idx_lo_exp = idx_lo.view(1, N, 1).expand(1, N, 3)
    idx_hi_exp = idx_hi.view(1, N, 1).expand(1, N, 3)

    L0_lo = torch.gather(L0_flat, 0, idx_lo_exp)[0]  # [N,3]
    L0_hi = torch.gather(L0_flat, 0, idx_hi_exp)[0]
    L1_lo = torch.gather(L1_flat, 0, idx_lo_exp)[0]
    L1_hi = torch.gather(L1_flat, 0, idx_hi_exp)[0]

    t_exp = t.view(N, 1)
    L0_interp = (1.0 - t_exp) * L0_lo + t_exp * L0_hi
    L1_interp = (1.0 - t_exp) * L1_lo + t_exp * L1_hi

    L0_interp = L0_interp.permute(1, 0).view(3, H, W)
    L1_interp = L1_interp.permute(1, 0).view(3, H, W)
    return L0_interp, L1_interp

try:
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(cv2.LOG_LEVEL_SILENT)
    elif hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass
import OpenEXR
import Imath
from arguments.args import dm_args

_exr_export_warned = False

def save_exr_with_fallback(path: str, array, logger=None) -> str:
    """Try to write EXR using Python OpenEXR bindings; on failure save as NPY.

    This function intentionally does NOT attempt to use OpenCV/imageio backends
    for EXR because those may rely on OpenCV builds without EXR support.
    """
    global _exr_export_warned
    arr = np.asarray(array, dtype=np.float32)

    # Prefer direct OpenEXR Python bindings
    try:
        import OpenEXR as _OpenEXR
        import Imath as _Imath
        FLOAT = _Imath.PixelType(_Imath.PixelType.FLOAT)

        # Ensure path ends with .exr
        out_path = str(path)
        if not out_path.lower().endswith('.exr'):
            out_path = out_path + '.exr'

        # Normalize array to (H, W, C) where C is 1 or 3
        if arr.ndim == 2:
            H, W = arr.shape
            header = _OpenEXR.Header(W, H)
            header['channels'] = {'R': _Imath.Channel(FLOAT)}
            exr = _OpenEXR.OutputFile(out_path, header)
            exr.writePixels({'R': arr.astype(np.float32).tobytes()})
        elif arr.ndim == 3 and arr.shape[2] in (1, 3):
            H, W, C = arr.shape
            header = _OpenEXR.Header(W, H)
            if C == 1:
                header['channels'] = {'R': _Imath.Channel(FLOAT)}
                exr = _OpenEXR.OutputFile(out_path, header)
                exr.writePixels({'R': arr[:, :, 0].astype(np.float32).tobytes()})
            else:
                header['channels'] = {'R': _Imath.Channel(FLOAT), 'G': _Imath.Channel(FLOAT), 'B': _Imath.Channel(FLOAT)}
                exr = _OpenEXR.OutputFile(out_path, header)
                R = arr[:, :, 0].astype(np.float32).tobytes()
                G = arr[:, :, 1].astype(np.float32).tobytes()
                B = arr[:, :, 2].astype(np.float32).tobytes()
                exr.writePixels({'R': R, 'G': G, 'B': B})
        else:
            raise ValueError(f"Unsupported EXR array shape: {arr.shape}")

        return out_path

    except Exception as exc:
        # Fallback: save numpy file. Keep warning behavior minimal.
        fallback_path = str(path[:-4] + '.npy') if str(path).lower().endswith('.exr') else str(path) + '.npy'
        np.save(fallback_path, arr)
        if not _exr_export_warned:
            msg = f"EXR export via OpenEXR bindings failed, wrote {fallback_path} instead."
            if logger is not None:
                logger.warning(msg + f" ({exc})")
            else:
                print(msg)
            _exr_export_warned = True
        return fallback_path

# torch.set_num_threads(32)
lpips_fn = lpips.LPIPS(net='vgg').to('cuda')

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
    print("found tf board")
except ImportError:
    TENSORBOARD_FOUND = False
    print("not found tf board")

def saveRuntimeCode(dst: str) -> None:
    additionalIgnorePatterns = ['.git', '.gitignore']
    ignorePatterns = set()
    ROOT = '.'
    with open(os.path.join(ROOT, '.gitignore')) as gitIgnoreFile:
        for line in gitIgnoreFile:
            if not line.startswith('#'):
                if line.endswith('\n'):
                    line = line[:-1]
                if line.endswith('/'):
                    line = line[:-1]
                ignorePatterns.add(line)
    ignorePatterns = list(ignorePatterns)
    for additionalPattern in additionalIgnorePatterns:
        ignorePatterns.append(additionalPattern)

    log_dir = pathlib.Path(__file__).parent.resolve()


    shutil.copytree(log_dir, dst, ignore=shutil.ignore_patterns(*ignorePatterns))
    
    print('Backup Finished!')


def _tensor_to_numpy(tensor: torch.Tensor):
    if tensor is None:
        return None
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def _dump_module_state(module: torch.nn.Module, prefix: str):
    payload = {}
    if module is None:
        return payload
    for key, value in module.state_dict().items():
        payload[f"{prefix}__{key}"] = _tensor_to_numpy(value)
    return payload


def _load_module_state(module: torch.nn.Module, prefix: str, blob: dict, device: torch.device):
    if module is None:
        return
    state_dict = module.state_dict()
    new_state = {}
    for key, ref in state_dict.items():
        np_key = f"{prefix}__{key}"
        if np_key not in blob:
            continue
        arr = blob[np_key]
        tensor = torch.from_numpy(arr).to(device=device)
        # Preserve dtype/device if ref is a tensor
        try:
            if isinstance(ref, torch.Tensor):
                tensor = tensor.to(dtype=ref.dtype, device=ref.device if hasattr(ref, 'device') else device)
        except Exception:
            pass
        new_state[key] = tensor
    if new_state:
        module.load_state_dict(new_state)


def save_gaussian_npz_snapshot(export_dir: str, iteration: int, gaussians: GaussianModel, reference_camera=None, logger=None) -> str:
    os.makedirs(export_dir, exist_ok=True)
    snapshot_dir = os.path.join(export_dir, "gaussians_npz")
    os.makedirs(snapshot_dir, exist_ok=True)
    iter_tag = f"{iteration:06d}" if isinstance(iteration, int) and iteration >= 0 else "latest"
    npz_path = os.path.join(snapshot_dir, f"gaussians_{iter_tag}.npz")

    payload = {
        "meta_iteration": np.array([iteration], dtype=np.int64),
        "meta_version": np.array([1], dtype=np.int32),
        "feat_dim": np.array([gaussians.feat_dim], dtype=np.int32),
        "feat_albedo_dim": np.array([gaussians.feat_albedo_dim], dtype=np.int32),
        "feat_rm_dim": np.array([gaussians.feat_rm_dim], dtype=np.int32),
        "n_offsets": np.array([gaussians.n_offsets], dtype=np.int32),
    }

    tensor_fields = {
        "anchor": gaussians._anchor,
        "offset": gaussians._offset,
        "scaling": gaussians._scaling,
        "rotation": gaussians._rotation,
        "scaling_offsets": gaussians._scaling_offsets,
        "rotation_offsets": gaussians._rotation_offsets,
        "opacity": gaussians._opacity,
        "anchor_feat": gaussians._anchor_feat,
        "anchor_feat_albedo": gaussians._anchor_feat_albedo,
        "anchor_feat_rm": gaussians._anchor_feat_rm,
        "max_radii2D": gaussians.max_radii2D,
    }

    if hasattr(gaussians, 'light_intensity') and gaussians.light_intensity is not None:
        tensor_fields["light_intensity"] = gaussians.light_intensity

    for key, tensor in tensor_fields.items():
        arr = _tensor_to_numpy(tensor)
        if arr is not None:
            payload[key] = arr

    payload.update(_dump_module_state(gaussians.mlp_opacity, "mlp_opacity"))
    payload.update(_dump_module_state(gaussians.mlp_color, "mlp_color"))
    payload.update(_dump_module_state(gaussians.mlp_albedo, "mlp_albedo"))
    payload.update(_dump_module_state(gaussians.mlp_rm, "mlp_rm"))
    payload.update(_dump_module_state(gaussians.mlp_light_intensity, "mlp_light_intensity"))

    if getattr(gaussians, 'use_feat_bank', False):
        payload.update(_dump_module_state(getattr(gaussians, 'mlp_feature_bank', None), "mlp_feature_bank"))
    if getattr(gaussians, 'appearance_dim', 0) > 0 and getattr(gaussians, 'embedding_appearance', None) is not None:
        payload.update(_dump_module_state(gaussians.embedding_appearance, "embedding_appearance"))

    np.savez_compressed(npz_path, **payload)
    if logger is not None:
        logger.info(f"Gaussian参数已保存到 {npz_path}")
    else:
        print(f"Gaussian参数已保存到 {npz_path}")
    return npz_path


def load_gaussian_npz_snapshot(npz_path: str, gaussians: GaussianModel, logger=None):
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"找不到指定的npz快照: {npz_path}")
    with np.load(npz_path, allow_pickle=True) as data_file:
        blob = {key: data_file[key] for key in data_file.files}

    device = gaussians._anchor.device if isinstance(gaussians._anchor, torch.Tensor) else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _assign_parameter(attr_name: str, key: str):
        if key not in blob:
            return
        ref = getattr(gaussians, attr_name, None)
        tensor = torch.from_numpy(blob[key]).to(device=device)
        if isinstance(ref, torch.Tensor):
            tensor = tensor.to(dtype=ref.dtype)
        setattr(gaussians, attr_name, torch.nn.Parameter(tensor))

    _assign_parameter('_anchor', 'anchor')
    _assign_parameter('_offset', 'offset')
    _assign_parameter('_scaling', 'scaling')
    _assign_parameter('_rotation', 'rotation')
    _assign_parameter('_scaling_offsets', 'scaling_offsets')
    _assign_parameter('_rotation_offsets', 'rotation_offsets')
    _assign_parameter('_opacity', 'opacity')
    _assign_parameter('_anchor_feat', 'anchor_feat')
    _assign_parameter('_anchor_feat_albedo', 'anchor_feat_albedo')
    _assign_parameter('_anchor_feat_rm', 'anchor_feat_rm')

    if 'light_intensity' in blob:
        light = torch.from_numpy(blob['light_intensity']).to(device=device)
        gaussians.light_intensity = torch.nn.Parameter(light)
    if 'max_radii2D' in blob:
        gaussians.max_radii2D = torch.from_numpy(blob['max_radii2D']).to(device=device)

    _load_module_state(gaussians.mlp_opacity, 'mlp_opacity', blob, device)
    _load_module_state(gaussians.mlp_color, 'mlp_color', blob, device)
    _load_module_state(gaussians.mlp_albedo, 'mlp_albedo', blob, device)
    _load_module_state(gaussians.mlp_rm, 'mlp_rm', blob, device)
    _load_module_state(gaussians.mlp_light_intensity, 'mlp_light_intensity', blob, device)

    if getattr(gaussians, 'use_feat_bank', False):
        _load_module_state(getattr(gaussians, 'mlp_feature_bank', None), 'mlp_feature_bank', blob, device)
    if getattr(gaussians, 'appearance_dim', 0) > 0 and getattr(gaussians, 'embedding_appearance', None) is not None:
        _load_module_state(gaussians.embedding_appearance, 'embedding_appearance', blob, device)

    resume_iter = int(blob.get('meta_iteration', np.array([-1], dtype=np.int64))[0])
    if logger is not None:
        logger.info(f"已从 {npz_path} 恢复Gaussian参数，起始迭代：{resume_iter}")
    else:
        print(f"已从 {npz_path} 恢复Gaussian参数，起始迭代：{resume_iter}")
    return resume_iter


def training(dataset, opt, pipeline, dataset_name, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, wandb=None, logger=None, ply_path=None, gaussian_resume_path=None, save_gaussians_npz=False):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    tb_writer_loss = SummaryWriter(log_dir=f"runs/{dataset_name}")
    gaussians = GaussianModel(dataset.feat_dim, dataset.feat_albedo_dim, dataset.feat_rm_dim, dataset.n_offsets, dataset.voxel_size, dataset.update_depth, dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank, 
                              dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist, dataset.add_color_dist)
    # 这里必须确保输入进来的是先noflash 再flash
    if checkpoint:
        scene = Scene(dataset, gaussians, ply_path=ply_path, load_iteration=-1, shuffle=False)
    else:
        scene = Scene(dataset, gaussians, ply_path=ply_path, shuffle=False)

    resume_iter = None
    if gaussian_resume_path:
        if logger:
            logger.info(f"尝试从 {gaussian_resume_path} 恢复Gaussian npz快照")
        try:
            resume_iter = load_gaussian_npz_snapshot(gaussian_resume_path, gaussians, logger)
        except Exception as exc:
            if logger:
                logger.error(f"加载npz快照失败: {exc}")
            raise

    if resume_iter is not None and resume_iter > 0:
        first_iter = resume_iter

    if checkpoint and gaussian_resume_path and logger:
        logger.warning("同时指定checkpoint与npz快照，checkpoint的内容会覆盖npz中迭代计数")

    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint, map_location="cuda", weights_only=False)
        gaussians.restore(model_params, opt)

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    view_idx_map = {id(v): i for i, v in enumerate(scene.getTrainCameras())}
    diffuse_cache = {}
    global spec_L0_cache, spec_L1_cache
    spec_L0_cache.clear()
    spec_L1_cache.clear()

    # Cached irradiance/spec loading and ensure helper functions have been moved to
    # `precompute_useflash.py`. Use those centralized helpers instead of local
    # nested definitions.

    if resume_iter is not None and resume_iter >= opt.iterations_useflash:
        ensure_precomp_for_iter(resume_iter, dataset, scene, gaussians, pipeline, view_idx_map, diffuse_cache, spec_L0_cache, spec_L1_cache, extract_mesh_snapshot, logger)
    first_iter += 1
    # 记录loss历史
    loss_dict = {
        "Total Loss": [],
        "L1 Loss": [],
        "SSIM Loss": [],
        "Scaling Reg": [],
        "Normal Loss": [],
        "Normal Gt Loss": [],
        "Dist Loss": [],
        "Albedo Loss": [],
        # "Roughness Loss": [],
        # "Metallic Loss": [],
    }

    light_mlp = LightMLP1D().cuda()
    
    for iteration in range(first_iter, opt.iterations + 1):
        gaussians.optimizer.zero_grad(set_to_none = False)       
        gaussians.optimizer_light_intensity.zero_grad(set_to_none=False)       
        # network gui not available in scaffold-gs yet
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipeline.convert_SHs_python, pipeline.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipeline, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)
        gaussians.update_intensity_learn_rate(iteration)

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        bg_color = [random.uniform(0.1, 1), random.uniform(0.1, 1), random.uniform(0.1, 1)]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
   
        # Pick a random Camera
        isDetach = False
        
        if dataset.flash == False:
            if not viewpoint_stack:
                viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        else:
            # 如果启用闪光灯，则 iterations_useflash 之前使用 nonflash 约束几何
            # iterations_useflash 之后使用 flash 约束材质
            viewpoint_stack = scene.getTrainCameras().copy()
            if opt.iterations_useflash > 0 and iteration <= opt.iterations_useflash:
                nonflash_num = scene.getNonFlashNum()
                viewpoint_cam = viewpoint_stack.pop(randint(0, nonflash_num-1))
            else:
                nonflash_num = scene.getNonFlashNum()
                flash_num = scene.getFlashNum()
                isDetach = True
                viewpoint_cam = viewpoint_stack.pop(randint(nonflash_num, len(viewpoint_stack)-1))

        # Render
        if (iteration - 1) == debug_from:
            pipeline.debug = True
        
        voxel_visible_mask = prefilter_voxel(viewpoint_cam, gaussians, pipeline,background)
        retain_grad = (iteration < opt.update_until and iteration >= 0)

        render_pkg = render(viewpoint_cam, gaussians, pipeline, background, visible_mask=voxel_visible_mask, retain_grad=retain_grad, isDetach=isDetach) 
        

        image, viewspace_point_tensor, visibility_filter, offset_selection_mask, radii, scaling, opacity = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["selection_mask"], render_pkg["radii"], render_pkg["scaling"], render_pkg["neural_opacity"]


        # 如果是flash图片，给渲染结果加上flashlight_defer，并叠加间接光照（使用缓存的irradiance，一次加载）
        if iteration > opt.iterations_useflash:
            flashlight_defer = render_pkg.get("flashlight_defer", None)

            cam_idx = view_idx_map.get(id(viewpoint_cam), None)
            flashlight_diff = diffuse_cache.get(cam_idx, None)
            albedo_lin = render_pkg.get("albedo", None)
            metallic_lin = render_pkg.get("metallic", None)
            roughness_lin = render_pkg.get("roughness", None)
            attenuation = render_pkg.get("attenuation", None)
            mlp_intensity = render_pkg.get("mlp_intensity", None)

            image_linear = srgb2linear(image)
            
            if flashlight_diff is not None and albedo_lin is not None and metallic_lin is not None:
                flashlight_diff = flashlight_diff.to(image_linear.device) * albedo_lin * (1.0 - metallic_lin) * mlp_intensity / attenuation
                image_linear += flashlight_diff

            # Specular precomputed part
            if cam_idx is not None and roughness_lin is not None and albedo_lin is not None and metallic_lin is not None:
                L0_s, L1_s = _interp_spec(cam_idx, roughness_lin)
                if L0_s is not None and L1_s is not None:
                    ks = albedo_lin * metallic_lin + 0.04 * (1.0 - metallic_lin)
                    flashlight_spec = ks * L0_s.to(image_linear.device) + L1_s.to(image_linear.device)
                    image_linear += flashlight_spec

            image = linear2srgb(image_linear)
        
        # TODO 要不转c+c_flash，要不就是转gt_image 到linear
        gt_image = viewpoint_cam.original_image.cuda()

        # 仅对flash视角记录 flash_expect
        # if hasattr(viewpoint_cam, 'isFlash') and viewpoint_cam.isFlash:
        #     flash_expect = torch.clamp(srgb2linear(gt_image) - srgb2linear(image), 0.0, 1.0)
        Ll1 = l1_loss(image, gt_image)
        ssim_loss = (1.0 - ssim(image, gt_image))
        scaling_reg = scaling.prod(dim=1).mean()
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * ssim_loss + 0.01 * scaling_reg
        if iteration == 1000:
            torchvision.utils.save_image(gt_image, 'output/gt_image.png')
            torchvision.utils.save_image(image, 'output/render_image.png')
        
        #  loss = w * loss
        # print(f"gt_iamge.min: {gt_image.min().item()}")
        albedo = render_pkg["albedo"] if "albedo" in render_pkg else None
        roughness = render_pkg["roughness"] if "roughness" in render_pkg else None
        metallic = render_pkg["metallic"] if "metallic" in render_pkg else None
        # normal_vis = render_pkg["normal_vis"] if "normal_vis" in render_pkg else None
        flashlight_defer = render_pkg["flashlight_defer"] if "flashlight_defer" in render_pkg else None

        gt_albedo = viewpoint_cam.albedo.cuda()
        gt_roughness = viewpoint_cam.roughness.cuda() # 确保这两个是一维的
        gt_metallic = viewpoint_cam.metallic.cuda()
        gt_normal = viewpoint_cam.normal.cuda()
    
        # TODO 只对isFlash = False 的 albedo加loss
        # if hasattr(viewpoint_cam, 'isFlash') and viewpoint_cam.isFlash == True:
        #     albedo_loss = torch.zeros_like(Ll1)
        # else:
        #     albedo_loss = l1_loss(albedo, gt_albedo)
        
        # albedo_loss = 1 - ssim(albedo, gt_albedo)
        # loss += albedo_loss * opt.lambda_albedo # TODO 原来是0.1 / 0.005

        # roughness_loss = l1_loss(roughness, gt_roughness)
        # loss += roughness_loss * 0.2

        # metallic_loss = l1_loss(metallic, gt_metallic)
        # loss += metallic_loss * 0.2

        # regularization
        lambda_normal = opt.lambda_normal if iteration > opt.iterations_normal else 0.0
        lambda_gt_normal = opt.lambda_gt_normal if iteration > opt.iterations_normal else 0.0
        lambda_dist = opt.lambda_dist if iteration > opt.iterations_dist else 0.0

        render_dist = render_pkg["render_dist"]
        render_normal  = render_pkg['render_normal']
        surf_normal = render_pkg['surf_normal']
        normal_cam = render_pkg['normal_cam']
        normal_loss = torch.tensor(0.0, device="cuda")
        normal_gt_loss = torch.tensor(0.0, device="cuda")
        # TODO 给normal loss中的每个像素的loss加个权重，如果像素对应的光线和normal的夹角接近90度（cos接近很小接近0），则降低权重
        normal_error = (1 - (render_normal * surf_normal).sum(dim=0))[None]
        normal_loss = lambda_normal * (normal_error).mean()

        # render_normal_vis = (normal_cam + 1.0) * 0.5
        # render_normal_vis = render_normal_vis.clamp(0.0, 1.0)

        # gt_normal, normal_cam: [3, H, W]
        gt_normal = gt_normal * 2.0 - 1.0
        gt_normal = torch.nn.functional.normalize(gt_normal, dim=0) 
        normal_cam = torch.nn.functional.normalize(normal_cam, dim=0)
        render_normal = torch.nn.functional.normalize(render_normal, dim=0) 

        # 求Normal World GT 的loss
        normal_gt_error = (1 - (render_normal * gt_normal).sum(dim=0))[None]
        
        # tem_normal = (render_normal + 1.0) / 2.0
        # tem_gt_normal = (gt_normal + 1.0) / 2.0
        # tem_surf_normal = (surf_normal + 1.0) / 2.0
        # tem_cam_normal = (normal_cam + 1.0) / 2.0
        # # 保存一张tem_normal到output/render_normal_debug.png（只保存第一帧
        
        # torchvision.utils.save_image(tem_normal.clamp(0.0, 1.0).cpu(), 'output/render_normal_debug.png')
        # torchvision.utils.save_image(tem_gt_normal.clamp(0.0, 1.0).cpu(), 'output/gt_normal_debug.png')
        # torchvision.utils.save_image(tem_surf_normal.clamp(0.0, 1.0).cpu(), 'output/surf_normal_debug.png')
        # torchvision.utils.save_image(tem_cam_normal.clamp(0.0, 1.0).cpu(), 'output/cam_normal_debug.png')
        # input("Normal images saved. Press Enter to continue...")

        # 求Normal Cam GT 的loss
        # normal_gt_error = (1 - (normal_cam * gt_normal).sum(dim=0))[None]

        normal_gt_loss = lambda_gt_normal * (normal_gt_error).mean()
        # loss += normal_gt_loss
        
        dist_loss = lambda_dist * (render_dist).mean()
        loss = loss + normal_loss + dist_loss 
        # 记录loss到 loss_history
        # 每n步执行一次保存loss，n默认100
        loss_save_interval = getattr(opt, 'loss_save_interval', 100)

        # 每n步保存一下loss
        if iteration % loss_save_interval == 0:
            loss_dict["Total Loss"].append(loss.item())
            loss_dict["L1 Loss"].append(Ll1.item())
            loss_dict["SSIM Loss"].append(ssim_loss.item())
            loss_dict["Scaling Reg"].append(scaling_reg.item())
            loss_dict["Normal Loss"].append(normal_loss.item())
            loss_dict["Normal Gt Loss"].append(normal_gt_loss.item())
            # loss_dict["Albedo Loss"].append(albedo_loss.item())
            loss_dict["Dist Loss"].append(dist_loss.item())
            # loss_dict["light_intensity"].append(gaussians.get_light_intensity.item())
            step = iteration // loss_save_interval

            # 1. 所有loss在一张图 (tag: "Losses")
            tb_writer_loss.add_scalars("Losses", {
                "Total": loss.item(),
                "L1": Ll1.item(),
                "SSIM": ssim_loss.item(),
                "ScalingReg": scaling_reg.item(),
                "Normal": normal_loss.item(),
                # "Normal Gt": normal_gt_loss.item(),
                # "Albedo": albedo_loss.item(),
                "Dist": dist_loss.item(),
            }, step)

            # 2. 每个loss单独一张图
            tb_writer_loss.add_scalar("Loss/Total", loss.item(), step)
            tb_writer_loss.add_scalar("Loss/L1", Ll1.item(), step)
            tb_writer_loss.add_scalar("Loss/SSIM", ssim_loss.item(), step)
            tb_writer_loss.add_scalar("Loss/ScalingReg", scaling_reg.item(), step)
            tb_writer_loss.add_scalar("Loss/Normal", normal_loss.item(), step)
            # tb_writer_loss.add_scalar("Loss/Normal Gt", normal_gt_loss.item(), step)
            # tb_writer_loss.add_scalar("Loss/Albedo", albedo_loss.item(), step)
            tb_writer_loss.add_scalar("Loss/Dist", dist_loss.item(), step)
            
        if torch.isnan(loss): 
            print('NaN detected!') 
        loss.backward()
        
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, dataset_name, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipeline, background), wandb, logger)
            if (iteration in saving_iterations):
                logger.info("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
            
            # densification
            if iteration < opt.update_until and iteration > opt.start_stat:
                # add statis
                gaussians.training_statis(viewspace_point_tensor, opacity, visibility_filter, offset_selection_mask, voxel_visible_mask)
                
                # densification
                if iteration > opt.update_from and iteration % opt.update_interval == 0:
                    gaussians.adjust_anchor(check_interval=opt.update_interval, success_threshold=opt.success_threshold, grad_threshold=opt.densify_grad_threshold, min_opacity=opt.min_opacity)
            elif iteration == opt.update_until:
                del gaussians.opacity_accum
                del gaussians.offset_gradient_accum
                del gaussians.offset_denom
                torch.cuda.empty_cache()
                    
            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = False)
                gaussians.optimizer_light_intensity.step()
                gaussians.optimizer_light_intensity.zero_grad(set_to_none=False)
            if (iteration in checkpoint_iterations):
                logger.info("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
        
        # 每n步执行一次render_set，n默认10000 可通过yaml的render_save_interval设置
        # render_save_interval = getattr(opt, 'render_save_interval', 10000)
        save_list = [opt.iterations_useflash, opt.iterations] # 
        # 每n步执行一次render_set
        if iteration == 19900:
            export_root = os.path.join(dataset.model_path, "train", "ours_{}".format(iteration))
            save_gaussian_npz_snapshot(export_root, iteration, gaussians, None, logger)

        if iteration in save_list:
            if iteration == opt.iterations_useflash:
                # Delegate mesh extraction, flash_expect generation and irradiance/spec precomputation
                try:
                    precompute_indirect_flash(
                        iteration=iteration,
                        opt=opt,
                        dataset=dataset,
                        scene=scene,
                        gaussians=gaussians,
                        pipeline=pipeline,
                        background=background,
                        logger=logger,
                        view_idx_map=view_idx_map,
                        resume_iter=resume_iter,
                        ply_path=ply_path,
                        extract_mesh_snapshot=extract_mesh_snapshot,
                        prefilter_voxel=prefilter_voxel,
                        render=render,
                        compute_and_save_ind_diff_precomp=compute_and_save_irradiance,
                        compute_and_save_specular_transport=compute_and_save_specular_transport,
                    )
                except Exception as exc:
                    if logger:
                        logger.exception(f"precompute_for_iteration failed: {exc}")
                    else:
                        print(f"precompute_for_iteration failed: {exc}")
                # After indirect precompute, also precompute flashlight diffuse/spec (L0/L1) from normals
                try:
                    transforms_path = os.path.join(dataset.source_path, "transforms_train.json") if hasattr(dataset, 'source_path') else None
                    if transforms_path is None or not os.path.isfile(transforms_path):
                        alt = os.path.join(dataset.source_path, "transforms.json") if hasattr(dataset, 'source_path') else None
                        if alt and os.path.isfile(alt):
                            transforms_path = alt
                    if transforms_path is None or not os.path.isfile(transforms_path):
                        if logger:
                            logger.warning(f"未找到 transforms 文件，跳过 direct flash 预计算: {transforms_path}")
                    else:
                        normal_dir = os.path.join(dataset.source_path, "normal")
                        out_dir = os.path.join(dataset.model_path, "train", f"ours_{iteration}")
                        precompute_direct_flash_from_files(
                            transforms_path=transforms_path,
                            normal_dir=normal_dir,
                            model_path=dataset.model_path,
                            iteration=iteration,
                            out_dir=out_dir,
                            device="cuda" if torch.cuda.is_available() else "cpu",
                        )
                except Exception as exc:
                    if logger:
                        logger.exception(f"precompute_direct_flash_from_files failed: {exc}")
                    else:
                        print(f"precompute_direct_flash_from_files failed: {exc}")
                # ensure irradiance cache is populated as before
                ensure_precomp_for_iter(resume_iter, dataset, scene, gaussians, pipeline, view_idx_map, diffuse_cache, spec_L0_cache, spec_L1_cache, extract_mesh_snapshot, logger)
            logger.info(f"\n[ITER {iteration}] Saving rendered images via render_set")
            render_set(dataset.model_path, "train", iteration, opt.iterations_useflash, scene.getTrainCameras(), gaussians, pipeline, background, export_gaussians=save_gaussians_npz, logger=logger)
            
    if checkpoint is None:
        loss_path = dataset.model_path + "/loss_plots"
        plot_losses(loss_dict, loss_save_interval, opt.iterations, loss_path)


    # logger.info(f"\n[ITER {opt.iterations}] Saving rendered images via render_set")
    # bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    # background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    # render_set(dataset.model_path, "train", opt.iterations, scene.getTrainCameras(), gaussians, pipeline, background)

    # diffusion model
    main_args, args_list = dm_args()

    flash_cameras = [cam for cam in scene.getTrainCameras() if hasattr(cam, 'isFlash') and cam.isFlash]
    albedos = []
    rms = []
    normals = []
    # depths = []
    render_nonflash = []
    scale_w, scale_h = 0.0, 0.0
    world_positions = []
    light_distances = []
    for step, viewpoint_camera in enumerate(tqdm(flash_cameras), start=0):
        orig_w, orig_h = viewpoint_camera.image_width, viewpoint_camera.image_height
        resolution = main_args.resolution

        if orig_w < orig_h:
            new_w = resolution
            new_h = int(orig_h * (resolution / orig_w))
            new_h = (new_h // 8) * 8
        else:
            new_h = resolution
            new_w = int(orig_w * (resolution / orig_h))
            new_w = (new_w // 8) * 8

        scale_w = new_w / orig_w
        scale_h = new_h / orig_h

        # Resize the original image to new_w and new_h
        # viewpoint_camera.original_image: (C, H, W), torch.Tensor
        orig_img = viewpoint_camera.original_image
        resized_img = torch.nn.functional.interpolate(
            orig_img.unsqueeze(0),  # (1, C, H, W)
            size=(new_h, new_w),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)  # (C, new_h, new_w)
        viewpoint_camera.original_image = resized_img.permute(1, 2, 0)  # (new_h, new_w, C)

        viewpoint_camera.image_width = new_w
        viewpoint_camera.image_height = new_h
        # 根据 FoVx/FoVy 推出旧焦距
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

        focal_x = orig_w / (2 * tanfovx)
        focal_y = orig_h / (2 * tanfovy)

        # 不改焦距（假设是物理不变），重新推算新的 FoV
        FoVx_new = 2 * math.atan(new_w / (2 * focal_x))
        FoVy_new = 2 * math.atan(new_h / (2 * focal_y))

        # 更新 FoV
        viewpoint_camera.FoVx = FoVx_new
        viewpoint_camera.FoVy = FoVy_new

        # 焦距也重新计算一遍（和新 FoV 匹配）
        focal_length_x = new_w / (2 * math.tan(FoVx_new * 0.5))
        focal_length_y = new_h / (2 * math.tan(FoVy_new * 0.5))

        K = torch.tensor([
            [focal_length_x, 0, new_w / 2.0],
            [0, focal_length_y, new_h / 2.0],
            [0, 0, 1],
        ], device="cuda")
        
        # --- 2. 渲染图像并获取所需数据 ---
        torch.cuda.synchronize(); t_start = time.time()
        voxel_visible_mask = prefilter_voxel(viewpoint_camera, gaussians, pipeline, background)
        render_pkg = render(viewpoint_camera, gaussians, pipeline, background, visible_mask=voxel_visible_mask)
        torch.cuda.synchronize(); t_end = time.time()

        # 读取各项
        albedo = render_pkg.get("albedo", None)
        roughness = render_pkg.get("roughness", None)
        metallic = render_pkg.get("metallic", None)
        depth = render_pkg.get("surf_depth", None)
        rendering = render_pkg.get("render", None).permute(1,2,0)
        normal = render_pkg.get("render_normal", None).permute(1,2,0)

        # (C, H, W) -> (B, C, H, W)
        albedo = albedo.unsqueeze(0)  # B=1
        zero_tensor = torch.zeros_like(roughness)
        rm = torch.cat([roughness, metallic, zero_tensor], dim=0).unsqueeze(0)

        albedos.append(albedo)
        rms.append(rm)
        normals.append(normal)
        # depths.append(depth)
        render_nonflash.append(rendering)


        # --- 3. 立即计算世界坐标和光照距离 ---
        
        # 使用当前循环得到的depth
        world_pos = get_world_pos(depth, K, viewpoint_camera.world_view_transform.transpose(0, 1))
        light_distance = (viewpoint_camera.camera_center - world_pos).norm(dim=-1, keepdim=True)
        world_positions.append(world_pos)
        light_distances.append(light_distance)

    # torchvision.utils.save_image(albedos[0].permute(2,0,1), "albedo_example.png")

    # 从exr图像读取mlp_intensity
    def load_first_channel_exr(path):
        exr = OpenEXR.InputFile(path)
        header = exr.header()
        channels = list(header['channels'].keys())
        dw = header['dataWindow']
        width = dw.max.x - dw.min.x + 1
        height = dw.max.y - dw.min.y + 1

        first_channel = channels[0]
        FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)
        data = np.frombuffer(exr.channel(first_channel, FLOAT), dtype=np.float32).reshape(height, width)

        return data

    mlp_intensity_path = "/home/wdh/Project/scaffold_output/1120show_tabletop/diffusion-model_wallnight2_roughness/train/ours_30000/mlp_light_intensity/00058.exr" 
    mlp_intensity_np = load_first_channel_exr(mlp_intensity_path)
    mlp_intensity = torch.from_numpy(mlp_intensity_np).float().cuda()
    # 调用diffusion model 优化材质
    if scale_w > 0.0 and scale_h > 0.0:
        orig_h, orig_w = mlp_intensity.shape
        new_h, new_w = int(orig_h * scale_h), int(orig_w * scale_w)
        mlp_intensity = torch.nn.functional.interpolate(
            mlp_intensity.unsqueeze(0).unsqueeze(0), 
            size=(new_h, new_w), 
            mode='bilinear', 
            align_corners=False
        ).squeeze()
    # 保证 mlp_intensity shape 为 (H, W, 1)
    if mlp_intensity.dim() == 2:
        mlp_intensity = mlp_intensity.unsqueeze(-1)  # (H, W, 1)

    logger.info("Pre-computation for flashlight rendering is now integrated into the main loop.")

    my_main(
        model_path = dataset.model_path,
        main_args = main_args,
        args_list = args_list,
        scene = scene,
        albedos = albedos,
        rms = rms,
        normals = normals,
        world_positions = world_positions,
        light_distances = light_distances,
        mlp_intensity = mlp_intensity,
        render_nonflash = render_nonflash,
    )

def plot_losses(loss_dict, loss_save_interval, total_iters, save_dir):
    """
    loss_dict: { "Total Loss": [...], "L1 Loss": [...], "SSIM Loss": [...], ... }
    每个 key 对应一个 list，长度 = total_iters // loss_save_interval
    """
    os.makedirs(save_dir, exist_ok=True)

    # 横轴: step
    steps = list(range(loss_save_interval, total_iters + 1, loss_save_interval))

    # ---------------------
    # 1. 所有曲线在一张图
    # ---------------------
    plt.figure(figsize=(10, 6))
    for name, values in loss_dict.items():
        if len(values) == 0:
            continue  # 跳过空的loss
        plt.plot(steps, values, label=name)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("All Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "all_losses.png"))
    plt.close()

    # ---------------------
    # 2. 每个曲线单独画
    # ---------------------
    for name, values in loss_dict.items():
        if len(values) == 0:
            continue  # 跳过空的loss
        plt.figure(figsize=(8, 5))
        plt.plot(steps, values, label=name, color="tab:blue")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.title(f"{name} Curve")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, f"{name.replace(' ', '_').lower()}.png"))
        plt.close()

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, dataset_name, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, wandb=None, logger=None):
    if tb_writer:
        tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar(f'{dataset_name}/iter_time', elapsed, iteration)


    if wandb is not None:
        wandb.log({"train_l1_loss":Ll1, 'train_total_loss':loss, })
    
    # Report test and samples of training set
    if iteration in testing_iterations:
        scene.gaussians.eval()
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                
                if wandb is not None:
                    gt_image_list = []
                    albedo_list = []
                    render_image_list = []
                    errormap_list = []

                for idx, viewpoint in enumerate(config['cameras']):
                    # TODO 这里psnr算的可能有问题，因为没加flashlight
                    voxel_visible_mask = prefilter_voxel(viewpoint, scene.gaussians, *renderArgs)
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs, visible_mask=voxel_visible_mask)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs, visible_mask=voxel_visible_mask)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0)
                    
                    if tb_writer and (idx < 30):
                        tb_writer.add_images(f'{dataset_name}/'+config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        tb_writer.add_images(f'{dataset_name}/'+config['name'] + "_view_{}/errormap".format(viewpoint.image_name), (gt_image[None]-image[None]).abs(), global_step=iteration)

                        if wandb:
                            render_image_list.append(image[None])
                            errormap_list.append((gt_image[None]-image[None]).abs())
                            
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(f'{dataset_name}/'+config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                            if wandb:
                                gt_image_list.append(gt_image[None])

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()

                
                
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                logger.info("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))

                
                if tb_writer:
                    tb_writer.add_scalar(f'{dataset_name}/'+config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(f'{dataset_name}/'+config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                if wandb is not None:
                    wandb.log({f"{config['name']}_loss_viewpoint_l1_loss":l1_test, f"{config['name']}_PSNR":psnr_test})

        if tb_writer:
            # tb_writer.add_histogram(f'{dataset_name}/'+"scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar(f'{dataset_name}/'+'total_points', scene.gaussians.get_anchor.shape[0], iteration)
        torch.cuda.empty_cache()

        scene.gaussians.train()
def render_set(model_path, name, iteration, iterations_useflash, views, gaussians, pipeline, background, export_gaussians=False, logger=None, max_flash=None, max_nonflash=None):
    views = list(views)
    if max_flash is not None or max_nonflash is not None:
        sel = []
        cnt_flash = 0
        cnt_non = 0
        for v in views:
            is_flash = getattr(v, "isFlash", False)
            if is_flash:
                if max_flash is not None and cnt_flash >= max_flash:
                    continue
                cnt_flash += 1
            else:
                if max_nonflash is not None and cnt_non >= max_nonflash:
                    continue
                cnt_non += 1
            sel.append(v)
        views = sel
        if logger is not None:
            logger.info(f"Render subset: {len(views)} views (flash {cnt_flash}, non-flash {cnt_non})")
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    error_path = os.path.join(model_path, name, "ours_{}".format(iteration), "errors")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    normal_path = os.path.join(model_path, name, "ours_{}".format(iteration), "normal")
    normal_cam_path = os.path.join(model_path, name, "ours_{}".format(iteration), "normal_cam")
    albedo_path = os.path.join(model_path, name, "ours_{}".format(iteration), "albedo")
    albedo_linear_path = os.path.join(model_path, name, "ours_{}".format(iteration), "albedo_linear")
    roughness_path = os.path.join(model_path, name, "ours_{}".format(iteration), "roughness")
    metallic_path = os.path.join(model_path, name, "ours_{}".format(iteration), "metallic")
    surf_depth_path = os.path.join(model_path, name, "ours_{}".format(iteration), "surf_depth")
    surf_normal_path = os.path.join(model_path, name, "ours_{}".format(iteration), "surf_normal")
    flashlight_defer_path = os.path.join(model_path, name, "ours_{}".format(iteration), "flashlight_defer") 
    render_flash_path = os.path.join(model_path, name, "ours_{}".format(iteration), "render_flash")
    mlp_intensity_path = os.path.join(model_path, name, "ours_{}".format(iteration), "mlp_light_intensity")
    render_alpha_path = os.path.join(model_path, name, "ours_{}".format(iteration), "render_alpha")
    n_dot_l_path = os.path.join(model_path, name, "ours_{}".format(iteration), "n_dot_l")
    light_dir_path = os.path.join(model_path, name, "ours_{}".format(iteration), "light_dir")
    world_pos_path = os.path.join(model_path, name, "ours_{}".format(iteration), "world_pos")
    attenuation_path = os.path.join(model_path, name, "ours_{}".format(iteration), "attenuation")
    light_distance_path = os.path.join(model_path, name, "ours_{}".format(iteration), "light_distance")
    indirect_flash_path = os.path.join(model_path, name, "ours_{}".format(iteration), "indirect_flash")
    flash_spec_ind_path = os.path.join(model_path, name, "ours_{}".format(iteration), "flash_spec_ind")
    flash_spec_direct_path = os.path.join(model_path, name, "ours_{}".format(iteration), "flash_spec_direct")
    irradiance_path = os.path.join(model_path, name, "ours_{}".format(iteration), "irradiance")
    makedirs(surf_depth_path, exist_ok=True)
    makedirs(render_path, exist_ok=True)
    makedirs(error_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    makedirs(albedo_path, exist_ok=True)
    makedirs(albedo_linear_path, exist_ok=True)
    makedirs(normal_path, exist_ok=True)
    makedirs(normal_cam_path, exist_ok=True)
    makedirs(roughness_path, exist_ok=True)
    makedirs(metallic_path, exist_ok=True)
    makedirs(surf_normal_path, exist_ok=True)
    makedirs(flashlight_defer_path, exist_ok=True)
    makedirs(render_flash_path, exist_ok=True)
    makedirs(mlp_intensity_path, exist_ok=True)
    makedirs(render_alpha_path, exist_ok=True)
    makedirs(n_dot_l_path, exist_ok=True)
    makedirs(light_dir_path, exist_ok=True)
    makedirs(world_pos_path, exist_ok=True)
    makedirs(attenuation_path, exist_ok=True)
    makedirs(light_distance_path, exist_ok=True)
    # 合成间接光乘积保存目录
    makedirs(indirect_flash_path, exist_ok=True)
    makedirs(flash_spec_ind_path, exist_ok=True)
    makedirs(flash_spec_direct_path, exist_ok=True)
    makedirs(irradiance_path, exist_ok=True)

    t_list = []
    visible_count_list = []
    name_list = []
    per_view_dict = {}

    if export_gaussians:
        export_root = os.path.join(model_path, name, "ours_{}".format(iteration))
        save_gaussian_npz_snapshot(export_root, iteration, gaussians, None, logger)

    def save_render_outputs(render_pkg, view, idx):
        """
        保存render_pkg中的各项到对应目录。
        """
        global spec_L0_cache, spec_L1_cache
        fname = '{:04d}.png'.format(idx)
        # 渲染结果
        rendering = torch.clamp(render_pkg["render"], 0.0, 1.0)
        torchvision.utils.save_image(rendering, os.path.join(render_path, fname))
        # GT
        gt = view.original_image[0:3, :, :]
        torchvision.utils.save_image(gt, os.path.join(gts_path, fname))
        # error map
        errormap = (rendering - gt).abs()
        torchvision.utils.save_image(errormap, os.path.join(error_path, fname))
        # normal
        normal = render_pkg.get("render_normal", None)
        if normal is not None:
            # normalize normal
            normal = torch.nn.functional.normalize(normal, dim=0) 
            normals_vis = (normal + 1.0) * 0.5
            normals_vis = normals_vis.clamp(0.0, 1.0)
            torchvision.utils.save_image(normals_vis, os.path.join(normal_path, fname))
        # normal_cam = render_pkg.get("normal_cam", None)
        # if normal_cam is not None:
        #     normal_cam = torch.nn.functional.normalize(normal_cam, dim=0)
        #     normal_cam_vis = (normal_cam + 1.0) * 0.5
        #     normal_cam_vis = normal_cam_vis.clamp(0.0, 1.0)
        #     torchvision.utils.save_image(normal_cam_vis, os.path.join(normal_cam_path, fname))
        # surf_normal = render_pkg.get("surf_normal", None)
        # if surf_normal is not None:
        #     surf_normal = torch.nn.functional.normalize(surf_normal, dim=0)
        #     surf_normal_vis = (surf_normal + 1.0) * 0.5
        #     surf_normal_vis = surf_normal_vis.clamp(0.0, 1.0)
        #     torchvision.utils.save_image(surf_normal_vis, os.path.join(surf_normal_path, fname))
        mlp_intensity = render_pkg.get("mlp_intensity", None)
        if mlp_intensity is not None:
            mlp_intensity = render_pkg["mlp_intensity"].squeeze(-1).detach().cpu().numpy()
            if mlp_intensity.ndim == 3 and mlp_intensity.shape[0] == 1:
                mlp_intensity = mlp_intensity[0]
            save_exr_with_fallback(
                os.path.join(mlp_intensity_path, '{0:04d}'.format(idx) + ".exr"),
                mlp_intensity,
                logger,
            )

            mlp_intensity_vis = render_pkg["mlp_intensity"].squeeze(-1) / render_pkg["mlp_intensity"].squeeze(-1).max()
            torchvision.utils.save_image(mlp_intensity_vis, os.path.join(mlp_intensity_path, '{0:04d}'.format(idx) + ".png"))

        attenuation = render_pkg.get("attenuation", None)
        if attenuation is not None:
            attenuation = render_pkg["attenuation"].squeeze(-1).detach().cpu().numpy()
            if attenuation.ndim == 3 and attenuation.shape[0] == 1:
                attenuation = attenuation[0]
            save_exr_with_fallback(
                os.path.join(attenuation_path, '{0:04d}'.format(idx) + ".exr"),
                attenuation,
                logger,
            )

            attenuation_vis = render_pkg["attenuation"].squeeze(-1) / render_pkg["attenuation"].squeeze(-1).max()
            torchvision.utils.save_image(attenuation_vis, os.path.join(attenuation_path, '{0:04d}'.format(idx) + ".png"))

        irradiance = render_pkg.get("irradiance", None)
        if irradiance is not None:
            # Accept many possible shapes: (B,C,H,W), (C,H,W), (H,W,1), (H,W), numpy arrays, etc.
            irr = render_pkg["irradiance"]
            # convert numpy -> torch if needed
            if isinstance(irr, np.ndarray):
                irr = torch.from_numpy(irr)
            # detach/cpu
            try:
                irr_t = irr.detach().cpu()
            except Exception:
                irr_t = irr.cpu()

            # Normalize shape to (C,H,W)
            if irr_t.ndim == 4:
                # (B,C,H,W) -> take first
                irr_t = irr_t[0]
            if irr_t.ndim == 3:
                c, h, w = irr_t.shape
                if c == 1 or c == 3:
                    irr_chw = irr_t
                else:
                    # maybe (H,W,C) or (H,W,1)
                    if irr_t.shape[2] == 1 or irr_t.shape[2] == 3:
                        # HWC -> CHW
                        irr_chw = irr_t.permute(2, 0, 1)
                    else:
                        # fallback: treat as (H,W,C) -> CHW
                        irr_chw = irr_t.permute(2, 0, 1)
            elif irr_t.ndim == 2:
                # (H,W) -> (1,H,W)
                irr_chw = irr_t.unsqueeze(0)
            else:
                # unexpected dims: try to reshape to (1,H,W)
                try:
                    flat = irr_t.view(-1)
                    # give up: create single-row image
                    irr_chw = flat.unsqueeze(0).unsqueeze(1)
                except Exception:
                    # skip saving if we can't interpret shape
                    if logger:
                        logger.warning(f"Skipping irradiance save for view {idx}: unsupported shape {tuple(irr_t.shape)}")
                    else:
                        print(f"Skipping irradiance save for view {idx}: unsupported shape {tuple(irr_t.shape)}")
                    irr_chw = None

            if irr_chw is not None:
                # save EXR/np fallback using numpy array in CHW or HW
                irr_np = irr_chw.detach().cpu().numpy()
                # If CHW and first dim ==1, convert to HW for EXR fallback compatibility
                if irr_np.ndim == 3 and irr_np.shape[0] == 1:
                    save_arr = irr_np[0]
                else:
                    save_arr = irr_np
                save_exr_with_fallback(
                    os.path.join(irradiance_path, '{0:04d}'.format(idx) + ".exr"),
                    save_arr,
                    logger,
                )

                # Make a visualization image: normalize by max and save as PNG
                vis = irr_chw.clone().float()
                vmax = float(vis.max()) if vis.numel() > 0 else 0.0
                if vmax > 0:
                    vis = vis / vmax
                vis = torch.clamp(vis, 0.0, 1.0)
                try:
                    torchvision.utils.save_image(vis, os.path.join(irradiance_path, '{0:04d}'.format(idx) + ".png"))
                except Exception as exc:
                    if logger:
                        logger.warning(f"Failed to save irradiance PNG for view {idx}: {exc}")
                    else:
                        print(f"Failed to save irradiance PNG for view {idx}: {exc}")


        # light_distance
        light_distance = render_pkg.get("light_distance", None)
        if light_distance is not None:
            light_distance_vis = render_pkg["light_distance"].squeeze(-1) / render_pkg["light_distance"].squeeze(-1).max() 
            torchvision.utils.save_image(light_distance_vis, os.path.join(light_distance_path, '{0:04d}'.format(idx) + ".png"))

            light_distance = render_pkg["light_distance"].squeeze(-1).detach().cpu().numpy()
            if light_distance.ndim == 3 and light_distance.shape[0] == 1:
                light_distance = light_distance[0]
            save_exr_with_fallback(
                os.path.join(light_distance_path, '{0:04d}'.format(idx) + ".exr"),
                light_distance,
                logger,
            )

        # render_alpha = render_pkg.get("render_alpha", None)
        # if render_alpha is not None:
        #     render_alpha = torch.clamp(render_alpha, 0.0, 1.0)
        #     torchvision.utils.save_image(render_alpha, os.path.join(render_alpha_path, fname))
        
        light_dir = render_pkg.get("light_dir", None)
        if light_dir is not None:
            light_dir = (light_dir + 1.0) * 0.5
            light_dir = light_dir.clamp(0.0, 1.0)
            torchvision.utils.save_image(light_dir, os.path.join(light_dir_path, fname))

        # albedo
        albedo = render_pkg.get("albedo", None)
        if albedo is not None:
            albedo = torch.clamp(albedo, 0.0, 1.0)
            torchvision.utils.save_image(albedo, os.path.join(albedo_path, fname))

        # 如果是 flash 视角，尝试加载预计算的 irradiance 并保存合成结果 irradiance * albedo * (1-metallic)
        if getattr(view, "isFlash", False):
            # 尝试几个常见的 irradiance 存放路径
            irradiance_dirs = [
                os.path.join(model_path, name, "ours_{}".format(iterations_useflash), "ind_diff_precomp"),
                os.path.join(model_path, "train", "ours_{}".format(iterations_useflash), "ind_diff_precomp"),
            ]
            spec_precomp_dirs = [
                os.path.join(model_path, name, "ours_{}".format(iterations_useflash), "ind_spec_precomp"),
                os.path.join(model_path, "train", "ours_{}".format(iterations_useflash), "ind_spec_precomp"),
            ]
            
            # 简化加载：只尝试 PNG 文件（按 {:04d}.png），并尽量少用 try/except。
            irr_tensor = None
            for d in irradiance_dirs:
                pngp = os.path.join(d, '{:04d}.png'.format(idx))
                if not os.path.isfile(pngp):
                    continue
                try:
                    arr = imageio.imread(pngp)
                    print(f"Loaded irradiance from {pngp} for view {idx}")
                    if arr.ndim == 2:
                        arr = np.stack([arr, arr, arr], axis=-1)
                    arr = arr.astype(np.float32)
                    if arr.max() > 1.01:
                        arr = arr / 255.0
                    # PNGs are written in sRGB for preview; convert to linear if possible.
                    irr_tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))).float()
                except Exception:
                    irr_tensor = None
                if irr_tensor is not None:
                    break

            if irr_tensor is not None and albedo is not None:
                try:
                    # 确保都在 CPU 上以便保存（不保持显存）
                    irr_cpu = irr_tensor.float().cpu()
                    alb = albedo.detach().cpu()
                    metallic = render_pkg.get("metallic", None)
                    if metallic is None:
                        metallic = torch.zeros((1, irr_cpu.shape[1], irr_cpu.shape[2]))
                    else:
                        metallic = metallic.detach().cpu()
                        # 如果 metallic 是 [H,W] 或 [1,H,W] 等，标准化为 [1,H,W]
                        if metallic.dim() == 2:
                            metallic = metallic.unsqueeze(0)
                        if metallic.shape[0] != 1 and metallic.shape[0] != 3:
                            # 如果 metallic 是 [3,H,W]，取第一通道
                            metallic = metallic[:1]

                    indirect = irr_cpu * alb * (1.0 - metallic)
                    # 保存为 png 预览（sRGB）和 pt 原始数据
                    indirect_np = indirect.detach().numpy().transpose(1,2,0)
                    try:
                        indirect_srgb = linear2srgb(indirect_np)
                    except Exception:
                        indirect_srgb = indirect_np
                    indirect_srgb = np.clip(indirect_srgb, 0.0, 1.0)
                    imageio.imwrite(os.path.join(indirect_flash_path, '{:04d}.png'.format(idx)), (indirect_srgb * 255.0).astype(np.uint8))

                    # ------ Spec precompute: load bins, interpolate, and save flash_spec (linear) ------
                    device = albedo.device
                    rough_bins_local = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
                    spec_L0_list, spec_L1_list = [], []
                    for r in rough_bins_local:
                        rtag = f"{r:.2f}"
                        found = False
                        for d in spec_precomp_dirs:
                            pL0 = os.path.join(d, f"view_{idx:04d}_r{rtag}_L0.png")
                            pL1 = os.path.join(d, f"view_{idx:04d}_r{rtag}_L1.png")
                            if os.path.isfile(pL0) and os.path.isfile(pL1):
                                arr0 = imageio.imread(pL0)
                                arr1 = imageio.imread(pL1)
                                if arr0.ndim == 2:
                                    arr0 = np.stack([arr0, arr0, arr0], axis=-1)
                                if arr1.ndim == 2:
                                    arr1 = np.stack([arr1, arr1, arr1], axis=-1)
                                arr0 = arr0.astype(np.float32)
                                arr1 = arr1.astype(np.float32)
                                if arr0.max() > 1.01:
                                    arr0 = arr0 / 255.0
                                if arr1.max() > 1.01:
                                    arr1 = arr1 / 255.0
                                spec_L0_list.append(torch.from_numpy(arr0).permute(2, 0, 1).float().to(device=device))
                                spec_L1_list.append(torch.from_numpy(arr1).permute(2, 0, 1).float().to(device=device))
                                found = True
                                break
                        if not found:
                            spec_L0_list = []
                            spec_L1_list = []
                            break

                    if spec_L0_list and spec_L1_list:
                        spec_L0_cache[idx] = spec_L0_list
                        spec_L1_cache[idx] = spec_L1_list
                        rough_map = render_pkg.get("roughness", None)
                        if rough_map is None:
                            rough_map = torch.zeros_like(alb[:1])
                        rough_map = rough_map.to(device=device)
                        L0_s, L1_s = _interp_spec(idx, rough_map)
                        if L0_s is not None and L1_s is not None:
                            alb_spec = albedo.detach().to(device=device)
                            metallic_spec = metallic.to(device=device)
                            ks = alb_spec * metallic_spec + 0.04 * (1.0 - metallic_spec)
                            flashlight_spec = ks * L0_s + L1_s
                            flash_spec_out = os.path.join(flash_spec_ind_path, '{:04d}_flash_spec.png'.format(idx))
                            torchvision.utils.save_image(torch.clamp(flashlight_spec, 0.0, 1.0), flash_spec_out)
                
                except Exception as exc:
                    if logger:
                        logger.exception(f"保存间接光合成失败 for view {idx}: {exc}")
                    else:
                        print(f"Failed saving indirect comp for view {idx}: {exc}")

        # roughness
        roughness = render_pkg.get("roughness", None)
        if roughness is not None:
            roughness = torch.clamp(roughness, 0.0, 1.0)
            torchvision.utils.save_image(roughness, os.path.join(roughness_path, fname))

        # metallic
        # metallic = render_pkg.get("metallic", None)
        # if metallic is not None:
        #     metallic = torch.clamp(metallic, 0.0, 1.0)
                
        # surf_depth
        surf_depth = render_pkg.get("surf_depth", None)
        if surf_depth is not None:
            surf_depth_vis = render_pkg["surf_depth"].squeeze(-1) / render_pkg["surf_depth"].squeeze(-1).max() 
            torchvision.utils.save_image(surf_depth_vis, os.path.join(surf_depth_path, '{0:04d}'.format(idx) + ".png"))

            surf_depth = render_pkg["surf_depth"].squeeze(-1).detach().cpu().numpy()
            if surf_depth.ndim == 3 and surf_depth.shape[0] == 1:
                surf_depth = surf_depth[0]
            save_exr_with_fallback(
                os.path.join(surf_depth_path, '{0:04d}'.format(idx) + ".exr"),
                surf_depth,
                logger,
            )
        
        n_dot_l = render_pkg.get("n_dot_l", None)
        if n_dot_l is not None:
            torchvision.utils.save_image(n_dot_l, os.path.join(n_dot_l_path, '{0:04d}.png'.format(idx)))

        # flashlight_defer
        flashlight_defer = render_pkg.get("flashlight_defer", None)
        if flashlight_defer is not None and view.isFlash == True:
            flashlight_defer = torch.clamp(flashlight_defer, 0.0, 1.0)
            torchvision.utils.save_image(linear2srgb(flashlight_defer), os.path.join(flashlight_defer_path, fname))

            render_flash = torch.clamp(srgb2linear(rendering) + flashlight_defer, 0.0, 1.0)
            render_flash = linear2srgb(render_flash)
            torchvision.utils.save_image(render_flash, os.path.join(render_flash_path, fname))
            
            flash_spec_direct = render_pkg.get("flash_spec_direct", None)
            if flash_spec_direct is not None:
                flash_spec_direct = torch.clamp(flash_spec_direct, 0.0, 1.0)
                torchvision.utils.save_image(linear2srgb(flash_spec_direct), os.path.join(flash_spec_direct_path, fname))

            errormap = (render_flash - gt).abs()
            torchvision.utils.save_image(errormap, os.path.join(error_path, fname))


    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        torch.cuda.synchronize(); t_start = time.time()
        voxel_visible_mask = prefilter_voxel(view, gaussians, pipeline, background)
        render_pkg = render(view, gaussians, pipeline, background, visible_mask=voxel_visible_mask)
        torch.cuda.synchronize(); t_end = time.time()

        t_list.append(t_end - t_start)
        visible_count = (render_pkg["radii"] > 0).sum()
        visible_count_list.append(visible_count)
        name_list.append('{:04d}.png'.format(idx))
        save_render_outputs(render_pkg, view, idx)
        per_view_dict['{:04d}.png'.format(idx)] = visible_count.item()

    with open(os.path.join(model_path, name, "ours_{}".format(iteration), "per_view_count.json"), 'w') as fp:
        json.dump(per_view_dict, fp, indent=True)

    
    return t_list, visible_count_list


@torch.no_grad()
def extract_mesh_snapshot(model_path, iteration, scene, gaussians, pipeline, dataset, logger=None, num_cluster=50):
    """在指定迭代导出无颜色的网格 ply。"""
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]

    # 对齐 render.py 的导出流程：锁定到 eval、active_sh_degree=0 并保持 MLP 为 eval
    prev_sh = getattr(gaussians, "active_sh_degree", None)
    gaussians.active_sh_degree = 0
    gaussians.eval()
    for module in [gaussians.get_color_mlp, gaussians.get_opacity_mlp, gaussians.get_albedo_mlp, gaussians.get_rm_mlp]:
        if module is not None:
            module.eval()

    extractor = GaussianExtractor(gaussians, render, prefilter_voxel, pipeline, bg_color=bg_color)
    extractor.reconstruction(scene.getTrainCameras())

    # 与 render.py 一致的 depth_trunc / voxel_size / sdf_trunc 计算
    if getattr(extractor, "radius", None) is not None:
        depth_trunc = extractor.radius * 2.0
        depth_range = getattr(extractor, "depth_range", None)
        if depth_range is not None:
            depth_max = depth_range[1]
            depth_trunc = max(depth_trunc, depth_max * 1.05)
    else:
        depth_trunc = 3.0
    mesh_res = 512
    voxel_size_TSDF = -1
    voxel_size = (depth_trunc / mesh_res) if voxel_size_TSDF < 0 else voxel_size_TSDF
    sdf_trunc = 5.0 * voxel_size

    mesh = extractor.extract_mesh_bounded(voxel_size=voxel_size, sdf_trunc=sdf_trunc, depth_trunc=depth_trunc)

    mesh_dir = os.path.join(model_path, "train", f"ours_{iteration}", "mesh")
    os.makedirs(mesh_dir, exist_ok=True)
    mesh_path = os.path.join(mesh_dir, "fuse.ply")
    o3d.io.write_triangle_mesh(mesh_path, mesh, write_triangle_uvs=False)

    # 后处理并保存彩色网格（不再清空颜色）
    mesh_post = post_process_mesh(mesh, cluster_to_keep=num_cluster)
    post_path = os.path.join(mesh_dir, "fuse_post.ply")
    o3d.io.write_triangle_mesh(post_path, mesh_post, write_triangle_uvs=False)

    # 恢复训练状态
    if prev_sh is not None:
        gaussians.active_sh_degree = prev_sh
    gaussians.train()

    if logger is not None:
        logger.info(f"[ITER {iteration}] Mesh saved to {mesh_path}, post-processed mesh saved to {post_path}")
    return mesh_path


def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train=True, skip_test=False, wandb=None, tb_writer=None, dataset_name=None, logger=None, export_gaussians=False, max_flash=None, max_nonflash=None):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.feat_dim, dataset.feat_albedo_dim, dataset.feat_rm_dim, dataset.n_offsets, dataset.voxel_size, dataset.update_depth, dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank, 
                              dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist, dataset.add_color_dist)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        gaussians.eval()

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        # bg_color = [random.uniform(0.1, 1), random.uniform(0.1, 1), random.uniform(0.1, 1)]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        if not os.path.exists(dataset.model_path):
            os.makedirs(dataset.model_path)

        if not skip_train:
            t_train_list, visible_count  = render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, export_gaussians=export_gaussians, logger=logger, max_flash=max_flash, max_nonflash=max_nonflash)
            train_fps = 1.0 / torch.tensor(t_train_list[5:]).mean()
            logger.info(f'Train FPS: \033[1;35m{train_fps.item():.5f}\033[0m')
            if wandb is not None:
                wandb.log({"train_fps":train_fps.item(), })

        if not skip_test:
            t_test_list, visible_count = render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, export_gaussians=export_gaussians, logger=logger, max_flash=max_flash, max_nonflash=max_nonflash)
            test_fps = 1.0 / torch.tensor(t_test_list[5:]).mean()
            logger.info(f'Test FPS: \033[1;35m{test_fps.item():.5f}\033[0m')
            if tb_writer:
                tb_writer.add_scalar(f'{dataset_name}/test_FPS', test_fps.item(), 0)
            if wandb is not None:
                wandb.log({"test_fps":test_fps, })
    
    return visible_count


def readImages(renders_dir, gt_dir):
    renders = []
    gts = []
    image_names = []
    for fname in os.listdir(renders_dir):
        render = Image.open(renders_dir / fname)
        gt = Image.open(gt_dir / fname)
        renders.append(tf.to_tensor(render).unsqueeze(0)[:, :3, :, :].cuda())
        gts.append(tf.to_tensor(gt).unsqueeze(0)[:, :3, :, :].cuda())
        image_names.append(fname)
    return renders, gts, image_names


def evaluate(model_paths, visible_count=None, wandb=None, tb_writer=None, dataset_name=None, logger=None):

    full_dict = {}
    per_view_dict = {}
    full_dict_polytopeonly = {}
    per_view_dict_polytopeonly = {}
    print("")
    
    scene_dir = model_paths
    full_dict[scene_dir] = {}
    per_view_dict[scene_dir] = {}
    full_dict_polytopeonly[scene_dir] = {}
    per_view_dict_polytopeonly[scene_dir] = {}

    test_dir = Path(scene_dir) / "test"

    for method in os.listdir(test_dir):

        full_dict[scene_dir][method] = {}
        per_view_dict[scene_dir][method] = {}
        full_dict_polytopeonly[scene_dir][method] = {}
        per_view_dict_polytopeonly[scene_dir][method] = {}

        method_dir = test_dir / method
        gt_dir = method_dir/ "gt"
        renders_dir = method_dir / "renders"
        renders, gts, image_names = readImages(renders_dir, gt_dir)

        ssims = []
        psnrs = []
        lpipss = []

        for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
            ssims.append(ssim(renders[idx], gts[idx]))
            psnrs.append(psnr(renders[idx], gts[idx]))
            lpipss.append(lpips_fn(renders[idx], gts[idx]).detach())
        
        if wandb is not None:
            wandb.log({"test_SSIMS":torch.stack(ssims).mean().item(), })
            wandb.log({"test_PSNR_final":torch.stack(psnrs).mean().item(), })
            wandb.log({"test_LPIPS":torch.stack(lpipss).mean().item(), })

        logger.info(f"model_paths: \033[1;35m{model_paths}\033[0m")
        logger.info("  SSIM : \033[1;35m{:>12.7f}\033[0m".format(torch.tensor(ssims).mean(), ".5"))
        logger.info("  PSNR : \033[1;35m{:>12.7f}\033[0m".format(torch.tensor(psnrs).mean(), ".5"))
        logger.info("  LPIPS: \033[1;35m{:>12.7f}\033[0m".format(torch.tensor(lpipss).mean(), ".5"))
        print("")


        if tb_writer:
            tb_writer.add_scalar(f'{dataset_name}/SSIM', torch.tensor(ssims).mean().item(), 0)
            tb_writer.add_scalar(f'{dataset_name}/PSNR', torch.tensor(psnrs).mean().item(), 0)
            tb_writer.add_scalar(f'{dataset_name}/LPIPS', torch.tensor(lpipss).mean().item(), 0)
            
            tb_writer.add_scalar(f'{dataset_name}/VISIBLE_NUMS', torch.tensor(visible_count).mean().item(), 0)
        
        full_dict[scene_dir][method].update({"SSIM": torch.tensor(ssims).mean().item(),
                                                "PSNR": torch.tensor(psnrs).mean().item(),
                                                "LPIPS": torch.tensor(lpipss).mean().item()})
        per_view_dict[scene_dir][method].update({"SSIM": {name: ssim for ssim, name in zip(torch.tensor(ssims).tolist(), image_names)},
                                                    "PSNR": {name: psnr for psnr, name in zip(torch.tensor(psnrs).tolist(), image_names)},
                                                    "LPIPS": {name: lp for lp, name in zip(torch.tensor(lpipss).tolist(), image_names)},
                                                    "VISIBLE_COUNT": {name: vc for vc, name in zip(torch.tensor(visible_count).tolist(), image_names)}})

    with open(scene_dir + "/results.json", 'w') as fp:
        json.dump(full_dict[scene_dir], fp, indent=True)
    with open(scene_dir + "/per_view.json", 'w') as fp:
        json.dump(per_view_dict[scene_dir], fp, indent=True)
    
def get_logger(path):
    import logging
    logger = logging.getLogger()
    logger.setLevel(logging.INFO) 
    fileinfo = logging.FileHandler(os.path.join(path, "outputs.log"))
    fileinfo.setLevel(logging.INFO) 
    controlshow = logging.StreamHandler()
    controlshow.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")
    fileinfo.setFormatter(formatter)
    controlshow.setFormatter(formatter)

    logger.addHandler(fileinfo)
    logger.addHandler(controlshow)

    return logger

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6010)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=True)
    parser.add_argument('--warmup', action='store_true', default=False)
    parser.add_argument('--use_wandb', action='store_true', default=False)
    # parser.add_argument("--test_iterations", nargs="+", type=int, default=[3_000, 7_000, 30_000])
    # parser.add_argument("--save_iterations", nargs="+", type=int, default=[3_000, 7_000, 30_000])
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[3_000, 7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[3_000, 7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[5000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--gpu", type=str, default = '-1')
    parser.add_argument('--no_save_gaussians_npz', action='store_true', help="在render_set阶段不额外导出Gaussian参数npz快照")
    parser.add_argument('--resume_gaussians_npz', type=str, default=None, help="从指定的Gaussian npz快照恢复继续训练")
    parser.add_argument('--render_subset_flash', type=int, default=-1, help="渲染集时最多输出多少张flash视角（<0 表示全部）")
    parser.add_argument('--render_subset_nonflash', type=int, default=-1, help="渲染集时最多输出多少张非flash视角（<0 表示全部）")
    # parser.add_argument("--flash", type=bool, default = False)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    # Set default for save_gaussians_npz to True
    args.save_gaussians_npz = not args.no_save_gaussians_npz
    
    # enable logging
    model_path = args.model_path
    os.makedirs(model_path, exist_ok=True)

    logger = get_logger(model_path)


    logger.info(f'args: {args}')

    # if args.gpu != '-1':
    #     os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    #     os.system("echo $CUDA_VISIBLE_DEVICES")
    #     logger.info(f'using GPU {args.gpu}')


    try:
        saveRuntimeCode(os.path.join(args.model_path, 'backup'))
    except:
        logger.info(f'save code failed~')
        
    dataset = args.source_path.split('/')[-1]
    exp_name = args.model_path.split('/')[-2]
    
    if args.use_wandb:
        wandb.login()
        run = wandb.init(
            # Set the project where this run will be logged
            project=f"Scaffold-GS-{dataset}",
            name=exp_name,
            # Track hyperparameters and run metadata
            settings=wandb.Settings(start_method="fork"),
            config=vars(args)
        )
    else:
        wandb = None
    
    logger.info("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    # TODO 加了accelerate
    # from accelerate import Accelerator
    # accelerator = Accelerator()
    # if accelerator.is_local_main_process:
    #     network_gui.init(args.ip, args.port)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly or True)
    
    # training
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        dataset,
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
        wandb,
        logger,
        gaussian_resume_path=args.resume_gaussians_npz,
        save_gaussians_npz=args.save_gaussians_npz,
    )
    if args.warmup:
        logger.info("\n Warmup finished! Reboot from last checkpoints")
        new_ply_path = os.path.join(args.model_path, f'point_cloud/iteration_{args.iterations}', 'point_cloud.ply')
        training(
            lp.extract(args),
            op.extract(args),
            pp.extract(args),
            dataset,
            args.test_iterations,
            args.save_iterations,
            args.checkpoint_iterations,
            args.start_checkpoint,
            args.debug_from,
            wandb=wandb,
            logger=logger,
            ply_path=new_ply_path,
            gaussian_resume_path=args.resume_gaussians_npz,
            save_gaussians_npz=args.save_gaussians_npz,
        )

    # All done
    logger.info("\nTraining complete.")

    # rendering
    logger.info(f'\nStarting Rendering~')
    subset_flash = None if args.render_subset_flash < 0 else args.render_subset_flash
    subset_nonflash = None if args.render_subset_nonflash < 0 else args.render_subset_nonflash
    visible_count = render_sets(lp.extract(args), -1, pp.extract(args), wandb=wandb, logger=logger, export_gaussians=args.save_gaussians_npz, max_flash=subset_flash, max_nonflash=subset_nonflash)
    logger.info("\nRendering complete.")

    # calc metrics
    logger.info("\n Starting evaluation...")
    evaluate(args.model_path, visible_count=visible_count, wandb=wandb, logger=logger)
    logger.info("\nEvaluating complete.")
