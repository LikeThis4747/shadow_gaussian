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

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
import os
from kornia.filters import spatial_gradient
from .image_utils import psnr
from utils.image_utils import erode
import numpy as np

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def smooth_loss(disp, img):
    grad_disp_x = torch.abs(disp[:,1:-1, :-2] + disp[:,1:-1,2:] - 2 * disp[:,1:-1,1:-1])
    grad_disp_y = torch.abs(disp[:,:-2, 1:-1] + disp[:,2:,1:-1] - 2 * disp[:,1:-1,1:-1])
    grad_img_x = torch.mean(torch.abs(img[:, 1:-1, :-2] - img[:, 1:-1, 2:]), 0, keepdim=True) * 0.5
    grad_img_y = torch.mean(torch.abs(img[:, :-2, 1:-1] - img[:, 2:, 1:-1]), 0, keepdim=True) * 0.5
    grad_disp_x *= torch.exp(-grad_img_x)
    grad_disp_y *= torch.exp(-grad_img_y)
    return grad_disp_x.mean() + grad_disp_y.mean()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def first_order_edge_aware_loss(data, img):
    return (spatial_gradient(data[None], order=1)[0].abs() * torch.exp(-spatial_gradient(img[None], order=1)[0].abs())).sum(1).mean()


def _tonemap_reinhard(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    #my add: env_HDR
    x = torch.clamp(x, min=0.0)
    return x / (1.0 + x + eps)



def calculate_loss(viewpoint_camera, pc, render_pkg, opt, iteration):
    tb_dict = {
        "num_points": pc.get_xyz.shape[0],
    }
    
    rendered_image = render_pkg["render"]
    rendered_opacity = render_pkg["rend_alpha"]
    rendered_depth = render_pkg["surf_depth"]
    rendered_normal = render_pkg["rend_normal"]
    visibility_filter = render_pkg["visibility_filter"]
    rend_dist = render_pkg["rend_dist"]
    gt_image = viewpoint_camera.original_image.cuda()

    rendered_image_for_loss = rendered_image
    if bool(getattr(opt, "env_HDR", False)):
        #my add: env_HDR
        # Keep internal HDR rendering, but tonemap to LDR for supervision.
        rendered_image_for_loss = _tonemap_reinhard(rendered_image_for_loss)

    Ll1 = l1_loss(rendered_image_for_loss, gt_image)
    ssim_val = ssim(rendered_image_for_loss, gt_image)
    loss0 = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_val)
    loss = torch.zeros_like(loss0)
    tb_dict["loss_l1"] = Ll1.item()
    tb_dict["psnr"] = psnr(rendered_image_for_loss, gt_image).mean().item()
    tb_dict["ssim"] = ssim_val.item()
    tb_dict["loss0"] = loss0.item()
    loss += loss0

    if opt.lambda_normal_render_depth > 0 and iteration > opt.normal_loss_start:
        surf_normal = render_pkg['surf_normal']
        loss_normal_render_depth = (1 - (rendered_normal * surf_normal).sum(dim=0))[None]
        loss_normal_render_depth = loss_normal_render_depth.mean()
        tb_dict["loss_normal_render_depth"] = loss_normal_render_depth
        loss = loss + opt.lambda_normal_render_depth * loss_normal_render_depth
    else:
        tb_dict["loss_normal_render_depth"] = torch.zeros_like(loss)

    if opt.lambda_dist > 0 and iteration > opt.dist_loss_start:
        dist_loss = opt.lambda_dist * rend_dist.mean()
        tb_dict["loss_dist"] = dist_loss
        loss += dist_loss
    else:
        tb_dict["loss_dist"] = torch.zeros_like(loss)

    # my add: normal gt supervision (requires --read_normal)
    lambda_normal_gt = float(getattr(opt, "lambda_normal_gt", 0.0))
    read_normal_root = str(getattr(opt, "read_normal", "") or "").strip()
    gt_normal = getattr(viewpoint_camera, "gt_normal", None)
    # my add: enable this loss only after indirect stage starts (to avoid early instability)
    indirect_from_iter = int(getattr(opt, "indirect_from_iter", 0))
    normal_gt_enabled = (
        lambda_normal_gt > 0.0
        and read_normal_root
        and (gt_normal is not None)
        and (iteration >= indirect_from_iter + 1)
    )

    if normal_gt_enabled:
        if gt_normal.dim() == 4:
            gt_normal = gt_normal[0]
        if gt_normal.shape == rendered_normal.shape:
            # my add: supervise on normal_map (= rend_normal / alpha), not on alpha-premultiplied normal
            denom = rendered_opacity.detach().clamp_min(1e-6)
            normal_map = rendered_normal / denom

            rn = normal_map / (torch.linalg.norm(normal_map, dim=0, keepdim=True) + 1e-6)
            gn = gt_normal.to(rn.device)
            gn = gn / (torch.linalg.norm(gn, dim=0, keepdim=True) + 1e-6)

            cos = (rn * gn).sum(dim=0).clamp(-1.0, 1.0)

            m = (rendered_opacity.detach() > 0).to(cos.dtype).squeeze(0)
            gt_valid = (torch.linalg.norm(gt_normal.to(rn.device), dim=0) > 0.5).to(cos.dtype)
            m = m * gt_valid

            # my add: alignment check (one-time print, safe to delete later)
            # Purpose: detect channel/axis convention mismatch between
            #   - rn: predicted normal_map (3,H,W)
            #   - gn: GT normal (3,H,W)
            # It searches over (permute XYZ) and (sign flips) and reports the best mean dot.
            # This does NOT affect gradients (uses .detach()).
            if (not hasattr(calculate_loss, "_did_normal_gt_align_check")):
                try:
                    with torch.no_grad():
                        mask_bool = (m > 0.5)
                        if mask_bool.any():
                            rn_d = rn.detach()
                            gn_d = gn.detach()

                            perms = (
                                (0, 1, 2), (0, 2, 1),
                                (1, 0, 2), (1, 2, 0),
                                (2, 0, 1), (2, 1, 0),
                            )
                            signs = (
                                (1.0, 1.0, 1.0),
                                (-1.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, -1.0),
                                (-1.0, -1.0, 1.0), (-1.0, 1.0, -1.0), (1.0, -1.0, -1.0),
                                (-1.0, -1.0, -1.0),
                            )

                            best = {"mean": -1e9, "perm": (0, 1, 2), "sign": (1.0, 1.0, 1.0)}
                            for perm in perms:
                                rnp = rn_d[list(perm)]
                                for sign in signs:
                                    s = torch.tensor(sign, device=rnp.device, dtype=rnp.dtype)[:, None, None]
                                    rns = rnp * s
                                    c = (rns * gn_d).sum(dim=0).clamp(-1.0, 1.0)
                                    mean_c = c[mask_bool].mean().item()
                                    if mean_c > best["mean"]:
                                        best = {"mean": mean_c, "perm": perm, "sign": sign}

                            base_mean = cos.detach()[mask_bool].mean().item()
                            msg = (
                                f"[my add: normal_gt_align_check] iter={iteration} "
                                f"base_mean_dot={base_mean:.4f} best_mean_dot={best['mean']:.4f} "
                                f"best_perm={best['perm']} best_sign={best['sign']}"
                            )
                            print(msg)

                            # my add: also write to output folder (safe to delete later)
                            try:
                                out_dir = str(getattr(opt, "model_path", "") or "").strip()
                                if out_dir:
                                    os.makedirs(out_dir, exist_ok=True)
                                    log_path = os.path.join(out_dir, "normal_gt_align_check.txt")
                                    with open(log_path, "a", encoding="utf-8") as f:
                                        f.write(msg + "\n")
                            except Exception:
                                pass
                except Exception:
                    pass
                calculate_loss._did_normal_gt_align_check = True

            loss_normal_gt = ((1.0 - cos) * m).sum() / (m.sum() + 1e-6)
            tb_dict["loss_normal_gt"] = loss_normal_gt
            loss = loss + lambda_normal_gt * loss_normal_gt
        else:
            tb_dict["loss_normal_gt"] = torch.zeros_like(loss)
    else:
        tb_dict["loss_normal_gt"] = torch.zeros_like(loss)

    if opt.lambda_normal_smooth > 0 and iteration > opt.normal_smooth_from_iter and iteration < opt.normal_smooth_until_iter:
        loss_normal_smooth = first_order_edge_aware_loss(rendered_normal, gt_image)
        tb_dict["loss_normal_smooth"] = loss_normal_smooth.item()
        lambda_normal_smooth = opt.lambda_normal_smooth
        loss = loss + lambda_normal_smooth * loss_normal_smooth
    else:
        tb_dict["loss_normal_smooth"] = torch.zeros_like(loss)
    
    if opt.lambda_depth_smooth > 0 and iteration > 3000:
        loss_depth_smooth = first_order_edge_aware_loss(rendered_depth, gt_image)
        tb_dict["loss_depth_smooth"] = loss_depth_smooth.item()
        lambda_depth_smooth = opt.lambda_depth_smooth
        loss = loss + lambda_depth_smooth * loss_depth_smooth
    else:
        tb_dict["loss_depth_smooth"] = torch.zeros_like(loss)

    # 原有返回前插入loss_shadow
    if getattr(opt, "lambda_shadow", 0.0) > 0 and "shadow_mask" in render_pkg and getattr(viewpoint_camera, "shadow_mask", None) is not None:
        pred = render_pkg["shadow_mask"]            # (1,H,W)
        gt   = viewpoint_camera.shadow_mask         # (1,H,W)

        edge_mask = getattr(viewpoint_camera, "edge_mask", None)  # (1,H,W), background=1, object=0
        if edge_mask is not None and edge_mask.shape[-2:] == pred.shape[-2:]:
            diff = torch.abs(pred - gt)
            loss_shadow = (diff * edge_mask).sum() / (edge_mask.sum() + 1e-6)
        else:
            loss_shadow = F.l1_loss(pred, gt)
        loss = loss + opt.lambda_shadow * loss_shadow
        tb_dict["loss_shadow"] = loss_shadow.item()
    else:
        tb_dict["loss_shadow"] = 0.0

    # Regularize env_shadow_mask towards 0 (optional)
    # lambda_env_shadow_mask0 = float(getattr(opt, "lambda_env_shadow_mask0", 0.0))
    # shadow_renderer_enabled = float(getattr(opt, "lambda_shadow", 0.0)) > 0.0
    # if (
    #     shadow_renderer_enabled
    #     and lambda_env_shadow_mask0 > 0.0
    #     and getattr(pc, "env_shadow_mask", None) is not None
    #     and "shadow_mask" in render_pkg
    #     and getattr(opt, "lambda_shadow", 0.0) > 0
    #     and getattr(viewpoint_camera, "shadow_mask", None) is not None
    # ):
    #     # Regularize the *actual* shadow env values towards 0 (dark prior).
    #     # Note: base is logit space; sigmoid(base)=0.5 when base=0.
    #     # loss_env_shadow_mask0 = torch.sigmoid(pc.env_shadow_mask.base).mean()
    #     loss_env_shadow_mask0 = torch.sigmoid(pc.env_map.base).mean()
    #     if getattr(pc, "env_map_2", None) is not None:
    #         loss_env_shadow_mask0 = loss_env_shadow_mask0 + torch.sigmoid(pc.env_map_2.base).mean()
    #     loss = loss + lambda_env_shadow_mask0 * loss_env_shadow_mask0
    #     tb_dict["loss_env_shadow_mask0"] = loss_env_shadow_mask0.item()
    # else:
    #     tb_dict["loss_env_shadow_mask0"] = 0.0

    # Regularize env_shadow_mask with Cauchy loss
    # Regularize env_shadow_mask with Cauchy loss (cubemap version)
    # lambda_env_shadow_reg = float(getattr(opt, "lambda_env_shadow_mask0", 0.0))
    # shadow_renderer_enabled = float(getattr(opt, "lambda_shadow", 0.0)) > 0.0

    # if (
    #     shadow_renderer_enabled
    #     and lambda_env_shadow_reg > 0.0
    #     and getattr(pc, "env_shadow_mask", None) is not None
    #     and "shadow_mask" in render_pkg
    #     and getattr(opt, "lambda_shadow", 0.0) > 0
    #     and getattr(viewpoint_camera, "shadow_mask", None) is not None
    # ):
    #     # ---------------------------------------------------------
    #     # Lshadow: (6, R, R, 1), values in (0,1)
    #     # ---------------------------------------------------------
    #     # Lshadow = torch.sigmoid(pc.env_shadow_mask.base)
    #     #my add: env_HDR
    #     # Regularize the *actual* env values (sigmoid for LDR, softplus for HDR).
    #     if bool(getattr(opt, "env_HDR", False)):
    #         L1 = F.softplus(pc.env_map.base)
    #     else:
    #         L1 = torch.sigmoid(pc.env_map.base)
    #     _, R, _, _ = L1.shape
    #     device = L1.device

    #     # ---------------------------------------------------------
    #     # Cubemap solid angle ΔΩ
    #     # ΔΩ(u,v) ∝ 1 / (1 + u^2 + v^2)^(3/2)
    #     # ---------------------------------------------------------
    #     t = torch.linspace(-1.0, 1.0, R, device=device)
    #     u, v = torch.meshgrid(t, t, indexing="ij")  # (R, R)

    #     delta_omega = 1.0 / (1.0 + u**2 + v**2).pow(1.5)  # (R, R)
    #     delta_omega = delta_omega / delta_omega.mean()   # normalize (recommended)

    #     # reshape for broadcasting: (1, R, R, 1)
    #     delta_omega = delta_omega[None, :, :, None]

    #     # ---------------------------------------------------------
    #     # Cauchy loss in log space (paper Eq. 11)
    #     # ---------------------------------------------------------
    #     #my add: env_HDR
    #     # In HDR mode, regularize a compressed (tonemapped) version to avoid
    #     # over-penalizing bright sources like the sun.
    #     if bool(getattr(opt, "env_HDR", False)):
    #         L1_reg = _tonemap_reinhard(L1)
    #     else:
    #         L1_reg = L1

    #     loss_env_shadow_reg = (torch.log1p(2.0 * L1_reg).pow(2) * delta_omega).mean()

    #     if getattr(pc, "env_map_2", None) is not None:
    #         #my add: env_HDR
    #         if bool(getattr(opt, "env_HDR", False)):
    #             L2 = F.softplus(pc.env_map_2.base)
    #         else:
    #             L2 = torch.sigmoid(pc.env_map_2.base)
    #         #my add: env_HDR
    #         if bool(getattr(opt, "env_HDR", False)):
    #             L2_reg = _tonemap_reinhard(L2)
    #         else:
    #             L2_reg = L2
    #         loss_env_shadow_reg = loss_env_shadow_reg + (torch.log1p(2.0 * L2_reg).pow(2) * delta_omega).mean()
    #         # loss_env_shadow_reg = (torch.log1p(2.0 * L2).pow(2) * delta_omega).mean()

    #     loss = loss + lambda_env_shadow_reg * loss_env_shadow_reg
    #     tb_dict["loss_env_shadow_reg"] = loss_env_shadow_reg.item()
    # else:
    #     tb_dict["loss_env_shadow_reg"] = 0.0

    
    tb_dict["loss"] = loss.item()
    
    return loss, tb_dict
