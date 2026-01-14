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

    Ll1 = l1_loss(rendered_image, gt_image)
    ssim_val = ssim(rendered_image, gt_image)
    loss0 = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_val)
    loss = torch.zeros_like(loss0)
    tb_dict["loss_l1"] = Ll1.item()
    tb_dict["psnr"] = psnr(rendered_image, gt_image).mean().item()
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
    lambda_env_shadow_mask0 = float(getattr(opt, "lambda_env_shadow_mask0", 0.0))
    shadow_renderer_enabled = float(getattr(opt, "lambda_shadow", 0.0)) > 0.0
    if (
        shadow_renderer_enabled
        and lambda_env_shadow_mask0 > 0.0
        and getattr(pc, "env_shadow_mask", None) is not None
    ):
        # Regularize the *actual* shadow env values towards 0 (dark prior).
        # Note: base is logit space; sigmoid(base)=0.5 when base=0.
        # loss_env_shadow_mask0 = torch.sigmoid(pc.env_shadow_mask.base).mean()
        loss_env_shadow_mask0 = torch.sigmoid(pc.env_map.base).mean()
        loss = loss + lambda_env_shadow_mask0 * loss_env_shadow_mask0
        tb_dict["loss_env_shadow_mask0"] = loss_env_shadow_mask0.item()
    else:
        tb_dict["loss_env_shadow_mask0"] = 0.0

    lambda_env_shadow_mask0 = float(getattr(opt, "lambda_env_shadow_mask0", 0.0))
    shadow_renderer_enabled = float(getattr(opt, "lambda_shadow", 0.0)) > 0.0
    if (
        shadow_renderer_enabled
        and lambda_env_shadow_mask0 > 0.0
        and getattr(pc, "env_shadow_mask", None) is not None
    ):
        # Regularize the *actual* shadow env values towards 0 (dark prior).
        # Note: base is logit space; sigmoid(base)=0.5 when base=0.
        loss_env_shadow_mask0 = torch.sigmoid(pc.env_shadow_mask.base).mean()
        loss = loss + lambda_env_shadow_mask0 * loss_env_shadow_mask0
        tb_dict["loss_env_shadow_mask0"] = loss_env_shadow_mask0.item()
    else:
        tb_dict["loss_env_shadow_mask0"] = 0.0

    # Regularize env_shadow_mask with Cauchy loss
    # Regularize env_shadow_mask with Cauchy loss (cubemap version)
    # lambda_env_shadow_reg = float(getattr(opt, "lambda_env_shadow_mask0", 0.0))
    # shadow_renderer_enabled = float(getattr(opt, "lambda_shadow", 0.0)) > 0.0

    # if (
    #     shadow_renderer_enabled
    #     and lambda_env_shadow_reg > 0.0
    #     and getattr(pc, "env_shadow_mask", None) is not None
    # ):
    #     # ---------------------------------------------------------
    #     # Lshadow: (6, R, R, 1), values in (0,1)
    #     # ---------------------------------------------------------
    #     Lshadow = torch.sigmoid(pc.env_shadow_mask.base)

    #     _, R, _, _ = Lshadow.shape
    #     device = Lshadow.device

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
    #     loss_env_shadow_reg = (
    #         torch.log1p(2.0 * Lshadow).pow(2) * delta_omega
    #     ).mean()

    #     loss = loss + lambda_env_shadow_reg * loss_env_shadow_reg
    #     tb_dict["loss_env_shadow_reg"] = loss_env_shadow_reg.item()
    # else:
    #     tb_dict["loss_env_shadow_reg"] = 0.0

    
    tb_dict["loss"] = loss.item()
    
    return loss, tb_dict
