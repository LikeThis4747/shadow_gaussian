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
import torch
import open3d as o3d
from random import randint
from utils.loss_utils import calculate_loss, l1_loss
from gaussian_renderer import render_surfel ,render_surfel_diffuse , render_surfel_split_envmap, render_initial, render_volume, network_gui  # my add
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import numpy as np
# my add: silence ImageIO v3 deprecation warning while keeping v2 behavior
# import imageio
import imageio.v2 as imageio
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from datetime import datetime
import shlex
from torchvision.utils import save_image, make_grid
import torch.nn.functional as F
from utils.image_utils import visualize_depth
from utils.graphics_utils import linear_to_srgb
from utils.mesh_utils import GaussianExtractor, post_process_mesh
from scene.light import EnvLight  #my add: read_envmap
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False






def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, model_path, debug_from=None):
    first_iter = 0
    tb_writer = prepare_output_and_logger()

    # Set up parameters 
    TOT_ITER = opt.iterations + 1
    TEST_INTERVAL = 1000
    MESH_EXTRACT_INTERVAL = 2000

    # my add: diffusion checkpoint interval (default 2000)
    DIFFUSION_SAVE_INTERVAL = 2000

    # For real scenes
    USE_ENV_SCOPE = opt.use_env_scope  # False
    if USE_ENV_SCOPE:
        center = [float(c) for c in opt.env_scope_center]
        ENV_CENTER = torch.tensor(center, device='cuda')
        ENV_RADIUS = opt.env_scope_radius
        REFL_MSK_LOSS_W = 0.4


    gaussians = GaussianModel(dataset.sh_degree)
    set_gaussian_para(gaussians, opt, vol=(opt.volume_render_until_iter > opt.init_until_iter)) # #

    # IMPORTANT: `Scene` passes its `args` (ModelParams) into `GaussianModel.create_from_pcd/load_ply`,
    # where EnvLight is created from `getattr(args, 'env_HDR', False)`. ModelParams does not define
    # env_HDR, so we must forward the flag from `opt`.
    setattr(dataset, "env_HDR", bool(getattr(opt, "env_HDR", False)))
    if hasattr(opt, "env_HDR_is_set"):
        setattr(dataset, "env_HDR_is_set", bool(getattr(opt, "env_HDR_is_set", False)))

    scene = Scene(dataset, gaussians)  # init all parameters(pos, scale, rot...) from pcds

    #my add: read_envmap
    def _find_single_exr_in_envmap_dir(source_path: str) -> str:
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

    #my add: read_envmap
    def _apply_fixed_gt_envmap(tag: str = "") -> None:
        if not bool(getattr(opt, "read_envmap", False)):
            return
        if not bool(getattr(opt, "env_HDR", False)):
            raise ValueError("--read_envmap must be used together with --env_HDR (GT EXR is HDR, may exceed 1).")

        exr_path = _find_single_exr_in_envmap_dir(str(getattr(dataset, "source_path", "")))

        # Load into existing env maps (created by GaussianModel) to minimize code changes.
        for key in ("env_map", "env_map_2"):
            env = getattr(gaussians, key, None)
            if env is None:
                continue
            if not isinstance(env, EnvLight):
                continue
            # Enable horizontal flip during EXR read.
            setattr(env, "flip_latlong", True)
            env.load(exr_path)
            env.build_mips()
            env.trainable = False
            if hasattr(env, "base") and (env.base is not None):
                env.base.requires_grad_(False)

        # Ensure optimizer does not update env/env2 groups.
        if getattr(gaussians, "optimizer", None) is not None:
            for group in gaussians.optimizer.param_groups:
                if group.get("name") in ("env", "env2"):
                    group["lr"] = 0.0

        print(f"[EnvMap][read_envmap]{'['+tag+']' if tag else ''} loaded fixed GT envmap: {exr_path} (frozen, flipped)")

    #my add: read_envmap
    if bool(getattr(opt, "read_envmap", False)):
        _apply_fixed_gt_envmap(tag="init")

    gaussians.training_setup(opt)

    #my add: read_envmap
    # After optimizer creation, force env/env2 lr=0 again.
    if bool(getattr(opt, "read_envmap", False)):
        _apply_fixed_gt_envmap(tag="post_training_setup")
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint, weights_only=False)
        gaussians.restore(model_params, opt)

        # CLI should control HDR behavior; `restore()` may load cfg/flags from checkpoint.
        # Keep EnvLight activation consistent with the final opt.env_HDR.
        if getattr(gaussians, "env_map", None) is not None:
            gaussians.env_map.env_HDR = bool(getattr(opt, "env_HDR", False))
        if getattr(gaussians, "env_map_2", None) is not None:
            gaussians.env_map_2.env_HDR = bool(getattr(opt, "env_HDR", False))

        # my add: resume envmap from saved .map files (otherwise EnvLight.base stays zeros -> gray)
        try:
            # NOTE: when resuming from --start_checkpoint, the envmap .map files are saved next to the
            # old run's point_cloud, i.e. under the checkpoint directory, not necessarily the new args.model_path.
            resume_root = os.path.dirname(os.path.abspath(checkpoint))
            ply_path = os.path.join(resume_root, "point_cloud", f"iteration_{int(first_iter)}", "point_cloud.ply")
            map_path1 = ply_path.replace(".ply", "1.map")
            map_path2 = ply_path.replace(".ply", "2.map")
            if (getattr(gaussians, "env_map", None) is not None) and os.path.exists(map_path1):
                gaussians.env_map.load_state_dict(torch.load(map_path1, weights_only=False))
                gaussians.env_map.env_HDR = bool(getattr(opt, "env_HDR", False))
                gaussians.env_map.build_mips()
            if (getattr(gaussians, "env_map_2", None) is not None) and os.path.exists(map_path2):
                gaussians.env_map_2.load_state_dict(torch.load(map_path2, weights_only=False))
                gaussians.env_map_2.env_HDR = bool(getattr(opt, "env_HDR", False))
                gaussians.env_map_2.build_mips()
        except Exception as e:
            print(f"[WARN] resume envmap from .map failed: {e}")

        #my add: read_envmap
        # Fixed GT envmap should override any checkpoint/.map env state.
        if bool(getattr(opt, "read_envmap", False)):
            _apply_fixed_gt_envmap(tag="post_restore")

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    gaussExtractor = GaussianExtractor(gaussians, render_initial, pipe, bg_color=bg_color) 

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_dist_for_log = 0.0
    ema_normal_for_log = 0.0
    ema_normal_smooth_for_log = 0.0
    ema_depth_smooth_for_log = 0.0
    ema_psnr_for_log = 0.0
    psnr_test = 0

    progress_bar = tqdm(range(first_iter, TOT_ITER), desc="Training progress")
    first_iter += 1
    iteration = first_iter

    print(f'Propagation until: {opt.normal_prop_until_iter }')
    print(f'Densify until: {opt.densify_until_iter}')
    print(f'Total iterations: {TOT_ITER}')


    initial_stage = opt.initial
    if not initial_stage:
        opt.init_until_iter = 0


    # my add: stage2 diffusion shadow-removal state
    diffusion_trainer = None
    stage2_started = False

    # my add: stage2 enable flag (treat 0/-1 as disabled)
    shadow_removal_from_iter = int(getattr(opt, "shadow_removal_from_iter", -1))
    stage2_enabled = shadow_removal_from_iter > 0

    # my shadow_render: shadow renderer / shadow loss switch
    # treat lambda_shadow <= 0 as disabled (0 or -1)
    shadow_renderer_enabled = float(getattr(opt, "lambda_shadow", 0.0)) > 0.0

    # my add: fix normal
    fix_normal_from_iter = int(getattr(opt, "fix_normal", -1))


    # Training loop
    while iteration < TOT_ITER:
        iter_start.record()

        # my add: fix refl strength
        if bool(getattr(opt, "fix_refl_strength", False)):
            # Use a large negative pre-activation so sigmoid(refl) ~ 0, and freeze it.
            # (Avoid inverse_sigmoid(0) -> -inf.)
            if hasattr(gaussians, "_refl_strength") and (gaussians._refl_strength is not None):
                gaussians._refl_strength.data.fill_(-20.0)
                gaussians._refl_strength.requires_grad_(False)

        # my add: fix normal
        if fix_normal_from_iter > 0 and iteration >= fix_normal_from_iter:
            # Freeze all learnable tensors that can change `rend_normal` or `surf_normal`.
            # - `rend_normal` comes from rasterization (depends on geometry/cov/alpha)
            # - `surf_normal` comes from depth (depends on geometry/cov/alpha)
            for _attr in ("_xyz", "_opacity", "_scaling", "_rotation", "_normal1", "_normal2"):
                _t = getattr(gaussians, _attr, None)
                if _t is not None:
                    _t.requires_grad_(False)

        # my add: stage2 switch (after shadow_removal_from_iter)
        stage2_active = stage2_enabled and (iteration >= shadow_removal_from_iter)

        if not stage2_active:
            gaussians.update_learning_rate(iteration)


        # 续训安全：本轮 forward 前，若需要且尚无 tracer，则立刻重建一次 mesh
        # if (iteration >= opt.indirect_from_iter + 1) and getattr(gaussians, "ray_tracer", None) is None:
        # my add: skip mesh/tracer rebuild during stage2 (ori_color_free adds optimizer group)
        if (not stage2_active) and (iteration >= opt.indirect_from_iter + 1) and getattr(gaussians, "ray_tracer", None) is None:
            with torch.no_grad():
                gaussExtractor.reconstruction(scene.getTrainCameras())
                if 'ref_real' in dataset.source_path:
                    mesh = gaussExtractor.extract_mesh_unbounded(resolution=opt.mesh_res)
                else:
                    depth_trunc = (gaussExtractor.radius * 2.0) if opt.depth_trunc < 0 else opt.depth_trunc
                    voxel_size  = (depth_trunc / opt.mesh_res) if opt.voxel_size < 0 else opt.voxel_size
                    sdf_trunc   = 5.0 * voxel_size if opt.sdf_trunc < 0 else opt.sdf_trunc
                    mesh = gaussExtractor.extract_mesh_bounded(voxel_size=voxel_size, sdf_trunc=sdf_trunc, depth_trunc=depth_trunc)
                mesh = post_process_mesh(mesh, cluster_to_keep=opt.num_cluster)
                gaussians.update_mesh(mesh)


        # Increase SH levels every 1000 iterations
        if iteration > opt.feature_rest_from_iter and iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Control the init stage
        if iteration > opt.init_until_iter:
            initial_stage = False
        
        # Control the indirect stage
        # if iteration == opt.indirect_from_iter + 1:
        #     opt.indirect = 1

        # Control the indirect stage, 续训
        if iteration >= opt.indirect_from_iter + 1:
            opt.indirect = 1
        
        # my_debug
        # if iteration == 20000 + 2:
        #     opt.indirect = 1

        if iteration == (opt.volume_render_until_iter + 1) and opt.volume_render_until_iter > opt.init_until_iter:
            reset_gaussian_para(gaussians, opt)
        

        # Initialize envmap
        if not initial_stage:
            if iteration <= opt.volume_render_until_iter:
                envmap2 = gaussians.get_envmap_2 
                envmap2.build_mips()
            else:
                envmap = gaussians.get_envmap 
                envmap.build_mips()
                # my add: envmap2 for diffuse
                envmap2 = gaussians.get_envmap_2 
                envmap2.build_mips()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        # my add: read_normal
        read_normal_root = str(getattr(opt, "read_normal", "") or "").strip()
        if read_normal_root and (not hasattr(viewpoint_cam, "gt_normal")):
            if read_normal_root.lower() in ("1", "true", "yes"):
                normal_dir = os.path.join(dataset.source_path, "normal")
            else:
                normal_dir = read_normal_root
            base_name = os.path.splitext(viewpoint_cam.image_name)[0].replace("\\", "/")
            normal_path = None
            for ext in (".png", ".jpg", ".jpeg"):
                p = os.path.join(normal_dir, base_name + ext)
                if os.path.isfile(p):
                    normal_path = p
                    break
            if normal_path:
                arr = imageio.imread(normal_path)
                if arr.ndim == 2:
                    arr = np.repeat(arr[..., None], 3, axis=-1)
                if arr.shape[-1] > 3:
                    arr = arr[..., :3]
                # my add: normal PNG is standard RGB (x->R, y->G, z->B).
                # NOTE: cv2.imread returns BGR, but imageio returns RGB for standard PNGs.
                arr = arr.astype(np.float32) / 255.0
                n = arr * 2.0 - 1.0  # (H,W,3)
                n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6)
                n_t = torch.from_numpy(n).permute(2, 0, 1)[None].to("cuda")  # (1,3,H,W)
                Ht, Wt = viewpoint_cam.original_image.shape[-2], viewpoint_cam.original_image.shape[-1]
                n_down = torch.nn.functional.interpolate(n_t, size=(Ht, Wt), mode="bilinear", align_corners=False)[0]
                n_down = n_down / (torch.linalg.norm(n_down, dim=0, keepdim=True) + 1e-6)
                viewpoint_cam.gt_normal = n_down.detach().contiguous()  # (3,H,W)
            else:
                viewpoint_cam.gt_normal = None

        # 加载 shadow GT：Stage2 或 shadow_render 任一开启时才需要
        # - Stage2 用于 non-shadow mask loss
        # - shadow_render 用于 shadow loss / shadow visualization
        if (stage2_enabled or shadow_renderer_enabled) and (not hasattr(viewpoint_cam, "shadow_mask")):
            shadow_dir = os.path.join(dataset.source_path, "shadow_mask")
            # 假设 image_name 已不含扩展名；若包含扩展需去掉
            base_name = os.path.splitext(viewpoint_cam.image_name)[0]
            shadow_path = None
            for ext in (".png", ".jpg", ".jpeg"):
                p = os.path.join(shadow_dir, base_name + ext)
                if os.path.isfile(p):
                    shadow_path = p
                    break
            if shadow_path:
                arr = imageio.imread(shadow_path)
                if arr.ndim == 3:
                    arr = arr[..., 0]
                arr = arr.astype(np.float32) / 255.0  # (H_full,W_full)
                full = torch.from_numpy(arr)[None, None].to("cuda")  # (1,1,H_full,W_full)
                # 目标分辨率 = 渲染用分辨率
                Ht, Wt = viewpoint_cam.original_image.shape[-2], viewpoint_cam.original_image.shape[-1]
                down = torch.nn.functional.interpolate(
                    full, size=(Ht, Wt), mode="bilinear", align_corners=False
                )[0]  # (1,Ht,Wt)
                viewpoint_cam.shadow_mask = (1 - down).clamp_(0, 1)
            else:
                viewpoint_cam.shadow_mask = None

            # my add: load edge mask (object=black(0), background=white(1)) for masked shadow loss
            edge_dir = os.path.join(dataset.source_path, "edge")
            edge_path = None
            for ext in (".png", ".jpg", ".jpeg"):
                p = os.path.join(edge_dir, base_name + ext)
                if os.path.isfile(p):
                    edge_path = p
                    break
            if edge_path:
                e = imageio.imread(edge_path)
                if e.ndim == 3:
                    e = e[..., 0]
                e = e.astype(np.float32) / 255.0  # (H_full,W_full), background~1, object~0
                e_full = torch.from_numpy(e)[None, None].to("cuda")
                Ht, Wt = viewpoint_cam.original_image.shape[-2], viewpoint_cam.original_image.shape[-1]
                e_down = torch.nn.functional.interpolate(e_full, size=(Ht, Wt), mode="nearest")[0]  # (1,Ht,Wt)
                viewpoint_cam.edge_mask = (e_down > 0.5).to(torch.float32)  # (1,H,W), background=1
            else:
                viewpoint_cam.edge_mask = None
    
        # Set render
        render = select_render_method(iteration, opt, initial_stage)

        # my add: stage2 diffusion shadow-removal training branch
        if stage2_active:
            if render is not render_surfel:
                raise RuntimeError(
                    "Stage2 shadow removal requires surfel stage; set --shadow_removal_from_iter > --volume_render_until_iter"
                )
            if getattr(opt, "diffusion_pretrained_model_name_or_path", "") == "":
                raise ValueError(
                    "Stage2 shadow removal requires --diffusion_pretrained_model_name_or_path (e.g. local SD checkpoint dir)"
                )

            if not stage2_started:
                # teacher env snapshot (frozen) + trainable shadow-free ori_color
                gaussians.snapshot_envmap_shadow()
                gaussians.init_ori_color_free(lr=opt.ori_color_lr)
                # gaussians.freeze_all_except(["env", "ori_color_free"])
                # my add: stage2 can optionally freeze env_map; default freeze env (train ori_color_free only)
                stage2_train_env = bool(getattr(opt, "stage2_train_env", False))
                allowed_groups = ["ori_color_free"] + (["env"] if stage2_train_env else [])
                gaussians.freeze_all_except(allowed_groups)

                # lazy init diffusion trainer (so stage1 doesn't require diffusers)
                from shadow_removal.my_train_text_to_image import DiffusionTrainer

                diffusion_args = Namespace(
                    pretrained_model_name_or_path=opt.diffusion_pretrained_model_name_or_path,
                    revision=None,
                    variant=None,
                    non_ema_revision=None,
                    output_dir=os.path.join(model_path, "diffusion"),
                    logging_dir="logs",
                    report_to="tensorboard" if TENSORBOARD_FOUND else "none",
                    mixed_precision="no",
                    resolution=512,
                    gradient_accumulation_steps=1,
                    max_train_steps=int(opt.iterations) + 1,
                    learning_rate=1e-4,
                    adam_beta1=0.9,
                    adam_beta2=0.999,
                    adam_weight_decay=1e-2,
                    adam_epsilon=1e-8,
                    max_grad_norm=1.0,
                    lr_scheduler="constant",
                    lr_warmup_steps=500,
                    use_ema=False,
                    use_8bit_adam=False,
                    enable_xformers_memory_efficient_attention=False,
                    gradient_checkpointing=False,
                )
                diffusion_trainer = DiffusionTrainer(diffusion_args)
                stage2_started = True

            if diffusion_trainer is None:
                raise RuntimeError("Stage2 is active but diffusion_trainer was not initialized")

            # teacher (shadowed) render: fully detached condition
            with torch.no_grad():
                render_pkg_shadow = render_surfel(
                    viewpoint_cam,
                    gaussians,
                    pipe,
                    background,
                    srgb=opt.srgb,
                    opt=opt,
                    ori_color_override=gaussians.get_ori_color,
                    envmap_override=gaussians.get_envmap_shadow,
                )
                diffuse_shadow = render_pkg_shadow["diffuse_map"].detach()

            diffuse_free = diffusion_trainer.forward_diffuse_free(diffuse_shadow)

            # shadow-free render (trainable: ori_color_free + env)
            render_pkg = render_surfel(
                viewpoint_cam,
                gaussians,
                pipe,
                background,
                srgb=opt.srgb,
                opt=opt,
                ori_color_override=gaussians.get_ori_color_free,
                envmap_override=gaussians.get_envmap,
            )

            spec_free = render_pkg["specular_map"]
            rend_alpha = render_pkg["rend_alpha"]
            image_free = render_pkg["render"]

            # my add: control gradient flow
            # - nonshadow loss + (consistency wrt detached image_free) -> UNet only
            # - consistency -> GS only
            image_unet = torch.clamp(
                diffuse_free + spec_free.detach() + background[:, None, None] * (1 - rend_alpha.detach()),
                0.0,
                1.0,
            )
            image_gs = torch.clamp(
                diffuse_free.detach() + spec_free + background[:, None, None] * (1 - rend_alpha),
                0.0,
                1.0,
            )

            # my add: keep a unified `image` tensor for logging/psnr below
            # (value: diffusion diffuse + GS spec/alpha composite)
            image = image_gs
            viewspace_point_tensor = render_pkg["viewspace_points"]
            visibility_filter = render_pkg["visibility_filter"]
            radii = render_pkg["radii"]

            gt_image = viewpoint_cam.original_image.cuda()

            nonshadow_mask = getattr(viewpoint_cam, "shadow_mask", None)
            if nonshadow_mask is None:
                nonshadow_mask = torch.ones((1, gt_image.shape[-2], gt_image.shape[-1]), device="cuda")
            nonshadow_mask = nonshadow_mask.detach().clamp(0, 1)
            nonshadow_mask3 = nonshadow_mask.repeat(3, 1, 1)

            loss_nonshadow = (torch.abs(image_unet - gt_image) * nonshadow_mask3).sum() / (nonshadow_mask3.sum() + 1e-6)
            loss_consistency_unet = torch.abs(image_unet - image_free.detach()).mean()
            unet_loss = loss_nonshadow + loss_consistency_unet

            loss_consistency_gs = torch.abs(image_gs - image_free).mean()
            gs_loss = loss_consistency_gs

            # my add: env-scope regularization should train GS only
            if USE_ENV_SCOPE and 'refl_strength_map' in render_pkg:
                refls = gaussians.get_refl
                refl_msk_loss = refls[get_outside_msk()].mean()
                gs_loss = gs_loss + REFL_MSK_LOSS_W * refl_msk_loss

            # for logging only
            total_loss = unet_loss + gs_loss

            tb_dict = {
                "loss_dist": torch.zeros((), device="cuda"),
                "loss_normal_render_depth": torch.zeros((), device="cuda"),
                "loss0": float(total_loss.detach().item()),
                "loss_l1": float(loss_nonshadow.detach().item()),
                "loss_normal_smooth": torch.zeros((), device="cuda"),
                "loss_depth_smooth": torch.zeros((), device="cuda"),
                "loss_shadow": 0.0,
            }
            dist_loss = tb_dict["loss_dist"]
            normal_loss = tb_dict["loss_normal_render_depth"]
            loss = torch.tensor(tb_dict["loss0"], device="cuda")
            Ll1 = torch.tensor(tb_dict["loss_l1"], device="cuda")
            normal_smooth_loss = tb_dict["loss_normal_smooth"]
            depth_smooth_loss = tb_dict["loss_depth_smooth"]

            diffusion_trainer.backward_and_step(unet_loss)
            gs_loss.backward()

        else:
            render_pkg = render(viewpoint_cam, gaussians, pipe, background, srgb=opt.srgb, opt=opt)
            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

            gt_image = viewpoint_cam.original_image.cuda()

            total_loss, tb_dict = calculate_loss(viewpoint_cam, gaussians, render_pkg, opt, iteration)
            dist_loss, normal_loss, loss, Ll1, normal_smooth_loss, depth_smooth_loss = tb_dict["loss_dist"], tb_dict["loss_normal_render_depth"], tb_dict["loss0"], tb_dict["loss_l1"], tb_dict["loss_normal_smooth"], tb_dict["loss_depth_smooth"] 

        def get_outside_msk():
            return None if not USE_ENV_SCOPE else torch.sum((gaussians.get_xyz - ENV_CENTER[None])**2, dim=-1) > ENV_RADIUS**2
        
        # my add: stage2 already applied env-scope regularization into gs_loss
        if (not stage2_active) and USE_ENV_SCOPE and 'refl_strength_map' in render_pkg:
            refls = gaussians.get_refl
            refl_msk_loss = refls[get_outside_msk()].mean()
            total_loss += REFL_MSK_LOSS_W * refl_msk_loss
        
        # my add: stage2 already called diffusion_trainer.backward_and_step(total_loss)
        if not stage2_active:
            total_loss.backward()

        iter_end.record()


        with torch.no_grad():
            HAS_RESET0 = False  # 续训安全：先给默认
            # my add: force-save visualization at stage2 start (iter/iter+1/iter+2) for debugging
            stage2_start_iter = shadow_removal_from_iter if stage2_enabled else -1
            force_vis_steps = {stage2_start_iter, stage2_start_iter + 1, stage2_start_iter + 2} if stage2_enabled else set()
            force_stage2_vis = stage2_active and (iteration in force_vis_steps)

            if (iteration % TEST_INTERVAL == 0) or (iteration == first_iter + 1) or (iteration == opt.volume_render_until_iter + 1) or force_stage2_vis:
                # save_training_vis(viewpoint_cam, gaussians, background, render, pipe, opt, iteration, initial_stage)
                # my add: pass stage2/diffusion state for extra visualization
                save_training_vis(
                    viewpoint_cam,
                    gaussians,
                    background,
                    render,
                    pipe,
                    opt,
                    iteration,
                    initial_stage,
                    stage2_active=stage2_active,
                    stage2_enabled=stage2_enabled,
                    shadow_renderer_enabled=shadow_renderer_enabled,
                    diffusion_trainer=diffusion_trainer,
                )

            ema_loss_for_log = 0.4 * loss + 0.6 * ema_loss_for_log
            ema_dist_for_log = 0.4 * dist_loss + 0.6 * ema_dist_for_log
            ema_normal_for_log = 0.4 * normal_loss + 0.6 * ema_normal_for_log
            ema_normal_smooth_for_log = 0.4 * normal_smooth_loss + 0.6 * ema_normal_smooth_for_log
            ema_depth_smooth_for_log = 0.4 * depth_smooth_loss + 0.6 * ema_depth_smooth_for_log
            ema_psnr_for_log = 0.4 * psnr(image, gt_image).mean().double().item() + 0.6 * ema_psnr_for_log
            if iteration % TEST_INTERVAL == 0:
                psnr_test = evaluate_psnr(scene, render, {"pipe": pipe, "bg_color": background, "opt": opt})
            if iteration % 10 == 0:
                shadow_loss_val = tb_dict.get("loss_shadow", 0.0)
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "Shadow": f"{float(shadow_loss_val):.{5}f}",
                    "Distort": f"{ema_dist_for_log:.{5}f}",
                    "Normal": f"{ema_normal_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}",
                    "PSNR-train": f"{ema_psnr_for_log:.{4}f}",
                    "PSNR-test": f"{psnr_test:.{4}f}"
                }
                progress_bar.set_postfix(loss_dict)
                progress_bar.update(10)
            if iteration == TOT_ITER:
                progress_bar.close()

            if tb_writer:
                tb_writer.add_scalar('train_loss_patches/dist_loss', ema_dist_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/normal_loss', ema_normal_for_log, iteration)
            
            # my shadow render在 with torch.no_grad(): 内写其它标量的地方追加
            if tb_writer and "loss_shadow" in tb_dict:
                tb_writer.add_scalar('train_loss_patches/shadow_loss', tb_dict["loss_shadow"], iteration)

            if tb_writer and "loss_env_shadow_mask0" in tb_dict:
                tb_writer.add_scalar('train_loss_patches/env_shadow_mask0_loss', tb_dict["loss_env_shadow_mask0"], iteration)

            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end),
                            testing_iterations, scene, render, {"pipe": pipe, "bg_color": background, "opt":opt})

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)

            # my add: save diffusion UNet periodically during Stage2
            if stage2_active and diffusion_trainer is not None and (iteration % DIFFUSION_SAVE_INTERVAL == 0):
                try:
                    diffusion_save_root = os.path.join(model_path, "diffusion", "checkpoints")
                    diffusion_trainer.save_checkpoint(diffusion_save_root, iteration)
                    print(f"\n[ITER {iteration}] Saving Diffusion UNet -> {diffusion_save_root}")
                except Exception as e:
                    print(f"\n[ITER {iteration}] WARNING: diffusion checkpoint save failed: {e}")

            # Densification
            # if iteration < opt.densify_until_iter and iteration != opt.volume_render_until_iter:
            # my add: skip densification during stage2 (optimizer now contains ori_color_free)
            # my add: fix normal (densify/prop would change geometry -> normals)
            if (not stage2_active) and (fix_normal_from_iter <= 0 or iteration < fix_normal_from_iter) and (iteration < opt.densify_until_iter) and (iteration != opt.volume_render_until_iter):
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter],
                                                                     radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration <= opt.init_until_iter:
                    opacity_reset_intval = 3000
                    densification_interval = 100
                elif iteration <= opt.normal_prop_until_iter :
                    opacity_reset_intval = 3000
                    densification_interval = opt.densification_interval_when_prop
                else:
                    opacity_reset_intval = 3000
                    densification_interval = 100

                if iteration > opt.densify_from_iter and iteration % densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.prune_opacity_threshold, scene.cameras_extent,
                                                size_threshold)

                HAS_RESET0 = False
                if iteration % opacity_reset_intval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    HAS_RESET0 = True
                    outside_msk = get_outside_msk()
                    gaussians.reset_opacity0()
                    gaussians.reset_refl(exclusive_msk=outside_msk)
                if opt.opac_lr0_interval > 0 and (
                        opt.init_until_iter < iteration <= opt.normal_prop_until_iter ) and iteration % opt.opac_lr0_interval == 0:
                    gaussians.set_opacity_lr(opt.opacity_lr)
                if (opt.init_until_iter < iteration <= opt.normal_prop_until_iter ) and iteration % opt.normal_prop_interval == 0:
                    if not HAS_RESET0:
                        outside_msk = get_outside_msk()
                        gaussians.reset_opacity1(exclusive_msk=outside_msk)
                        if iteration > opt.volume_render_until_iter and opt.volume_render_until_iter > opt.init_until_iter:
                            gaussians.dist_color(exclusive_msk=outside_msk)
                            # gaussians.dist_albedo(exclusive_msk=outside_msk)

                        gaussians.reset_scale(exclusive_msk=outside_msk)
                        if opt.opac_lr0_interval > 0 and iteration != opt.normal_prop_until_iter :
                            gaussians.set_opacity_lr(0.0)
                
            # if (iteration >= opt.indirect_from_iter and iteration % MESH_EXTRACT_INTERVAL == 0) or iteration == (opt.indirect_from_iter):
            # my add: skip mesh extraction/update during stage2
            # if (not stage2_active) and ((iteration >= opt.indirect_from_iter and iteration % MESH_EXTRACT_INTERVAL == 0) or iteration == (opt.indirect_from_iter)):
            if (not stage2_active) and ((iteration >= opt.indirect_from_iter and iteration % MESH_EXTRACT_INTERVAL == 0) or iteration == (opt.indirect_from_iter)):
            # my debug
            # if (iteration >= opt.indirect_from_iter) or iteration == (opt.indirect_from_iter):
                if not HAS_RESET0:
                    gaussExtractor.reconstruction(scene.getTrainCameras())
                    if 'ref_real' in dataset.source_path:
                        mesh = gaussExtractor.extract_mesh_unbounded(resolution=opt.mesh_res)
                    else:
                        depth_trunc = (gaussExtractor.radius * 2.0) if opt.depth_trunc < 0  else opt.depth_trunc
                        voxel_size = (depth_trunc / opt.mesh_res) if opt.voxel_size < 0 else opt.voxel_size
                        sdf_trunc = 5.0 * voxel_size if opt.sdf_trunc < 0 else opt.sdf_trunc
                        mesh = gaussExtractor.extract_mesh_bounded(voxel_size=voxel_size, sdf_trunc=sdf_trunc, depth_trunc=depth_trunc)
                    mesh = post_process_mesh(mesh, cluster_to_keep=opt.num_cluster)
                    ply_path = os.path.join(model_path,f'test_{iteration:06d}.ply')
                    o3d.io.write_triangle_mesh(ply_path, mesh)
                    gaussians.update_mesh(mesh)

            if iteration < TOT_ITER:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians.capture(), iteration), scene.model_path + f"/chkpnt{iteration}.pth")

        iteration += 1








# ============================================================
# Utils for training


def select_render_method(iteration, opt, initial_stage):

    if initial_stage:
        render = render_initial
    elif iteration <= opt.volume_render_until_iter:
        render = render_volume
    else:
        # my add: after `env_map_split_from_iter`, switch to split-envmap surfel renderer
        env_map_split_from_iter = int(getattr(opt, "env_map_split_from_iter", -1))
        if env_map_split_from_iter > 0 and iteration >= env_map_split_from_iter:
            render = render_surfel_split_envmap
        else:
            render = render_surfel_diffuse
            # render = render_surfel

    return render


def set_gaussian_para(gaussians, opt, vol=False):
    gaussians.enlarge_scale = opt.enlarge_scale
    gaussians.rough_msk_thr = opt.rough_msk_thr 
    gaussians.init_roughness_value = opt.init_roughness_value
    gaussians.init_refl_value = opt.init_refl_value
    gaussians.refl_msk_thr = opt.refl_msk_thr

def reset_gaussian_para(gaussians, opt):
    gaussians.reset_ori_color()
    # gaussians.freeze_ori_color()
    gaussians.reset_refl_strength(opt.init_refl_value)
    gaussians.reset_roughness(opt.init_roughness_value)
    gaussians.refl_msk_thr = opt.refl_msk_thr
    gaussians.rough_msk_thr = opt.rough_msk_thr




def save_training_vis(
    viewpoint_cam,
    gaussians,
    background,
    render_fn,
    pipe,
    opt,
    iteration,
    initial_stage,
    stage2_active=False,
    stage2_enabled=False,
    shadow_renderer_enabled=False,
    diffusion_trainer=None,
):
    with torch.no_grad():
        def _tonemap_reinhard_for_vis(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
            # Match utils/loss_utils.py::_tonemap_reinhard exactly.
            x = torch.clamp(x, min=0.0)
            return x / (1.0 + x + eps)

        def _tonemap_env_for_vis(x_hwc: torch.Tensor, exposure: float = 1.0) -> torch.Tensor:
            """Tone-map HDR env (H,W,3) -> LDR (H,W,3) in [0,1] for PNG visualization only."""
            x = x_hwc
            x = torch.clamp(x, min=0.0)
            x = x * float(exposure)
            x = x / (1.0 + x)  # Reinhard
            x = torch.pow(x, 1.0 / 2.2)  # display gamma
            return x.clamp(0.0, 1.0)

        def _save_exr_float32(path: str, img_hwc: torch.Tensor) -> bool:
            """Best-effort EXR writer (float32 HWC). Does not affect training if it fails."""
            try:
                # OpenCV (used by some imageio backends) may ship with OpenEXR codec disabled by default.
                # Enabling via env var is safe here because we only use it for debug export.
                os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
                arr = img_hwc.detach().to("cpu").contiguous().numpy().astype(np.float32)
                # imageio selects backend based on extension; EXR support depends on installed plugins.
                imageio.imwrite(path, arr)
                return True
            except Exception as e:
                print(f"[WARN] write EXR failed: {path} ({type(e).__name__}: {e})")
                # Fallback: always save raw HDR values in a portable format.
                # This guarantees we still get the raw data even if EXR codec/plugin is unavailable.
                try:
                    npy_path = os.path.splitext(path)[0] + ".npy"
                    arr = img_hwc.detach().to("cpu").contiguous().numpy().astype(np.float32)
                    np.save(npy_path, arr)
                    print(f"[WARN] saved raw env as NPY fallback -> {npy_path}")
                except Exception as e2:
                    print(f"[WARN] NPY fallback save failed: {path} ({type(e2).__name__}: {e2})")
                return False

        def _vis_unit_normal_from_rend(rend_normal: torch.Tensor, rend_alpha: torch.Tensor) -> torch.Tensor:
            # rend_normal is alpha-weighted accumulation; convert to unit normal map for visualization.
            a = rend_alpha.clamp_min(1e-6)
            n = rend_normal / a
            n = F.normalize(n, dim=0)
            # mask background (low alpha) to neutral gray to avoid confusing colors
            m = (rend_alpha > 1e-3).repeat(3, 1, 1)
            n_vis = n * 0.5 + 0.5
            return torch.where(m, n_vis, torch.full_like(n_vis, 0.5))

        # render_pkg = render_fn(viewpoint_cam, gaussians, pipe, background, srgb=opt.srgb, opt=opt)

        # my add: during stage2, visualize the shadow-free branch as the main panel
        # (use ori_color_free + trainable envmap). Only valid in surfel stage.
        if stage2_active and (render_fn is render_surfel):
            render_pkg = render_surfel(
                viewpoint_cam,
                gaussians,
                pipe,
                background,
                srgb=opt.srgb,
                opt=opt,
                ori_color_override=gaussians.get_ori_color_free,
                envmap_override=gaussians.get_envmap,
            )
        else:
            render_pkg = render_fn(viewpoint_cam, gaussians, pipe, background, srgb=opt.srgb, opt=opt)

        env_hdr = bool(getattr(opt, "env_HDR", False))
        gt_vis = torch.clamp(viewpoint_cam.original_image.cuda(), 0.0, 1.0)
        render_vis = render_pkg["render"]
        if env_hdr:
            render_vis = _tonemap_reinhard_for_vis(render_vis)
        render_vis = torch.clamp(render_vis, 0.0, 1.0)

        # For HDR training, these component maps may exceed 1.0; tonemap for PNG visualization.
        base_color_vis = render_pkg.get("base_color_map", None)
        diffuse_vis = render_pkg.get("diffuse_map", None)
        specular_vis = render_pkg.get("specular_map", None)
        if env_hdr:
            if base_color_vis is not None:
                base_color_vis = _tonemap_reinhard_for_vis(base_color_vis)
            if diffuse_vis is not None:
                diffuse_vis = _tonemap_reinhard_for_vis(diffuse_vis)
            if specular_vis is not None:
                specular_vis = _tonemap_reinhard_for_vis(specular_vis)
        if base_color_vis is not None:
            base_color_vis = torch.clamp(base_color_vis, 0.0, 1.0)
        if diffuse_vis is not None:
            diffuse_vis = torch.clamp(diffuse_vis, 0.0, 1.0)
        if specular_vis is not None:
            specular_vis = torch.clamp(specular_vis, 0.0, 1.0)

        error_map = torch.abs(gt_vis - render_vis)

        if initial_stage:
            visualization_list = [
                gt_vis,
                render_vis,
                render_pkg["rend_alpha"].repeat(3, 1, 1),
                visualize_depth(render_pkg["surf_depth"]),  
                _vis_unit_normal_from_rend(render_pkg["rend_normal"], render_pkg["rend_alpha"]),
                render_pkg["surf_normal"] * 0.5 + 0.5, 
                error_map 
            ]

        elif iteration <= opt.volume_render_until_iter:
            visualization_list = [
                gt_vis,  
                render_vis, 
                base_color_vis if base_color_vis is not None else render_pkg["base_color_map"], 
                diffuse_vis if diffuse_vis is not None else render_pkg["diffuse_map"],      
                specular_vis if specular_vis is not None else render_pkg["specular_map"],  
                render_pkg["refl_strength_map"].repeat(3, 1, 1),  
                render_pkg["roughness_map"].repeat(3, 1, 1),
                render_pkg["rend_alpha"].repeat(3, 1, 1),  
                visualize_depth(render_pkg["surf_depth"]), 
                _vis_unit_normal_from_rend(render_pkg["rend_normal"], render_pkg["rend_alpha"]),
                render_pkg["surf_normal"] * 0.5 + 0.5, 
                error_map
            ]
            if opt.indirect:
                visualization_list += [
                    render_pkg["visibility"].repeat(3, 1, 1),
                    render_pkg["direct_light"],
                    render_pkg["indirect_light"],
                ]

        else:
            visualization_list = [
                gt_vis,  
                render_vis,  
                base_color_vis if base_color_vis is not None else render_pkg["base_color_map"],  
                diffuse_vis if diffuse_vis is not None else render_pkg["diffuse_map"],
                specular_vis if specular_vis is not None else render_pkg["specular_map"],
                render_pkg["refl_strength_map"].repeat(3, 1, 1),  
                render_pkg["roughness_map"].repeat(3, 1, 1),
                render_pkg["rend_alpha"].repeat(3, 1, 1),  
                visualize_depth(render_pkg["surf_depth"]),  
                _vis_unit_normal_from_rend(render_pkg["rend_normal"], render_pkg["rend_alpha"]),
                render_pkg["surf_normal"] * 0.5 + 0.5,  
                error_map, 
            ]

            # my add: visualize gt_normal (requires --read_normal)
            if str(getattr(opt, "read_normal", "") or "").strip():
                gt_normal = getattr(viewpoint_cam, "gt_normal", None)
                if (gt_normal is not None) and (gt_normal.shape[-2:] == render_pkg["rend_normal"].shape[-2:]):
                    gt = F.normalize(gt_normal.to(render_pkg["render"].device), dim=0)
                    visualization_list.insert(10, gt * 0.5 + 0.5)
            # my add: 在render_surfel中也加上间接光可视化
            if opt.indirect:
                visualization_list += [
                    render_pkg["visibility"].repeat(3, 1, 1),
                    render_pkg["direct_light"],
                    render_pkg["indirect_light"],
                ]

        # my shadow_render: 预测阴影（仅当 shadow_render 开启时展示）
        print(
            f"shadow_renderer_enabled = {shadow_renderer_enabled}\n"
            f"shadow_mask in render_pkg = {'shadow_mask' in render_pkg}"
        )

        # my add: visualize unocclusion (if provided by ShadowRenderer)
        # expected: (1,H,W) in render_pkg
        if ("unocclusion" in render_pkg) and (render_pkg["unocclusion"] is not None):
            uo = render_pkg["unocclusion"].clamp(0, 1)
            if uo.shape[0] == 1:
                visualization_list.append(uo.repeat(3, 1, 1))
            else:
                visualization_list.append(uo[:3])

        if shadow_renderer_enabled and ("shadow_mask" in render_pkg):
            pred_sm = render_pkg["shadow_mask"]                 # (1,H,W)
            # GT 阴影（你前面加载时存在 viewpoint_cam.shadow_mask）
            gt_sm = getattr(viewpoint_cam, "shadow_mask", None) # 或改为 gt_shadow_mask
            if gt_sm is not None and gt_sm.shape[-2:] == pred_sm.shape[-2:]:
                visualization_list.append(gt_sm.repeat(3,1,1))    
                visualization_list.append(pred_sm.repeat(3,1,1))    # 预测                  # GT
                diff_sm = torch.abs(pred_sm - gt_sm).repeat(3,1,1)                  # 差异
                visualization_list.append(diff_sm)
            else:
                # 尺寸不匹配时可打印一次调试（可选）
                pass
  

        grid = torch.stack(visualization_list, dim=0)
        grid = make_grid(grid, nrow=4)
        scale = grid.shape[-2] / 800
        grid = F.interpolate(grid[None], (int(grid.shape[-2] / scale), int(grid.shape[-1] / scale)))[0]
        save_image(grid, os.path.join(args.visualize_path, f"{iteration:06d}.png"))

        # my debug: diffusion 去阴影能力测试
        # 目的：debug diffusion 去阴影能力
        # - 非 Stage2：把 render / GT / diffuse / albedo 都送入 diffusion，看输出对比（4x2）
        # - Stage2：对齐训练流程，render/diffuse/albedo 的输入应该来自 teacher（ori_color 渲染）；同时展示 ori_color_free 渲染
        #   输出：{iteration:06d}_diffdebug.png (4行x3列)
        #     行：gt / render / diffuse / albedo
        #     列：ori_color(teacher) / ori_color_free(free) / diffusion(ori_color输入)
        # my add: diffusion debug 是 Stage2 实验的一部分；Stage2 关闭时不应加载 diffusers/额外写图
        if stage2_enabled and (getattr(opt, "diffusion_pretrained_model_name_or_path", "") != ""):
            try:
                # lazy init + cache
                if not hasattr(save_training_vis, "_diffusion_trainer") or (save_training_vis._diffusion_trainer is None):
                    from shadow_removal.my_train_text_to_image import DiffusionTrainer

                    diffusion_args = Namespace(
                        pretrained_model_name_or_path=opt.diffusion_pretrained_model_name_or_path,
                        revision=None,
                        variant=None,
                        non_ema_revision=None,
                        output_dir=os.path.join(args.model_path, "diffusion_debug"),
                        logging_dir="logs",
                        report_to="tensorboard" if TENSORBOARD_FOUND else "none",
                        mixed_precision="no",
                        resolution=512,
                        gradient_accumulation_steps=1,
                        max_train_steps=int(getattr(opt, "iterations", 50000)) + 1,
                        learning_rate=1e-4,
                        adam_beta1=0.9,
                        adam_beta2=0.999,
                        adam_weight_decay=1e-2,
                        adam_epsilon=1e-8,
                        max_grad_norm=1.0,
                        lr_scheduler="constant",
                        lr_warmup_steps=0,
                        use_ema=False,
                        use_8bit_adam=False,
                        enable_xformers_memory_efficient_attention=False,
                        gradient_checkpointing=False,
                    )
                    save_training_vis._diffusion_trainer = DiffusionTrainer(diffusion_args)

                diffusion_trainer = save_training_vis._diffusion_trainer

                stage2_active_local = bool(stage2_active)

                def _to_ldr_dbg(x_chw: torch.Tensor) -> torch.Tensor:
                    x = x_chw.detach()
                    if env_hdr:
                        x = _tonemap_reinhard_for_vis(x)
                    return torch.clamp(x, 0.0, 1.0)

                if stage2_active_local:
                    # teacher render: ori_color + frozen envmap_shadow (if available)
                    teacher_pkg = None
                    try:
                        env_override = gaussians.get_envmap_shadow if hasattr(gaussians, "get_envmap_shadow") else None
                        teacher_pkg = render_fn(
                            viewpoint_cam,
                            gaussians,
                            pipe,
                            background,
                            srgb=opt.srgb,
                            opt=opt,
                            ori_color_override=gaussians.get_ori_color,
                            envmap_override=env_override,
                        )
                    except TypeError:
                        # fallback: render_fn 不支持 override kwargs
                        teacher_pkg = render_fn(viewpoint_cam, gaussians, pipe, background, srgb=opt.srgb, opt=opt)

                    # inputs (all in [0,1])
                    inp_gt = torch.clamp(viewpoint_cam.original_image.cuda(), 0.0, 1.0)

                    inp_teacher_render = _to_ldr_dbg(teacher_pkg["render"])
                    inp_free_render = _to_ldr_dbg(render_pkg["render"])

                    inp_teacher_diffuse = _to_ldr_dbg(teacher_pkg.get("diffuse_map", teacher_pkg["render"]))
                    inp_free_diffuse = _to_ldr_dbg(render_pkg.get("diffuse_map", render_pkg["render"]))

                    inp_teacher_albedo = _to_ldr_dbg(teacher_pkg.get("base_color_map", teacher_pkg["render"]))
                    inp_free_albedo = _to_ldr_dbg(render_pkg.get("base_color_map", render_pkg["render"]))

                    # diffusion outputs (always from left/teacher input of each row)
                    out_gt = torch.clamp(diffusion_trainer.forward_diffuse_free(inp_gt, train_unet=False).detach(), 0.0, 1.0)
                    out_render = torch.clamp(diffusion_trainer.forward_diffuse_free(inp_teacher_render, train_unet=False).detach(), 0.0, 1.0)
                    out_diffuse = torch.clamp(diffusion_trainer.forward_diffuse_free(inp_teacher_diffuse, train_unet=False).detach(), 0.0, 1.0)
                    out_albedo = torch.clamp(diffusion_trainer.forward_diffuse_free(inp_teacher_albedo, train_unet=False).detach(), 0.0, 1.0)

                    # 4 rows x 3 cols (row-major)
                    dbg_list = [
                        # row: gt
                        inp_gt,
                        inp_gt,
                        out_gt,
                        # row: render
                        inp_teacher_render,
                        inp_free_render,
                        out_render,
                        # row: diffuse
                        inp_teacher_diffuse,
                        inp_free_diffuse,
                        out_diffuse,
                        # row: albedo
                        inp_teacher_albedo,
                        inp_free_albedo,
                        out_albedo,
                    ]
                    dbg_grid = make_grid(torch.stack(dbg_list, dim=0), nrow=3)
                    save_image(dbg_grid, os.path.join(args.visualize_path, f"{iteration:06d}_diffdebug.png"))

                else:
                    inp_render = _to_ldr_dbg(render_pkg["render"])
                    inp_gt = torch.clamp(viewpoint_cam.original_image.cuda(), 0.0, 1.0)

                    # diffuse/albedo are available in volume/surfel stages.
                    inp_diffuse = _to_ldr_dbg(render_pkg.get("diffuse_map", render_pkg["render"]))
                    inp_albedo = _to_ldr_dbg(render_pkg.get("base_color_map", render_pkg["render"]))

                    out_from_render = diffusion_trainer.forward_diffuse_free(inp_render, train_unet=False).detach()
                    out_from_gt = diffusion_trainer.forward_diffuse_free(inp_gt, train_unet=False).detach()
                    out_from_diffuse = diffusion_trainer.forward_diffuse_free(inp_diffuse, train_unet=False).detach()
                    out_from_albedo = diffusion_trainer.forward_diffuse_free(inp_albedo, train_unet=False).detach()

                    dbg_list = [
                        inp_render,
                        torch.clamp(out_from_render, 0.0, 1.0),
                        inp_gt,
                        torch.clamp(out_from_gt, 0.0, 1.0),
                        inp_diffuse,
                        torch.clamp(out_from_diffuse, 0.0, 1.0),
                        inp_albedo,
                        torch.clamp(out_from_albedo, 0.0, 1.0),
                    ]
                    dbg_grid = make_grid(torch.stack(dbg_list, dim=0), nrow=2)
                    save_image(dbg_grid, os.path.join(args.visualize_path, f"{iteration:06d}_diffdebug.png"))
            except Exception as e:
                print(f"[ITER {iteration}] WARNING: diffusion debug visualize failed: {e}")

        # my add: stage2 visualization (shadowed / diffusion / stage2 shadow-free)
        #
        # Row 1:
        #   [0,0] diffuse_shadow   : teacher 分支的带阴影 diffuse_map
        #   [0,1] render_shadow    : teacher 分支的带阴影 render（diffuse+specular）
        #
        # Row 2:
        #   [1,0] diffuse_diffusion: diffusion 输出的 shadow-free diffuse（由 diffuse_shadow 输入得到）
        #   [1,1] render_diffusion : diffusion 合成的 shadow-free render
        #                           = diffuse_diffusion + spec_free + bg*(1 - alpha_free)
        #
        # Row 3:
        #   [2,0] diffuse_stage2   : stage2 shadow-free 分支渲染输出的 diffuse_map（由 ori_color_free + env_map_free 得到）
        #   [2,1] render_stage2    : stage2 shadow-free 分支渲染输出的 render（diffuse+specular）
        if stage2_active and diffusion_trainer is not None:
            try:
                render_pkg_shadow = render_surfel(
                    viewpoint_cam,
                    gaussians,
                    pipe,
                    background,
                    srgb=opt.srgb,
                    opt=opt,
                    ori_color_override=gaussians.get_ori_color,
                    envmap_override=gaussians.get_envmap_shadow,
                )
                diffuse_shadow = render_pkg_shadow["diffuse_map"].detach()
                render_shadow = render_pkg_shadow["render"].detach()

                render_pkg_free = render_surfel(
                    viewpoint_cam,
                    gaussians,
                    pipe,
                    background,
                    srgb=opt.srgb,
                    opt=opt,
                    ori_color_override=gaussians.get_ori_color_free,
                    envmap_override=gaussians.get_envmap,
                )
                diffuse_stage2 = render_pkg_free["diffuse_map"].detach()
                render_stage2 = render_pkg_free["render"].detach()
                spec_free = render_pkg_free["specular_map"].detach()
                alpha_free = render_pkg_free["rend_alpha"].detach()

                # For visualization: tonemap HDR components before saving PNG.
                if env_hdr:
                    diffuse_shadow = _tonemap_reinhard_for_vis(diffuse_shadow)
                    render_shadow = _tonemap_reinhard_for_vis(render_shadow)
                    diffuse_stage2 = _tonemap_reinhard_for_vis(diffuse_stage2)
                    render_stage2 = _tonemap_reinhard_for_vis(render_stage2)
                    spec_free = _tonemap_reinhard_for_vis(spec_free)

                diffuse_shadow = torch.clamp(diffuse_shadow, 0.0, 1.0)
                render_shadow = torch.clamp(render_shadow, 0.0, 1.0)
                diffuse_stage2 = torch.clamp(diffuse_stage2, 0.0, 1.0)
                render_stage2 = torch.clamp(render_stage2, 0.0, 1.0)
                spec_free = torch.clamp(spec_free, 0.0, 1.0)

                diffuse_diffusion = diffusion_trainer.forward_diffuse_free(diffuse_shadow, train_unet=False).detach()
                render_diffusion = torch.clamp(
                    diffuse_diffusion + spec_free + background[:, None, None] * (1 - alpha_free),
                    0.0,
                    1.0,
                )

                stage2_list = [
                    diffuse_shadow,
                    render_shadow,
                    diffuse_diffusion,
                    render_diffusion,
                    diffuse_stage2,
                    render_stage2,
                ]
                grid2 = make_grid(torch.stack(stage2_list, dim=0), nrow=2)
                save_image(grid2, os.path.join(args.visualize_path, f"{iteration:06d}_stage2.png"))
            except Exception as e:
                print(f"[ITER {iteration}] WARNING: stage2 visualize failed: {e}")

        if not initial_stage:
            if opt.volume_render_until_iter > opt.init_until_iter and iteration <= opt.volume_render_until_iter:
                env_dict = gaussians.render_env_map_2() 
            else:
                env_dict = gaussians.render_env_map()

            env_hdr = bool(getattr(opt, "env_HDR", False))
            exr_milestones = {15000, 20000, 25000, 30000, 35000, 40000}
            # Also support resume-from-checkpoint: training loop starts from first_iter+1,
            # so we might skip exact milestone; allow saving at milestone+1 too.
            exr_target_iter = None
            if iteration in exr_milestones:
                exr_target_iter = int(iteration)
            elif (iteration - 1) in exr_milestones:
                exr_target_iter = int(iteration - 1)

            if env_hdr and (exr_target_iter is not None):
                # Save ONLY direction2 (env2) raw HDR for debugging.
                exr_path = os.path.join(args.visualize_path, f"{exr_target_iter:06d}_env2_raw.exr")
                if env_dict is not None and ("env2" in env_dict):
                    ok = _save_exr_float32(exr_path, env_dict["env2"])
                    if ok:
                        print(f"[ITER {iteration}] saved raw env2 EXR -> {exr_path}")

            grid = [
                (_tonemap_env_for_vis(env_dict["env1"]).permute(2, 0, 1) if env_hdr else env_dict["env1"].clamp(0.0, 1.0).permute(2, 0, 1)),
                (_tonemap_env_for_vis(env_dict["env2"]).permute(2, 0, 1) if env_hdr else env_dict["env2"].clamp(0.0, 1.0).permute(2, 0, 1)),
            ]
            grid = make_grid(grid, nrow=1, padding=10)
            save_image(grid, os.path.join(args.visualize_path, f"{iteration:06d}_env.png"))

            #myadd: visualize env_map_2
            envdict = gaussians.render_env_map_2()
            if envdict is not None:
                grid2 = [
                    (_tonemap_env_for_vis(envdict["env1"]).permute(2, 0, 1) if env_hdr else envdict["env1"].clamp(0.0, 1.0).permute(2, 0, 1)),
                    (_tonemap_env_for_vis(envdict["env2"]).permute(2, 0, 1) if env_hdr else envdict["env2"].clamp(0.0, 1.0).permute(2, 0, 1)),
                ]
                grid2 = make_grid(grid2, nrow=1, padding=10)
                save_image(grid2, os.path.join(args.visualize_path, f"{iteration:06d}_env_2.png"))
            # my shadow_render: visualize env_shadow_mask (same layout as env_map)
            env_shadow = gaussians.render_env_shadow_mask()
            if env_shadow is not None:
                def _to_rgb_chw(x):
                    x = x.permute(2, 0, 1)
                    if x.shape[0] == 1:
                        x = x.repeat(3, 1, 1)
                    return x

                grid_shadow = [
                    _to_rgb_chw(env_shadow["env1"]),
                    _to_rgb_chw(env_shadow["env2"]),
                ]
                grid_shadow = make_grid(grid_shadow, nrow=1, padding=10)
                save_image(grid_shadow, os.path.join(args.visualize_path, f"{iteration:06d}_env_shadow_mask.png"))

      
NORM_CONDITION_OUTSIDE = False
def prepare_output_and_logger():    
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)

    # my add: record run command
    try:
        cmd_path = os.path.join(args.model_path, "run_command.txt")
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        cmd_parts = [sys.executable] + sys.argv
        cmd_str = " ".join(shlex.quote(x) for x in cmd_parts)
        if cuda_visible != "":
            cmd_str = f"CUDA_VISIBLE_DEVICES={cuda_visible} " + cmd_str
        with open(cmd_path, "a") as f:
            f.write(f"[{datetime.now().isoformat(timespec='seconds')}] cwd={os.getcwd()}\n")
            f.write(cmd_str + "\n\n")
    except Exception as e:
        print(f"[WARN] record run command failed: {e}")

    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    args.visualize_path = os.path.join(args.model_path, "visualize")
    
    os.makedirs(args.visualize_path, exist_ok=True)
    print("Visualization folder: {}".format(args.visualize_path))
    
    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

@torch.no_grad()
def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderkwargs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/reg_loss', Ll1, iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss, iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(tqdm(config['cameras'])):
                    render_pkg = renderFunc(viewpoint, scene.gaussians, **renderkwargs)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        from utils.general_utils import colormap
                        depth = render_pkg["surf_depth"]
                        norm = depth.max()
                        depth = depth / norm
                        depth = colormap(depth.cpu().numpy()[0], cmap='turbo')
                        tb_writer.add_images(config['name'] + "_view_{}/depth".format(viewpoint.image_name), depth[None], global_step=iteration)
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)

                        try:
                            rend_alpha = render_pkg['rend_alpha']
                            rend_normal = render_pkg["rend_normal"] * 0.5 + 0.5
                            surf_normal = render_pkg["surf_normal"] * 0.5 + 0.5
                            tb_writer.add_images(config['name'] + "_view_{}/rend_normal".format(viewpoint.image_name), rend_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/surf_normal".format(viewpoint.image_name), surf_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/rend_alpha".format(viewpoint.image_name), rend_alpha[None], global_step=iteration)

                            rend_dist = render_pkg["rend_dist"]
                            rend_dist = colormap(rend_dist.cpu().numpy()[0])
                            tb_writer.add_images(config['name'] + "_view_{}/rend_dist".format(viewpoint.image_name), rend_dist[None], global_step=iteration)
                        except:
                            pass

                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        torch.cuda.empty_cache()

@torch.no_grad()
def evaluate_psnr(scene, renderFunc, renderkwargs):
    psnr_test = 0.0
    torch.cuda.empty_cache()
    if len(scene.getTestCameras()):
        for viewpoint in scene.getTestCameras():
            render_pkg = renderFunc(viewpoint, scene.gaussians, **renderkwargs)
            image = torch.clamp(render_pkg["render"], 0.0, 1.0)
            gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
            psnr_test += psnr(image, gt_image).mean().double()

        psnr_test /= len(scene.getTestCameras())
        
    torch.cuda.empty_cache()
    return psnr_test





# ============================================================================
# Main function


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument('--env_map_split_from_iter', type=int, default=-1)  # my add
    parser.add_argument('--fix_refl_strength', action='store_true', default=False)  # my add: fix refl strength
    parser.add_argument('--fix_normal', type=int, default=-1)  # my add: fix normal
    parser.add_argument('--read_normal', type=str, default="")  # my add: read_normal
    parser.add_argument('--randomize_shadow_phi', action='store_true', default=False)  # my add: randomize shadow ray azimuth
    parser.add_argument('--env_HDR', action='store_true', default=False)  # my add: env_HDR
    parser.add_argument('--read_envmap', action='store_true', default=False)  #my add: read_envmap
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[10000,15000,20000,30000,40000,50000,60000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[10000,20000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    # Track whether HDR flag was explicitly provided on CLI.
    # This is used to prevent resume from silently overriding user intent.
    args.env_HDR_is_set = "--env_HDR" in sys.argv[1:]
    args.save_iterations.append(args.iterations)
    # args.test_iterations = args.test_iterations + [i for i in range(10000, args.iterations+1, 5000)]
    # args.test_iterations.append(args.volume_render_until_iter)

    
    if not args.model_path:
        # 获取当前时间并格式化为精确到分钟
        current_time = datetime.now().strftime('%m%d_%H%M')
        # 获取args.source_path的最后一个子目录名
        last_subdir = os.path.basename(os.path.normpath(args.source_path))

        
        # 生成带有时间戳和opt属性的简洁输出目录
        args.model_path = os.path.join(
            "./output/", f"{last_subdir}/",
            f"{last_subdir}-{current_time}"
        )

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    # network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    dataset = lp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)
    opt.env_map_split_from_iter = args.env_map_split_from_iter  # my add
    opt.fix_refl_strength = args.fix_refl_strength  # my add: fix refl strength
    opt.fix_normal = args.fix_normal  # my add: fix normal
    opt.read_normal = args.read_normal  # my add: read_normal
    opt.randomize_shadow_phi = args.randomize_shadow_phi  # my add
    opt.env_HDR = args.env_HDR  # my add: env_HDR
    opt.env_HDR_is_set = bool(getattr(args, "env_HDR_is_set", False))
    opt.read_envmap = bool(getattr(args, "read_envmap", False))  #my add: read_envmap
    opt.model_path = args.model_path  # my add: expose output folder for optional debug logs
    training(dataset, opt, pipe, args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.model_path)

    # All done
    print("\nTraining complete.")