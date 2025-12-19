#!/usr/bin/env python
# coding=utf-8

import argparse
import logging
from pathlib import Path
import os

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration
from packaging import version
from transformers import CLIPTextModel, CLIPTokenizer
from transformers.utils import ContextManagers

from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from diffusers.utils.import_utils import is_xformers_available

from torch.nn import Conv2d
from torch.nn.parameter import Parameter


logger = get_logger(__name__)


def srgb2linear(u: torch.Tensor) -> torch.Tensor:
	return torch.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)


def linear2srgb(u: torch.Tensor) -> torch.Tensor:
	return torch.where(u <= 0.0031308, 12.92 * u, 1.055 * (u ** (1 / 2.4)) - 0.055)


def deepspeed_zero_init_disabled_context_manager():
	"""Returns context list that disables deepspeed zero.Init when needed."""

	deepspeed_plugin = AcceleratorState().deepspeed_plugin if AcceleratorState().initialized else None
	if deepspeed_plugin is None:
		return []
	return [deepspeed_plugin.zero3_init_context_manager(enable=False)]


def setup_diffusion_model(args):
	"""Mirror of other_ref/other_train_text_to_image.py::setup_diffusion_model.

	Loads scheduler/VAE/UNet and patches UNet conv_in to accept 8 channels.
	"""

	noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")

	with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
		vae = AutoencoderKL.from_pretrained(
			args.pretrained_model_name_or_path,
			subfolder="vae",
			revision=getattr(args, "revision", None),
			variant=getattr(args, "variant", None),
		)

	unet = UNet2DConditionModel.from_pretrained(
		args.pretrained_model_name_or_path,
		subfolder="unet",
		revision=getattr(args, "non_ema_revision", None),
	)

	def _replace_unet_conv_in():
		_weight = unet.conv_in.weight.clone()  # [320, 4, 3, 3]
		_bias = unet.conv_in.bias.clone()  # [320]
		_n_convin_out_channel = unet.conv_in.out_channels

		_weight = _weight.repeat((1, 2, 1, 1))
		_weight *= 0.5

		_new_conv_in = Conv2d(8, _n_convin_out_channel, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))

		unet.config.in_channels = 8
		unet.config["in_channels"] = 8
		_new_conv_in.weight = Parameter(_weight)
		_new_conv_in.bias = Parameter(_bias)
		unet.conv_in = _new_conv_in
		logging.info("Unet conv_in layer is replaced")
		logging.info("Unet config is updated")

	if 8 != unet.config.in_channels:
		_replace_unet_conv_in()

	vae.requires_grad_(False)
	unet.requires_grad_(True)
	unet.train()

	if getattr(args, "use_ema", False):
		ema_unet = UNet2DConditionModel.from_pretrained(
			args.pretrained_model_name_or_path,
			subfolder="unet",
			revision=getattr(args, "revision", None),
			variant=getattr(args, "variant", None),
		)
		ema_unet = EMAModel(ema_unet.parameters(), model_cls=UNet2DConditionModel, model_config=ema_unet.config)
	else:
		ema_unet = None

	if getattr(args, "enable_xformers_memory_efficient_attention", False):
		if is_xformers_available():
			import xformers

			xformers_version = version.parse(xformers.__version__)
			if xformers_version == version.parse("0.0.16"):
				logger.warning(
					"xFormers 0.0.16 may be unstable for training; consider >= 0.0.17."
				)
			unet.enable_xformers_memory_efficient_attention()
		else:
			raise ValueError("xformers is not available. Make sure it is installed correctly")

	if getattr(args, "gradient_checkpointing", False):
		unet.enable_gradient_checkpointing()

	if getattr(args, "use_8bit_adam", False):
		try:
			import bitsandbytes as bnb
		except ImportError as exc:
			raise ImportError(
				"Please install bitsandbytes to use 8-bit Adam. Run: `pip install bitsandbytes`."
			) from exc
		optimizer_cls = bnb.optim.AdamW8bit
	else:
		optimizer_cls = torch.optim.AdamW

	optimizer = optimizer_cls(
		unet.parameters(),
		lr=args.learning_rate,
		betas=(args.adam_beta1, args.adam_beta2),
		weight_decay=args.adam_weight_decay,
		eps=args.adam_epsilon,
	)

	return unet, vae, noise_scheduler, optimizer, ema_unet


class DiffusionTrainer:
	"""Online shadow-removal diffusion wrapper.

	Inputs:
	  - diffuse_shadow: render_pkg["diffuse_map"] (B,3,H,W) in [0,1]
	Outputs:
	  - diffuse_free: predicted diffuse without shadow (B,3,H,W) in [0,1]

	This class is designed to be called step-by-step from the Gaussian training loop later.
	"""

	def __init__(self, args):
		self.args = args

		# Accelerator (reused from HF script pattern)
		logging_dir = Path(args.output_dir, args.logging_dir)
		accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
		self.accelerator = Accelerator(
			gradient_accumulation_steps=args.gradient_accumulation_steps,
			mixed_precision=args.mixed_precision,
			log_with=args.report_to,
			project_config=accelerator_project_config,
		)

		self.unet, self.vae, self.noise_scheduler, self.optimizer, self.ema_unet = setup_diffusion_model(args)

		# Text encoder/tokenizer kept to mirror reference (empty prompt conditioning)
		self.tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
		self.text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
		self.text_encoder.requires_grad_(False)

		self.lr_scheduler = get_scheduler(
			args.lr_scheduler,
			optimizer=self.optimizer,
			num_warmup_steps=args.lr_warmup_steps * args.gradient_accumulation_steps,
			num_training_steps=args.max_train_steps * args.gradient_accumulation_steps,
		)

		self.unet, self.optimizer, self.lr_scheduler = self.accelerator.prepare(
			self.unet, self.optimizer, self.lr_scheduler
		)
		self.vae.to(self.accelerator.device)
		self.text_encoder.to(self.accelerator.device)
		if self.ema_unet:
			self.ema_unet.to(self.accelerator.device)

		self.weight_dtype = torch.float32
		if self.accelerator.mixed_precision == "fp16":
			self.weight_dtype = torch.float16
		elif self.accelerator.mixed_precision == "bf16":
			self.weight_dtype = torch.bfloat16

	def _get_empty_prompt_hidden_states(self):
		text_inputs = self.tokenizer(
			"",
			padding="max_length",
			max_length=self.tokenizer.model_max_length,
			truncation=True,
			return_tensors="pt",
		)
		text_input_ids = text_inputs.input_ids.to(self.accelerator.device)
		encoder_hidden_states = self.text_encoder(text_input_ids, return_dict=False)[0]
		return encoder_hidden_states

	def _resize_to_model_resolution(self, x: torch.Tensor):
		# Reference code resizes camera/GT to resolution; here we keep original and resize tensors.
		target_res = getattr(self.args, "resolution", 512) or 512
		target_res = int(target_res)
		target_res = (target_res // 8) * 8
		if target_res <= 0:
			target_res = 512

		H, W = x.shape[-2:]
		if H == target_res and W == target_res:
			return x, (H, W)
		x_resized = F.interpolate(x, size=(target_res, target_res), mode="bilinear", align_corners=False)
		return x_resized, (H, W)

	def forward_diffuse_free(self, diffuse_shadow: torch.Tensor, train_unet: bool = True) -> torch.Tensor:
		"""Forward UNet+VAE to predict shadow-free diffuse.

		Keeps gradients w.r.t. UNet params and diffuse_shadow.
		"""

		# self.unet.train()
		# my add: allow eval-mode forward for visualization
		if train_unet:
			self.unet.train()
		else:
			self.unet.eval()

		# my add: accept both (3,H,W) and (B,3,H,W)
		squeeze_batch = False
		if diffuse_shadow.dim() == 3 and diffuse_shadow.shape[0] == 3:
			diffuse_shadow = diffuse_shadow.unsqueeze(0)
			squeeze_batch = True
		# if diffuse_shadow.dim() != 4 or diffuse_shadow.shape[1] != 3:
		# 	raise ValueError(f"diffuse_shadow must be (B,3,H,W), got {tuple(diffuse_shadow.shape)}")
		if diffuse_shadow.dim() != 4 or diffuse_shadow.shape[1] != 3:
			raise ValueError(
				f"diffuse_shadow must be (3,H,W) or (B,3,H,W), got {tuple(diffuse_shadow.shape)}"
			)

		diffuse_shadow = diffuse_shadow.to(self.accelerator.device)

		diffuse_shadow_resized, (H0, W0) = self._resize_to_model_resolution(diffuse_shadow)

		# Match reference dtype handling
		diffuse_gt = diffuse_shadow_resized.to(dtype=self.weight_dtype)

		with self.accelerator.autocast():
			encoder_hidden_states = self._get_empty_prompt_hidden_states()

			latents = self.vae.encode(diffuse_gt).latent_dist.sample() * self.vae.config.scaling_factor
			noise = torch.randn_like(latents)
			bsz = latents.shape[0]
			timesteps = torch.randint(
				0,
				self.noise_scheduler.config.num_train_timesteps,
				(bsz,),
				device=latents.device,
			).long()
			noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

			# For condition, use the input diffuse itself (shadowed diffuse)
			condition_latents = self.vae.encode(diffuse_gt).latent_dist.sample() * self.vae.config.scaling_factor

			unet_input = torch.cat((noisy_latents, condition_latents), dim=1)
			model_pred_latent = self.unet(unet_input, timesteps, encoder_hidden_states, return_dict=False)[0]

			pred = self.vae.decode(
				(model_pred_latent / self.vae.config.scaling_factor).to(self.vae.post_quant_conv.bias.dtype),
				return_dict=False,
			)[0]

		pred = torch.clamp(pred, 0.0, 1.0)
		if pred.shape[-2:] != (H0, W0):
			pred = F.interpolate(pred, size=(H0, W0), mode="bilinear", align_corners=False)

		# my add: keep output shape consistent with input
		if squeeze_batch and pred.shape[0] == 1:
			pred = pred[0]
		return pred

	def backward_and_step(self, loss: torch.Tensor, retain_graph: bool = False):
		self.accelerator.backward(loss, retain_graph=retain_graph)
		if self.accelerator.sync_gradients:
			self.accelerator.clip_grad_norm_(self.unet.parameters(), self.args.max_grad_norm)
		self.optimizer.step()
		self.lr_scheduler.step()
		self.optimizer.zero_grad(set_to_none=True)

		if getattr(self.args, "use_ema", False) and self.ema_unet:
			self.ema_unet.step(self.unet.parameters())

	# my add: save UNet/optimizer state periodically from outer training loop
	def save_checkpoint(self, save_root: str, step: int):
		"""Save current UNet + optimizer/scheduler states.

		This is intentionally minimal and safe for single/multi-process via Accelerator.
		"""
		if not self.accelerator.is_main_process:
			return
		os.makedirs(save_root, exist_ok=True)
		ckpt_dir = os.path.join(save_root, f"step{int(step):06d}")
		os.makedirs(ckpt_dir, exist_ok=True)

		unet_to_save = self.accelerator.unwrap_model(self.unet)
		unet_to_save.save_pretrained(os.path.join(ckpt_dir, "unet"))

		# Save optimizer/scheduler for potential resume
		state = {
			"step": int(step),
			"optimizer": self.optimizer.state_dict(),
			"lr_scheduler": self.lr_scheduler.state_dict(),
		}
		self.accelerator.save(state, os.path.join(ckpt_dir, "train_state.pt"))

		# Optional EMA: keep hook here if you enable it later
		# if getattr(self.args, "use_ema", False) and self.ema_unet is not None:
		# 	# Diffusers EMAModel holds shadow params; saving it robustly depends on diffusers version.
		# 	pass


def parse_args(input_args=None):
	"""Minimal arg surface to instantiate DiffusionTrainer (keeps names consistent with reference)."""

	parser = argparse.ArgumentParser(description="Shadow-removal diffusion wrapper (online)")
	parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
	parser.add_argument("--revision", type=str, default=None)
	parser.add_argument("--variant", type=str, default=None)
	parser.add_argument("--non_ema_revision", type=str, default=None)

	parser.add_argument("--output_dir", type=str, default="sd-model-finetuned")
	parser.add_argument("--logging_dir", type=str, default="logs")
	parser.add_argument("--report_to", type=str, default="tensorboard")
	parser.add_argument("--mixed_precision", type=str, default="no", choices=["no", "fp16", "bf16"])

	parser.add_argument("--resolution", type=int, default=512)
	parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
	parser.add_argument("--max_train_steps", type=int, default=1000000)

	parser.add_argument("--learning_rate", type=float, default=1e-4)
	parser.add_argument("--adam_beta1", type=float, default=0.9)
	parser.add_argument("--adam_beta2", type=float, default=0.999)
	parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
	parser.add_argument("--adam_epsilon", type=float, default=1e-8)
	parser.add_argument("--max_grad_norm", type=float, default=1.0)
	parser.add_argument("--lr_scheduler", type=str, default="constant")
	parser.add_argument("--lr_warmup_steps", type=int, default=500)

	parser.add_argument("--use_ema", action="store_true")
	parser.add_argument("--use_8bit_adam", action="store_true")
	parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")
	parser.add_argument("--gradient_checkpointing", action="store_true")

	if input_args is not None:
		return parser.parse_args(input_args)
	return parser.parse_args()

