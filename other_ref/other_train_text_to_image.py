#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import logging
import math
import os
import random
import shutil
from contextlib import nullcontext
from pathlib import Path

import accelerate
import datasets
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv2d
from torch.nn.parameter import Parameter
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed
from datasets import load_dataset
from huggingface_hub import create_repo, upload_folder
from packaging import version
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from transformers.utils import ContextManagers
from PIL import Image
import datetime
from torchvision.transforms.functional import pil_to_tensor, resize
from torchvision.transforms import InterpolationMode
import json
import matplotlib.pyplot as plt
from gaussian_renderer import render, compute_flashlight_defer, get_cam_pos, get_world_pos
import diffusers
from diffusers import AutoencoderKL, DDPMScheduler, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel, compute_dream_and_update_latents, compute_snr
from diffusers.utils import check_min_version, deprecate, is_wandb_available, make_image_grid
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.import_utils import is_xformers_available
from diffusers.utils.torch_utils import is_compiled_module

from utils.image_transforms import Augment_RGB_torch

from utils.image_utils import srgb2linear, linear2srgb
from scene import Scene, GaussianModel
from utils.loss_utils import l1_loss, ssim
import torchvision

if is_wandb_available():
    import wandb


# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.29.0.dev0")

logger = get_logger(__name__, log_level="INFO")

DATASET_NAME_MAPPING = {
    "lambdalabs/naruto-blip-captions": ("image", "text"),
}


def save_model_card(
    args,
    repo_id: str,
    images: list = None,
    repo_folder: str = None,
):
    img_str = ""
    if len(images) > 0:
        image_grid = make_image_grid(images, 1, len(args.validation_prompts))
        image_grid.save(os.path.join(repo_folder, "val_imgs_grid.png"))
        img_str += "![val_imgs_grid](./val_imgs_grid.png)\n"

    model_description = f"""
# Text-to-image finetuning - {repo_id}

This pipeline was finetuned from **{args.pretrained_model_name_or_path}** on the **{args.dataset_name}** dataset. Below are some example images generated with the finetuned pipeline using the following prompts: {args.validation_prompts}: \n
{img_str}

## Pipeline usage

You can use the pipeline like so:

```python
from diffusers import DiffusionPipeline
import torch

pipeline = DiffusionPipeline.from_pretrained("{repo_id}", torch_dtype=torch.float16)
prompt = "{args.validation_prompts[0]}"
image = pipeline(prompt).images[0]
image.save("my_image.png")
```

## Training info

These are the key hyperparameters used during training:

* Epochs: {args.num_train_epochs}
* Learning rate: {args.learning_rate}
* Batch size: {args.train_batch_size}
* Gradient accumulation steps: {args.gradient_accumulation_steps}
* Image resolution: {args.resolution}
* Mixed-precision: {args.mixed_precision}

"""
    wandb_info = ""
    if is_wandb_available():
        wandb_run_url = None
        if wandb.run is not None:
            wandb_run_url = wandb.run.url

    if wandb_run_url is not None:
        wandb_info = f"""
More information on all the CLI arguments and the environment are available on your [`wandb` run page]({wandb_run_url}).
"""

    model_description += wandb_info

    model_card = load_or_create_model_card(
        repo_id_or_path=repo_id,
        from_training=True,
        license="creativeml-openrail-m",
        base_model=args.pretrained_model_name_or_path,
        model_description=model_description,
        inference=True,
    )

    tags = ["stable-diffusion", "stable-diffusion-diffusers", "text-to-image", "diffusers", "diffusers-training"]
    model_card = populate_model_card(model_card, tags=tags)

    model_card.save(os.path.join(repo_folder, "README.md"))

def myPSNR(tar_img, prd_img):
    tar_img = tar_img.squeeze(0)
    prd_img = pil_to_tensor(prd_img)
    prd_img = prd_img / 255.0
    imdff = torch.clamp(prd_img,0,1) - torch.clamp(tar_img,0,1)
    rmse = (imdff**2).mean().sqrt()
    ps = 20*torch.log10(1/rmse)
    return ps

def batch_PSNR(img1, img2, average=True):
    PSNR = []
    for im1, im2 in zip(img1, img2):
        psnr = myPSNR(im1, im2)
        PSNR.append(psnr)
    return sum(PSNR)/len(PSNR) if average else sum(PSNR)

def log_validation(val_dataloader, vae, text_encoder, tokenizer, unet, noise_scheduler, args, accelerator, weight_dtype, epoch):
    logger.info("Running validation... ")

    pipeline = StableDiffusionPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        vae=accelerator.unwrap_model(vae),
        text_encoder=accelerator.unwrap_model(text_encoder),
        tokenizer=tokenizer,
        unet=accelerator.unwrap_model(unet),
        scheduler=noise_scheduler,  # accelerator.unwrap_model(noise_scheduler),
        safety_checker=None,
        revision=args.revision,
        variant=args.variant,
        torch_dtype=weight_dtype
    )

    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    if args.enable_xformers_memory_efficient_attention:
        pipeline.enable_xformers_memory_efficient_attention()

    if args.seed is None:
        generator = None
    else:
        generator = torch.Generator(device=accelerator.device).manual_seed(args.seed)

    images = []
    
    val_psnr = []
    for i, val_data in enumerate(val_dataloader):
        with torch.no_grad():
            if torch.backends.mps.is_available():
                autocast_ctx = nullcontext()
            else:
                autocast_ctx = torch.autocast(accelerator.device.type)

            with autocast_ctx:
                gt_image = val_data['pixel_values']
                condition_image = val_data['conditioning_pixel_values']
                batch_size = condition_image.shape[0]
                validation_prompts = args.validation_prompts * batch_size

                height, width = gt_image.shape[-2:]

                out_images = pipeline(condition_image, validation_prompts, num_inference_steps=20, generator=generator).images
                out_images = [image.crop((0, 0, width, height)) for image in out_images]

            if i == 0:
                images.append(out_images[0])

            val_psnr.append(batch_PSNR(gt_image, out_images))


    avg_psnr = sum(val_psnr) / len(val_dataloader)

    logger.info("[Ep %d \t PSNR SIDD: %.4f\t ] " % (epoch, avg_psnr))

    for tracker in accelerator.trackers:
        if tracker.name == "tensorboard":
            np_images = np.stack([np.asarray(img) for img in images])
            tracker.writer.add_images("validation", np_images, epoch, dataformats="NHWC")
            tracker.writer.add_scalar("validation_psnr", avg_psnr, epoch)
        elif tracker.name == "wandb":
            tracker.log(
                {
                    "validation": [
                        wandb.Image(image, caption=f"{i}: {args.validation_prompts[i]}")
                        for i, image in enumerate(images)
                    ]
                }
            )
        else:
            logger.warning(f"image logging not implemented for {tracker.name}")

    for idx, img in enumerate(images):
        img.save(os.path.join(args.output_dir, f"val_image_epoch{epoch}_idx{idx}.png"))

    del pipeline
    torch.cuda.empty_cache()

    return images


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--input_perturbation", type=float, default=0, help="The scale of input perturbation. Recommended 0.1."
    )
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        # required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        # required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help=(
            "The name of the Dataset (from the HuggingFace hub) to train on (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that 🤗 Datasets can understand."
        ),
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help=(
            "A folder containing the training data. Folder contents must follow the structure described in"
            " https://huggingface.co/docs/datasets/image_dataset#imagefolder. In particular, a `metadata.jsonl` file"
            " must exist to provide the captions for the images. Ignored if `dataset_name` is specified."
        ),
    ),
    parser.add_argument(
        "--image_column", type=str, default="image", help="The column of the dataset containing an image."
    )
    parser.add_argument(
        "--conditioning_image_column",
        type=str,
        default="conditioning_image",
        help="The column of the dataset containing the controlnet conditioning image.",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default="text",
        help="The column of the dataset containing a caption or a list of captions.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        ),
    )
    parser.add_argument(
        "--max_test_samples",
        type=int,
        default=10,
        help=(
            "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        ),
    )
    parser.add_argument(
        "--validation_prompts",
        type=str,
        default=None,
        nargs="+",
        help=("A set of prompts evaluated every `--validation_epochs` and logged to `--report_to`."),
    )
    parser.add_argument(
        "--validation_images",
        type=str,
        default=None,
        nargs="+",
        help=(
            "A set of paths to the controlnet conditioning image be evaluated every `--validation_epochs`"
            " and logged to `--report_to`. Provide either a matching number of `--validation_prompt`s, a"
            " a single `--validation_prompt` to be used with all `--validation_image`s, or a single"
            " `--validation_image` that will be used with all `--validation_prompt`s."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="sd-model-finetuned",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )
    # TODO 记得 fix seed
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--center_crop",
        default=False,
        action="store_true",
        help=(
            "Whether to center crop the input images to the resolution. If not set, the images will be randomly"
            " cropped. The images will be resized to the resolution first before cropping."
        ),
    )
    parser.add_argument(
        "--random_flip",
        action="store_true",
        help="whether to randomly flip images horizontally",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=1, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--val_batch_size", type=int, default=1, help="Batch size (per device) for the val dataloader."
    )
    parser.add_argument("--num_train_epochs", type=int, default=10000000)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--snr_gamma",
        type=float,
        default=None,
        help="SNR weighting gamma to be used if rebalancing the loss. Recommended value is 5.0. "
        "More details here: https://arxiv.org/abs/2303.09556.",
    )
    parser.add_argument(
        "--dream_training",
        action="store_true",
        help=(
            "Use the DREAM training method, which makes training more efficient and accurate at the ",
            " expense of doing an extra forward pass. See: https://arxiv.org/abs/2312.00210",
        ),
    )
    parser.add_argument(
        "--dream_detail_preservation",
        type=float,
        default=1.0,
        help="Dream detail preservation factor p (should be greater than 0; default=1.0, as suggested in the paper)",
    )
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA model.")
    parser.add_argument(
        "--non_ema_revision",
        type=str,
        default=None,
        # required=False,
        help=(
            "Revision of pretrained non-ema model identifier. Must be a branch, tag or git identifier of the local or"
            " remote repository specified with --pretrained_model_name_or_path."
        ),
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--prediction_type",
        type=str,
        default=None,
        help="The prediction_type that shall be used for training. Choose between 'epsilon' or 'v_prediction' or leave `None`. If left to `None` the default prediction type of the scheduler: `noise_scheduler.config.prediction_type` is chosen.",
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=3750,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints are only suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--enable_xformers_memory_efficient_attention", action="store_true", help="Whether or not to use xformers."
    )
    parser.add_argument("--noise_offset", type=float, default=0, help="The scale of noise offset.")
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=1,
        help="Run validation every X steps.",
    )
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="text2image-fine-tune",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )
    parser.add_argument(
        "--num_train_timesteps",
        type=int,
        default=None,
        help="set num_train_timesteps.",
    )

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    # Sanity checks
    if args.dataset_name is None and args.train_data_dir is None:
        raise ValueError("Need either a dataset name or a training folder.")

    # default to using the same revision for the non-ema model if not specified
    if args.non_ema_revision is None:
        args.non_ema_revision = args.revision

    return args

augment   = Augment_RGB_torch()
transforms_aug = [method for method in dir(augment) if callable(getattr(augment, method)) if not method.startswith('_')] 
def make_train_dataset(args, tokenizer, accelerator):
    # Get the datasets: you can either provide your own training and evaluation files (see below)
    # or specify a Dataset from the hub (the dataset will be downloaded automatically from the datasets Hub).

    # In distributed training, the load_dataset function guarantees that only one local process can concurrently
    # download the dataset.
    if args.dataset_name is not None:
        # Downloading and loading a dataset from the hub.
        dataset = load_dataset(
            args.dataset_name,
            args.dataset_config_name,
            cache_dir=args.cache_dir,
        )
    else:
        if args.train_data_dir is not None:
            dataset = load_dataset(
                args.train_data_dir,
                trust_remote_code=True,
                cache_dir=None,
                # cache_dir=args.cache_dir,
                # data_dir=args.data_dir
            )
        # See more about loading custom images at
        # https://huggingface.co/docs/datasets/v2.0.0/en/dataset_script

    # Preprocessing the datasets.
    # We need to tokenize inputs and targets.
    column_names = dataset["train"].column_names

    # 6. Get the column names for input/target.
    if args.image_column is None:
        image_column = column_names[0]
        logger.info(f"image column defaulting to {image_column}")
    else:
        image_column = args.image_column
        if image_column not in column_names:
            raise ValueError(
                f"`--image_column` value '{args.image_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    if args.caption_column is None:
        caption_column = column_names[1]
        logger.info(f"caption column defaulting to {caption_column}")
    else:
        caption_column = args.caption_column
        if caption_column not in column_names:
            raise ValueError(
                f"`--caption_column` value '{args.caption_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    if args.conditioning_image_column is None:
        conditioning_image_column = column_names[2]
        logger.info(f"conditioning image column defaulting to {conditioning_image_column}")
    else:
        conditioning_image_column = args.conditioning_image_column
        if conditioning_image_column not in column_names:
            raise ValueError(
                f"`--conditioning_image_column` value '{args.conditioning_image_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    def tokenize_captions(examples, is_train=True):
        captions = []
        for caption in examples[caption_column]:
            if isinstance(caption, str):
                captions.append(caption)
            elif isinstance(caption, (list, np.ndarray)):
                # take a random caption if there are multiple
                captions.append(random.choice(caption) if is_train else caption[0])
            else:
                raise ValueError(
                    f"Caption column `{caption_column}` should contain either strings or lists of strings."
                )
        inputs = tokenizer(
            captions, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
        )
        return inputs.input_ids

    image_transforms = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )


    def preprocess_train(examples):
        images = [image.convert("RGB") for image in examples[image_column]]
        images = [image_transforms(image) for image in images]

        conditioning_images = [image.convert("RGB") for image in examples[conditioning_image_column]]
        conditioning_images = [image_transforms(image) for image in conditioning_images]


        scaled_ps = args.resolution
        for i in range(len(images)):
            augment.rotate = random.randint(-20, 20)
            apply_trans = transforms_aug[random.randint(0, 8)]  # image augment
            images[i] = getattr(augment, apply_trans)(images[i])
            conditioning_images[i] = getattr(augment, apply_trans)(conditioning_images[i])

            H = images[i].shape[1]
            W = images[i].shape[2]
            if H-scaled_ps!=0 or W-scaled_ps!=0:
                r = np.random.randint(0, H - scaled_ps + 1)
                c = np.random.randint(0, W - scaled_ps + 1)
                images[i] = images[i] [:, r:r + scaled_ps, c:c + scaled_ps]
                conditioning_images[i] = conditioning_images[i] [:, r:r + scaled_ps, c:c + scaled_ps]

        examples["pixel_values"] = images
        examples["conditioning_pixel_values"] = conditioning_images
        examples["input_ids"] = tokenize_captions(examples)

        return examples

    with accelerator.main_process_first():
        if args.max_train_samples is not None:
            dataset["train"] = dataset["train"].shuffle(seed=args.seed).select(range(args.max_train_samples))
        # Set the training transforms
        train_dataset = dataset["train"].with_transform(preprocess_train)

    return train_dataset

def make_val_dataset(args, tokenizer, accelerator):
    # Get the datasets: you can either provide your own training and evaluation files (see below)
    # or specify a Dataset from the hub (the dataset will be downloaded automatically from the datasets Hub).

    # In distributed training, the load_dataset function guarantees that only one local process can concurrently
    # download the dataset.
    if args.dataset_name is not None:
        # Downloading and loading a dataset from the hub.
        dataset = load_dataset(
            args.dataset_name,
            args.dataset_config_name,
            cache_dir=args.cache_dir,
        )
    else:
        if args.train_data_dir is not None:
            dataset = load_dataset(
                args.train_data_dir,
                trust_remote_code=True
                # cache_dir=args.cache_dir,
                # data_dir=args.data_dir
            )
        # See more about loading custom images at
        # https://huggingface.co/docs/datasets/v2.0.0/en/dataset_script

    # Preprocessing the datasets.
    # We need to tokenize inputs and targets.
    column_names = dataset["test"].column_names

    # 6. Get the column names for input/target.
    if args.image_column is None:
        image_column = column_names[0]
        logger.info(f"image column defaulting to {image_column}")
    else:
        image_column = args.image_column
        if image_column not in column_names:
            raise ValueError(
                f"`--image_column` value '{args.image_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    if args.caption_column is None:
        caption_column = column_names[1]
        logger.info(f"caption column defaulting to {caption_column}")
    else:
        caption_column = args.caption_column
        if caption_column not in column_names:
            raise ValueError(
                f"`--caption_column` value '{args.caption_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    if args.conditioning_image_column is None:
        conditioning_image_column = column_names[2]
        logger.info(f"conditioning image column defaulting to {conditioning_image_column}")
    else:
        conditioning_image_column = args.conditioning_image_column
        if conditioning_image_column not in column_names:
            raise ValueError(
                f"`--conditioning_image_column` value '{args.conditioning_image_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    def tokenize_captions(examples, is_train=True):
        captions = []
        for caption in examples[caption_column]:
            if isinstance(caption, str):
                captions.append(caption)
            elif isinstance(caption, (list, np.ndarray)):
                # take a random caption if there are multiple
                captions.append(random.choice(caption) if is_train else caption[0])
            else:
                raise ValueError(
                    f"Caption column `{caption_column}` should contain either strings or lists of strings."
                )
        inputs = tokenizer(
            captions, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
        )
        return inputs.input_ids

    image_transforms = transforms.Compose(
        [
            transforms.ToTensor(),
        ]
    )

    def conditioning_image_transforms(image):
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
        image = transform(image)
        height, width = image.shape[-2:]
        img_multiple_of = 8
        H, W = ((height + img_multiple_of) // img_multiple_of) * img_multiple_of, (
            (width + img_multiple_of) // img_multiple_of) * img_multiple_of
        padh = H - height if height % img_multiple_of != 0 else 0
        padw = W - width if width % img_multiple_of != 0 else 0
        image_pad = F.pad(image, (0, padw, 0, padh), 'reflect')

        return image_pad

    def preprocess_test(examples):
        images = [image.convert("RGB") for image in examples[image_column]]
        images = [image_transforms(image) for image in images]

        conditioning_images = [image.convert("RGB") for image in examples[conditioning_image_column]]
        conditioning_images = [conditioning_image_transforms(image) for image in conditioning_images]

        examples["pixel_values"] = images
        examples["conditioning_pixel_values"] = conditioning_images
        examples["input_ids"] = tokenize_captions(examples)

        return examples

    with accelerator.main_process_first():
        if args.max_test_samples is not None:
            dataset["test"] = dataset["test"].select(range(args.max_test_samples))
        # Set the testing transforms
        test_dataset = dataset["test"].with_transform(preprocess_test)

    return test_dataset

def collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()

    conditioning_pixel_values = torch.stack([example["conditioning_pixel_values"] for example in examples])
    conditioning_pixel_values = conditioning_pixel_values.to(memory_format=torch.contiguous_format).float()

    input_ids = torch.stack([example["input_ids"] for example in examples])

    return {
        "pixel_values": pixel_values,
        "conditioning_pixel_values": conditioning_pixel_values,
        "input_ids": input_ids,
    }

def deepspeed_zero_init_disabled_context_manager():
    """
    returns either a context list that includes one that will disable zero.Init or an empty context list
    """
    deepspeed_plugin = AcceleratorState().deepspeed_plugin if accelerate.state.is_initialized() else None
    if deepspeed_plugin is None:
        return []

    return [deepspeed_plugin.zero3_init_context_manager(enable=False)]

def setup_diffusion_model(args):
    """
    Sets up a single diffusion model, VAE, noise scheduler, optimizer, and EMA model based on args.
    """
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")

    # 64 分辨率的小图 VAE fix住
    with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
        vae = AutoencoderKL.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision, variant=args.variant
        )

    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="unet", revision=args.non_ema_revision
    )

    def _replace_unet_conv_in():
        # replace the first layer to accept 8 in_channels
        _weight = unet.conv_in.weight.clone()  # [320, 4, 3, 3]
        _bias = unet.conv_in.bias.clone()  # [320]
        # new conv_in channel
        _n_convin_out_channel = unet.conv_in.out_channels

        _weight = _weight.repeat((1, 2, 1, 1))  # Keep selected channel(s)
        # half the activation magnitude
        _weight *= 0.5
        _new_conv_in = Conv2d(
            8, _n_convin_out_channel, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)
        )

        # replace config
        unet.config.in_channels = 8
        unet.config["in_channels"] = 8
        _new_conv_in.weight = Parameter(_weight)
        _new_conv_in.bias = Parameter(_bias)
        unet.conv_in = _new_conv_in
        logging.info("Unet conv_in layer is replaced")
        logging.info("Unet config is updated")
        return
    
    # Adapt input layers
    if 8 != unet.config.in_channels:
        _replace_unet_conv_in()

    # Freeze vae and text_encoder and set unet to trainable
    vae.requires_grad_(False)
    unet.requires_grad_(True)
    unet.train()

    # Create EMA for the unet.
    if args.use_ema:
        ema_unet = UNet2DConditionModel.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="unet", revision=args.revision, variant=args.variant
        )
        ema_unet = EMAModel(ema_unet.parameters(), model_cls=UNet2DConditionModel, model_config=ema_unet.config)
    else:
        ema_unet = None

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warning(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    # Initialize the optimizer
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb

        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )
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

def my_main(
    model_path,
    main_args, # A single args object for global settings
    args_list, # A list of parsed argument objects
    scene,
    albedos,
    rms,
    normals, 
    world_positions,
    light_distances,
    mlp_intensity,
    render_nonflash,
):
    logging_dir = os.path.join(main_args.output_dir, main_args.logging_dir)
    accelerator_project_config = ProjectConfiguration(project_dir=main_args.output_dir, logging_dir=logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=main_args.gradient_accumulation_steps,
        mixed_precision=main_args.mixed_precision,
        log_with=main_args.report_to,
        project_config=accelerator_project_config,
    )

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if main_args.seed is not None:
        set_seed(main_args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if main_args.output_dir is not None:
            os.makedirs(main_args.output_dir, exist_ok=True)

    # Shared components
    tokenizer = CLIPTokenizer.from_pretrained(
        main_args.pretrained_model_name_or_path, subfolder="tokenizer", revision=main_args.revision
    )
    text_encoder = CLIPTextModel.from_pretrained(
        main_args.pretrained_model_name_or_path, subfolder="text_encoder", revision=main_args.revision, variant=main_args.variant
    )
    text_encoder.requires_grad_(False)

    # Create multiple model setups
    unets, vaes, noise_schedulers, optimizers, lr_schedulers, ema_unets = [], [], [], [], [], []
    
    for i, args in enumerate(args_list):
        # vae, noise_scheduler 
        unet, vae, noise_scheduler, optimizer, ema_unet = setup_diffusion_model(args)
        unets.append(unet)
        vaes.append(vae)
        noise_schedulers.append(noise_scheduler)
        optimizers.append(optimizer)
        if ema_unet:
            ema_unets.append(ema_unet)

    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                for i, model in enumerate(models):
                    model.save_pretrained(os.path.join(output_dir, f"unet_{i}"))
                    
                    # make sure to pop weight so that corresponding model is not saved again
                    weights.pop()
                
                # Save EMA models
                for i, ema_unet in enumerate(ema_unets):
                    if ema_unet:
                        ema_unet.save_pretrained(os.path.join(output_dir, f"unet_{i}_ema"))

        def load_model_hook(models, input_dir):
            # loadema models
            for i, ema_unet in enumerate(ema_unets):
                if ema_unet:
                    load_model = EMAModel.from_pretrained(os.path.join(input_dir, f"unet_{i}_ema"), model_cls=UNet2DConditionModel)
                    ema_unet.load_state_dict(load_model.state_dict())
                    ema_unet.to(accelerator.device)
            
            for i in range(len(unets)):
                # pop models so that they are not loaded again
                model = models.pop()

                # load diffusers style into model
                load_model = UNet2DConditionModel.from_pretrained(input_dir, subfolder=f"unet_{i}")
                model.register_to_config(**load_model.config)

                model.load_state_dict(load_model.state_dict())
                del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if main_args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    # For mixed precision training we cast all non-trainable weigths to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Move text_encode and vae to gpu and cast to weight_dtype
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    for vae in vaes:
        vae.to(accelerator.device, dtype=weight_dtype)

    # Prepare models and schedulers
    prepared_unets, prepared_optimizers, prepared_lr_schedulers = [], [], []
    for i in range(len(unets)):
        # Here we compute the total training steps based on `num_train_epochs` and `gradient_accumulation_steps`.
        # For now, we just use main_args for this calculation, assuming all models train for the same duration.
        num_update_steps_per_epoch = math.ceil(len(albedos) / main_args.gradient_accumulation_steps)
        if main_args.max_train_steps is None:
            main_args.max_train_steps = main_args.num_train_epochs * num_update_steps_per_epoch
        
        lr_scheduler = get_scheduler(
            args_list[i].lr_scheduler,
            optimizer=optimizers[i],
            num_warmup_steps=args_list[i].lr_warmup_steps * accelerator.num_processes,
            num_training_steps=main_args.max_train_steps * accelerator.num_processes,
        )
        
        unet, optimizer, lr_scheduler = accelerator.prepare(unets[i], optimizers[i], lr_scheduler)
        prepared_unets.append(unet)
        prepared_optimizers.append(optimizer)
        prepared_lr_schedulers.append(lr_scheduler)
    
    unets, optimizers, lr_schedulers = prepared_unets, prepared_optimizers, prepared_lr_schedulers

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(albedos) / main_args.gradient_accumulation_steps)
    # Afterwards we recalculate our number of training epochs
    main_args.num_train_epochs = math.ceil(main_args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(main_args))
        # Pop non-serializable objects from the config
        tracker_config.pop("validation_prompts", None)
        tracker_config.pop("validation_images", None)
        accelerator.init_trackers(main_args.tracker_project_name, tracker_config)

    # Train!
    total_batch_size = main_args.train_batch_size * accelerator.num_processes * main_args.gradient_accumulation_steps
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(albedos)}")
    logger.info(f"  Num Epochs = {main_args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {main_args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {main_args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {main_args.max_train_steps}")
    
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if main_args.resume_from_checkpoint:
        if main_args.resume_from_checkpoint != "latest":
            path = os.path.basename(main_args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(main_args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(f"Checkpoint '{main_args.resume_from_checkpoint}' does not exist. Starting a new training run.")
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(main_args.output_dir, path))
            global_step = int(path.split("-")[1])
            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, main_args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    flash_cameras = [cam for cam in scene.getTrainCameras() if hasattr(cam, 'isFlash') and cam.isFlash]

    # Initialize lists to store the latest images for each viewpoint
    num_views = len(albedos)
    latest_albedos = [None] * num_views
    # latest_roughnesses = [None] * num_views
    # latest_metallics = [None] * num_views
    latest_flashlights = [None] * num_views

    

    for epoch in range(first_epoch, main_args.num_train_epochs):
        # Create a permutation of indices
        indices = torch.randperm(len(albedos))
        
        # Iterate over the shuffled indices
        for step_idx in range(len(albedos)):
            idx = indices[step_idx]
            
            # Access data using the shuffled index
            albedo_tensor = albedos[idx]
            rms_tensor = rms[idx] 
            normal_tensor = normals[idx]
            render_nonflash_tensor = render_nonflash[idx]
            viewpoint_camera = flash_cameras[idx]
            world_pos = world_positions[idx]
            light_distance = light_distances[idx]

            with accelerator.accumulate(*unets):
                # Get shared text embeddings
                text_inputs = tokenizer("", padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
                text_input_ids = text_inputs.input_ids.to(accelerator.device)
                encoder_hidden_states = text_encoder(text_input_ids, return_dict=False)[0]

                # --- Process Albedo (Model 0) ---
                unet_albedo, vae_albedo, noise_scheduler_albedo = unets[0], vaes[0], noise_schedulers[0]
                albedo_gt = albedo_tensor.to(accelerator.device, dtype=weight_dtype)
                
                latents_albedo = vae_albedo.encode(albedo_gt).latent_dist.sample() * vae_albedo.config.scaling_factor
                noise_albedo = torch.randn_like(latents_albedo)
                bsz = latents_albedo.shape[0]
                timesteps = torch.randint(0, noise_scheduler_albedo.config.num_train_timesteps, (bsz,), device=latents_albedo.device).long()
                noisy_latents_albedo = noise_scheduler_albedo.add_noise(latents_albedo, noise_albedo, timesteps)
                
                # For condition, we use the ground truth albedo itself
                condition_latents_albedo = vae_albedo.encode(albedo_gt).latent_dist.sample() * vae_albedo.config.scaling_factor
                
                unet_input_albedo = torch.cat((noisy_latents_albedo, condition_latents_albedo), dim=1)
                model_pred_albedo_latent = unet_albedo(unet_input_albedo, timesteps, encoder_hidden_states, return_dict=False)[0]
                

                # Decode latents to images
                # TODO 爆显存了，model_pred_albedo 是负的
                model_pred_albedo = vae_albedo.decode(
                    (model_pred_albedo_latent / vae_albedo.config.scaling_factor).to(vae_albedo.post_quant_conv.bias.dtype),
                    return_dict=False
                )[0]

                # Remove batch dimension before permute (B, C, H, W) -> (C, H, W)
                albedo_chw = model_pred_albedo.squeeze(0).permute(1, 2, 0)
                albedo_chw = torch.clamp(albedo_chw, 0.0, 1.0)

                # # --- Process RMS (Model 1) ---
                # # TODO 后续可能把condition 换成 image_gt
                # unet_rms, vae_rms, noise_scheduler_rms = unets[1], vaes[1], noise_schedulers[1]
                # rms_gt = rms_tensor.to(accelerator.device, dtype=weight_dtype)

                # latents_rms = vae_rms.encode(rms_gt).latent_dist.sample() * vae_rms.config.scaling_factor
                # noise_rms = torch.randn_like(latents_rms)
                # noisy_latents_rms = noise_scheduler_rms.add_noise(latents_rms, noise_rms, timesteps)

                # # For condition, we use the ground truth rms itself
                # condition_latents_rms = vae_rms.encode(rms_gt).latent_dist.sample() * vae_rms.config.scaling_factor

                # unet_input_rms = torch.cat((noisy_latents_rms, condition_latents_rms), dim=1)
                # model_pred_rms_latent = unet_rms(unet_input_rms, timesteps, encoder_hidden_states, return_dict=False)[0]

                # model_pred_rms = vae_rms.decode(
                #     (model_pred_rms_latent / vae_rms.config.scaling_factor).to(vae_rms.post_quant_conv.bias.dtype),
                #     return_dict=False
                # )[0]

                # model_pred_roughness = torch.clamp(model_pred_rms[:,0:1,:,:], 0.0, 1.0)
                # model_pred_metallic = torch.clamp(model_pred_rms[:,1:2,:,:], 0.0, 1.0)

                # roughness_chw = model_pred_roughness.squeeze(0).permute(1, 2, 0)
                # metallic_chw = model_pred_metallic.squeeze(0).permute(1, 2, 0)

                roughness_chw = torch.ones_like(albedo_chw[..., :1])
                metallic_chw = torch.zeros_like(albedo_chw[..., :1])

                gt_image = viewpoint_camera.original_image.cuda().detach()
                light_dir = (viewpoint_camera.camera_center.detach() - world_pos.detach())

                flashlight_defer, _ = compute_flashlight_defer(
                    normals=normal_tensor.detach(),
                    view_dirs=light_dir,
                    albedo=albedo_chw,
                    roughness=roughness_chw,
                    metallic=metallic_chw,
                    light_dir=light_dir,
                    light_color=torch.tensor([1.0, 1.0, 1.0], device=world_pos.device),
                    light_distance=light_distance.detach(),
                    light_intensity=mlp_intensity.detach(),
                    tau=1e-6,
                )
                
                image = linear2srgb(srgb2linear(render_nonflash_tensor) + flashlight_defer)
                # image = linear2srgb(render_nonflash_tensor + flashlight_defer)


                loss = l1_loss(image, gt_image)

                # Store the latest generated images for the current viewpoint
                latest_albedos[idx] = model_pred_albedo.detach().cpu()
                # latest_roughnesses[idx] = model_pred_roughness.detach().cpu()
                # latest_metallics[idx] = model_pred_metallic.detach().cpu()
                latest_flashlights[idx] = flashlight_defer.detach().cpu()

                accelerator.backward(loss, retain_graph=True)
                
                if accelerator.sync_gradients:
                    # 将所有模型的参数合并，然后进行一次总的梯度裁剪
                    all_params = []
                    for i, unet in enumerate(unets):
                        all_params.extend(unet.parameters())
                    accelerator.clip_grad_norm_(all_params, main_args.max_grad_norm)                
                
                for opt in optimizers:
                    opt.step()
                for sched in lr_schedulers:
                    sched.step()
                for opt in optimizers:
                    opt.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                for i, ema in enumerate(ema_unets):
                    if ema:
                        ema.step(unets[i].parameters())
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": loss.detach().item()}, step=global_step)

                if global_step % main_args.checkpointing_steps == 0:
                    if accelerator.is_main_process:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                #         if main_args.checkpoints_total_limit is not None:
                #             checkpoints = os.listdir(main_args.output_dir)
                #             checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                #             checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                #             # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                #             if len(checkpoints) >= main_args.checkpoints_total_limit:
                #                 num_to_remove = len(checkpoints) - main_args.checkpoints_total_limit + 1
                #                 removing_checkpoints = checkpoints[0:num_to_remove]

                #                 logger.info(
                #                     f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                #                 )
                #                 for ckpt in removing_checkpoints:
                #                     shutil.rmtree(os.path.join(main_args.output_dir, ckpt))
                        
                        save_path = os.path.join(model_path, f"checkpoint-{global_step}")
                        # accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")
                        
                        # Create directories for saving materials
                        albedo_path = os.path.join(save_path, "albedo")
                        roughness_path = os.path.join(save_path, "roughness")
                        metallic_path = os.path.join(save_path, "metallic")
                        flashlight_path = os.path.join(save_path, "flashlight_defer")
                        os.makedirs(albedo_path, exist_ok=True)
                        os.makedirs(roughness_path, exist_ok=True)
                        os.makedirs(metallic_path, exist_ok=True)
                        os.makedirs(flashlight_path, exist_ok=True)

                        # Save all the latest material images
                        for i in range(num_views):
                            if latest_albedos[i] is not None:
                                fname = f"view_{i}.png"
                                
                                # Save albedo
                                albedo = torch.clamp(latest_albedos[i], 0.0, 1.0)
                                if albedo.shape[0] == 1:
                                    albedo = albedo.squeeze(0)
                                torchvision.utils.save_image(albedo, os.path.join(albedo_path, fname))

                                # # Save roughness
                                # roughness = torch.clamp(latest_roughnesses[i], 0.0, 1.0)
                                # if roughness.shape[0] == 1:
                                #     roughness = roughness.squeeze(0)
                                # if roughness.shape[0] == 1:
                                #     roughness = roughness.squeeze(0)
                                # roughness_vis = roughness.unsqueeze(0).repeat(3, 1, 1)
                                # torchvision.utils.save_image(roughness_vis, os.path.join(roughness_path, fname))

                                # # Save metallic
                                # metallic = torch.clamp(latest_metallics[i], 0.0, 1.0)
                                # if metallic.shape[0] == 1:
                                #     metallic = metallic.squeeze(0)
                                # if metallic.shape[0] == 1:
                                #     metallic = metallic.squeeze(0)
                                # metallic_vis = metallic.unsqueeze(0).repeat(3, 1, 1)
                                # torchvision.utils.save_image(metallic_vis, os.path.join(metallic_path, fname))

                                # Save flashlight_defer
                                flashlight = torch.clamp(latest_flashlights[i], 0.0, 1.0)
                                if flashlight.ndim == 3 and flashlight.shape[-1] == 3:
                                    flashlight = flashlight.permute(2, 0, 1)
                                torchvision.utils.save_image(flashlight, os.path.join(flashlight_path, fname))

                        torch.cuda.empty_cache()

            logs = {"step_loss": loss.detach().item()}
            for i, sched in enumerate(lr_schedulers):
                logs[f"lr_{i}"] = sched.get_last_lr()[0]
            progress_bar.set_postfix(**logs)

            if global_step >= main_args.max_train_steps:
                break
        
        if global_step >= main_args.max_train_steps:
            break
    
    # Create the pipeline using the trained modules and save it.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        for i, unet in enumerate(unets):
            unet = accelerator.unwrap_model(unet)
            if ema_unets and len(ema_unets) > i and ema_unets[i]:
                ema_unets[i].copy_to(unet.parameters())
            
            # Serialize the final model
            pipeline = StableDiffusionPipeline.from_pretrained(
                args_list[i].pretrained_model_name_or_path,
                text_encoder=accelerator.unwrap_model(text_encoder),
                vae=accelerator.unwrap_model(vaes[i]),
                unet=unet,
                tokenizer=tokenizer,
            )
            pipeline.save_pretrained(os.path.join(main_args.output_dir, f"model_{i}"))

    accelerator.end_training()
