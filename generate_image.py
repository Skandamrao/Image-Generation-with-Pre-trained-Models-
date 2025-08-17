#!/usr/bin/env python3
\"\"\"generate_image.py
Simple Stable Diffusion image generation using Hugging Face diffusers.
Set your HUGGINGFACE_TOKEN environment variable before running.
Example:
  python generate_image.py --prompt "A scenic mountain landscape, sunrise" --out_dir outputs
\"\"\"
import os
import argparse
from pathlib import Path
import torch

from diffusers import StableDiffusionPipeline, LMSDiscreteScheduler

def get_pipe(model_name="runwayml/stable-diffusion-v1-5", use_half=False):
    token = os.environ.get("HUGGINGFACE_TOKEN")
    if token is None:
        raise ValueError("Please set HUGGINGFACE_TOKEN environment variable with your Hugging Face token.")

    # Use LMS scheduler for a deterministic-ish generation; change as you like
    scheduler = LMSDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_name,
        scheduler=scheduler,
        use_auth_token=token,
        torch_dtype=(torch.float16 if use_half else torch.float32),
    )
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
        if use_half:
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
    else:
        pipe = pipe.to("cpu")
    return pipe

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt for generation")
    parser.add_argument("--model_name", type=str, default="runwayml/stable-diffusion-v1-5", help="Hugging Face model id")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Directory to save images")
    parser.add_argument("--num_inference_steps", type=int, default=25, help="Number of denoising steps (higher = slower, better)")
    parser.add_argument("--guidance_scale", type=float, default=7.5, help="Classifier-free guidance scale (higher = more adherent to prompt)")
    parser.add_argument("--height", type=int, default=512, help="Image height")
    parser.add_argument("--width", type=int, default=512, help="Image width")
    parser.add_argument("--num_images", type=int, default=1, help="Number of images to generate")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--use_half", action='store_true', help="Use float16 (requires GPU)")
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    pipe = get_pipe(model_name=args.model_name, use_half=args.use_half)

    generator = torch.manual_seed(args.seed) if args.seed is not None else None

    for i in range(args.num_images):
        image = pipe(
            prompt=args.prompt,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        ).images[0]

        file_name = out_path / f"gen_{i+1}.png"
        image.save(file_name)
        print(f"Saved: {file_name}")

if __name__ == '__main__':
    main()
