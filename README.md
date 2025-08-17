# Image Generation with Stable Diffusion
This project shows how to generate images from text prompts using Hugging Face `diffusers` (Stable Diffusion).
It includes a Python script for local/Colab use, a Colab notebook, sample prompts, and instructions.

## Requirements
- Python 3.8 - 3.11
- A GPU is strongly recommended for Stable Diffusion (NVIDIA with CUDA).
- A Hugging Face account and a **HUGGINGFACE_TOKEN** with access to `runwayml/stable-diffusion-v1-5` or `stabilityai/stable-diffusion-2` models (public models may require accepting model license on HF).

## Files
- `generate_image.py` - main script to generate images from prompts (local machine / VS Code)
- `requirements.txt` - Python dependencies
- `colab_stable_diffusion.ipynb` - Google Colab notebook to run in the cloud (GPU)
- `sample_prompts.txt` - a few example prompts to try
- `README.md` - this file

## Quickstart (VS Code / Local)
1. Extract this repo and open it in VS Code.
2. Create and activate a virtual environment.
   ```bash
   python -m venv venv
   # Windows
   venv\\Scripts\\activate
   # macOS / Linux
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Set your Hugging Face token as an environment variable:
   - Windows (PowerShell):
     ```powershell
     setx HUGGINGFACE_TOKEN "hf_your_token_here"
     ```
   - macOS / Linux (bash):
     ```bash
     export HUGGINGFACE_TOKEN="hf_your_token_here"
     ```
5. Run generation (example):
   ```bash
   python generate_image.py --prompt "A fantasy landscape, sunrise, ultra detailed" --out_dir outputs --num_inference_steps 30 --guidance_scale 7.5
   ```
6. Generated images will be saved in the `outputs/` folder.

## Notes & Troubleshooting
- If you don't have a GPU, try running the Colab notebook (free GPUs available, but limited).
- The first run will download model weights (~2-4 GB depending on model).
- If you see errors about accessing the model, make sure your HF token has the proper scope and that you accepted the model license on Hugging Face website.
- For low VRAM, use `--model_name runwayml/stable-diffusion-v1-5` with `torch_dtype=float16` and `--use_half` flags and ensure `torch.cuda.is_available()`.