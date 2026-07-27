"""
Gradio Web Demo — Voice to Portrait + Diffusion Enhancement
─────────────────────────────────────────────────────────────
Pipeline:
  1. User records / uploads a voice clip
  2. User types a text description of the person's appearance
  3. GAN Voice Encoder + Generator produces an initial portrait
  4. Stable Diffusion img2img enhances the portrait guided by the text
  5. Both the raw GAN portrait and the final enhanced portrait are shown

Usage:
  python app/demo.py
  python app/demo.py --checkpoint checkpoints/best_model.pt --share
"""

import gc
import sys
import argparse
from pathlib import Path

import torch
import numpy as np
import gradio as gr
from PIL import Image, ImageFilter, ImageEnhance

# ── resolve project root so sibling packages import correctly ──────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.generate import load_model, generate_portrait

# ── add the diffusion folder to path ──────────────────────────────────────
DIFFUSION_DIR = PROJECT_ROOT / "facegenerationusingdiffusion"
sys.path.insert(0, str(DIFFUSION_DIR))

from enhance_face import load_pipeline


# ─────────────────────────────────────────────
# Globals  (loaded once at startup)
# ─────────────────────────────────────────────
_encoder   = None
_generator = None
_device    = None
_sd_pipe   = None   # Stable Diffusion img2img pipeline


# ─────────────────────────────────────────────
# Model Initialisation
# ─────────────────────────────────────────────
def init_models(checkpoint_path: str, device_str: str = "auto") -> None:
    global _encoder, _generator, _device, _sd_pipe

    if device_str == "auto":
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        _device = torch.device(device_str)

    print(f"[INFO] Loading GAN models from {checkpoint_path} ...")
    _encoder, _generator = load_model(checkpoint_path, _device)
    print(f"[OK] GAN models loaded on {_device}")

    print("[INFO] Loading Stable Diffusion img2img pipeline ...")
    _sd_pipe = load_pipeline(str(_device))
    print("[OK] Diffusion pipeline ready")


# ─────────────────────────────────────────────
# Upscale helper (PIL→PIL, no disk I/O)
# ─────────────────────────────────────────────
def _upscale_pil(pil_img: Image.Image, scale: int = 4) -> Image.Image:
    """Upscale a PIL image in memory (no temp file needed)."""
    new_size = (pil_img.width * scale, pil_img.height * scale)
    img = pil_img.resize(new_size, Image.BICUBIC)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.5, percent=120, threshold=3))
    img = ImageEnhance.Contrast(img).enhance(1.15)
    return img


# ─────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────
PROMPT_BASE = (
    "photorealistic portrait of {subject}, natural skin texture, "
    "detailed face, soft studio lighting, sharp focus, 4k, "
    "professional photography, neutral background"
)
NEGATIVE_PROMPT = (
    "blurry, pixelated, noisy, deformed, ugly, extra limbs, "
    "cartoon, painting, watercolor, bad anatomy, disfigured, "
    "mutation, duplicate face, low quality, oversaturated"
)


def _build_prompt(description: str) -> str:
    subject = description.strip() if description.strip() else "a person"
    return PROMPT_BASE.format(subject=subject)


# ─────────────────────────────────────────────
# Core pipeline function
# ─────────────────────────────────────────────
def run_pipeline(
    audio_path: str,
    description: str,
    seg_dur: float,
    strength: float,
) -> tuple:
    """
    Full pipeline:
      voice  →  GAN portrait  →  SD img2img enhancement  →  final portrait
    Returns (gan_portrait: PIL, enhanced_portrait: PIL, status: str)
    """
    # ── guard ──────────────────────────────────────────────────────────────
    if audio_path is None:
        return None, None, "❌ Please record or upload a voice clip first."

    # ── Step 1: GAN — voice → portrait ────────────────────────────────────
    try:
        portrait_np = generate_portrait(
            audio_path=audio_path,
            encoder=_encoder,
            generator=_generator,
            device=_device,
            sample_rate=16000,
            segment_duration=float(seg_dur),
        )
        gan_img = Image.fromarray(portrait_np, mode="RGB")
    except Exception as e:
        return None, None, f"❌ GAN error: {e}"

    # ── Step 2: Diffusion — portrait → enhanced portrait ──────────────────
    try:
        # 2a. Upscale the low-res GAN output before passing to SD
        upscaled = _upscale_pil(gan_img, scale=4)
        input_for_sd = upscaled.resize((512, 512), Image.BICUBIC)

        # 2b. Build the prompt from the user's text description
        prompt = _build_prompt(description)

        # 2c. Run Stable Diffusion img2img directly (bypass module-level globals)
        enhanced = _sd_pipe(
            prompt=prompt,
            image=input_for_sd,
            strength=float(strength),
            guidance_scale=7.5,
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=50,
        ).images[0]

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except Exception as e:
        # SD failed — still return the raw GAN output so the user sees something
        return gan_img, None, f"⚠️ GAN succeeded — Diffusion error: {e}"

    status = (
        "✅ Done!\n"
        f"  • Voice  →  GAN portrait generated\n"
        f"  • Enhanced with description: \"{description.strip() or 'a person'}\""
    )
    return gan_img, enhanced, status


# ─────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────
def build_demo() -> gr.Blocks:
    with gr.Blocks(
        title="Voice → Portrait + Diffusion Enhancement",
    ) as demo:

        gr.Markdown(
            """
# 🎙️ Voice → Portrait → Enhancement Pipeline
### Step 1: Generate a portrait from your voice &nbsp;|&nbsp; Step 2: Enhance it with a text description
---
            """,
        )

        # ── INPUTS ROW ────────────────────────────────────────────────────
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                gr.Markdown("### 🎤 Voice Input")
                audio_input = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="Record or upload a WAV / MP3",
                    format="wav",
                )
                gr.Markdown(
                    "_Speak clearly for 3–10 seconds. "
                    "The GAN will predict a face from your voice characteristics._"
                )

            with gr.Column(scale=1):
                gr.Markdown("### ✏️ Text Description")
                description_input = gr.Textbox(
                    label="Describe the person's appearance",
                    placeholder=(
                        "e.g. a middle-aged South Asian man with a beard and glasses"
                    ),
                    lines=4,
                    max_lines=6,
                )
                gr.Markdown(
                    "_This description guides the Stable Diffusion enhancement step. "
                    "Be as specific as you like (age, gender, ethnicity, hair, etc.)._"
                )

        # ── GENERATE BUTTON ───────────────────────────────────────────────
        with gr.Row():
            generate_btn = gr.Button(
                "🚀 Generate & Enhance Portrait", variant="primary", size="lg"
            )

        # ── ADVANCED OPTIONS ──────────────────────────────────────────────
        with gr.Accordion("⚙️ Advanced Options", open=False):
            with gr.Row():
                segment_dur = gr.Slider(
                    minimum=1.0, maximum=10.0, value=3.0, step=0.5,
                    label="Audio Segment Duration (s)",
                    info="How many seconds of audio the GAN uses",
                )
                strength_slider = gr.Slider(
                    minimum=0.2, maximum=0.9, value=0.5, step=0.05,
                    label="Diffusion Strength",
                    info=(
                        "0 = keep GAN structure, 1 = full SD hallucination. "
                        "0.4–0.6 is usually best."
                    ),
                )

        gr.Markdown("---")

        # ── OUTPUTS ROW ───────────────────────────────────────────────────
        with gr.Row(equal_height=True):
            with gr.Column(scale=1):
                gr.Markdown("### 🖼️ Raw GAN Portrait")
                gan_output = gr.Image(
                    label="GAN Output (voice only)",
                    type="pil",
                    height=320,
                    width=320,
                    elem_id="gan-output",
                )

            with gr.Column(scale=1):
                gr.Markdown("### ✨ Enhanced Portrait (Diffusion)")
                enhanced_output = gr.Image(
                    label="Final Enhanced Portrait",
                    type="pil",
                    height=320,
                    width=320,
                    elem_id="enhanced-output",
                )

        status_box = gr.Textbox(
            label="Status",
            interactive=False,
            value="Waiting for input...",
            lines=3,
        )

        gr.Markdown("---")
        gr.Markdown(
            """
### 📖 How It Works
| Step | What happens | Technology |
|------|--------------|------------|
| 1 | Extract voice features | Log-Mel Spectrogram (Librosa) |
| 2 | Encode voice → face embedding | CNN Voice Encoder (6-layer) |
| 3 | Decode embedding → portrait | GAN Face Decoder (Progressive Upsampling + Self-Attention) |
| 4 | Upscale the GAN portrait 4× | Bicubic + Unsharp Mask |
| 5 | Refine with text description | Stable Diffusion v1-5 img2img |

> **Tip:** A lower *Diffusion Strength* (≈ 0.35) keeps the face closer to what the GAN predicted.
> A higher strength (≈ 0.65) lets the diffusion model add more detail guided by your text.

---
*Built with PyTorch · Gradio · Librosa · Diffusers · Stable Diffusion*
            """
        )

        # ── EVENT WIRING ──────────────────────────────────────────────────
        generate_btn.click(
            fn=run_pipeline,
            inputs=[audio_input, description_input, segment_dur, strength_slider],
            outputs=[gan_output, enhanced_output, status_box],
            api_name="generate",
        )

    return demo


# ─────────────────────────────────────────────
# CLI entry-point
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Launch Voice→Portrait→Enhancement Gradio demo"
    )
    parser.add_argument(
        "--checkpoint", default="./checkpoints/best_model.pt",
        help="Path to the GAN checkpoint .pt file",
    )
    parser.add_argument("--host",   default="0.0.0.0")
    parser.add_argument("--port",   type=int, default=7860)
    parser.add_argument("--share",  action="store_true", help="Create public Gradio link")
    parser.add_argument("--device", default="auto", help="cpu / cuda / auto")
    args = parser.parse_args()

    init_models(args.checkpoint, args.device)
    demo = build_demo()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        theme=gr.themes.Soft(
            primary_hue="violet",
            secondary_hue="blue",
            neutral_hue="gray",
        ),
    )


if __name__ == "__main__":
    main()
