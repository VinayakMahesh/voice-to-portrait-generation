import gc
import os
import torch
from PIL import Image, ImageFilter, ImageEnhance
from diffusers import StableDiffusionImg2ImgPipeline


# ── CONFIG ─────────────────────────────────────────────────────────────────
INPUT_IMAGE    = "generated_face.png"
OUTPUT_IMAGE   = "enhanced_face.png"
UPSCALE_FACTOR = 8
STRENGTH       = 0.5
GUIDANCE_SCALE = 7.5
STEPS          = 50
# ───────────────────────────────────────────────────────────────────────────

# Default prompt used when running as a standalone script.
# When imported as a module (e.g. by demo.py), the caller builds
# its own prompt and passes it directly to the SD pipeline.
PROMPT = (
    "photorealistic portrait of a person, natural skin texture, "
    "detailed face, soft studio lighting, sharp focus, 4k, "
    "professional photography, neutral background"
)

NEGATIVE_PROMPT = (
    "blurry, pixelated, noisy, deformed, ugly, extra limbs, "
    "cartoon, painting, watercolor, bad anatomy, disfigured, "
    "mutation, duplicate face, low quality, oversaturated"
)


def upscale_image(image_path: str, scale_factor: int) -> Image.Image:
    print(f"[1/3] Upscaling image {scale_factor}x...")
    img = Image.open(image_path).convert("RGB")
    original_size = img.size
    new_size = (img.width * scale_factor, img.height * scale_factor)
    img = img.resize(new_size, Image.BICUBIC)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.5, percent=120, threshold=3))
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.15)
    print(f"   {original_size} -> {img.size} OK")
    img.save("upscaled_intermediate.png")
    return img


def load_pipeline(device: str) -> StableDiffusionImg2ImgPipeline:
    print(f"[2/3] Loading Stable Diffusion on {device}...")

    sd_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False
    ).to(device)

    sd_pipe.enable_attention_slicing()

    if os.path.exists("lora_celeba/final"):
        from peft import PeftModel
        sd_pipe.unet = PeftModel.from_pretrained(sd_pipe.unet, "lora_celeba/final")
        print("   CelebA LoRA loaded OK")
    else:
        print("   No LoRA found - using base SD")

    print("   Pipeline ready OK")
    return sd_pipe


def run_img2img(
    sd_pipe: StableDiffusionImg2ImgPipeline,
    upscaled_image: Image.Image,
    strength: float,
    steps: int = STEPS
) -> Image.Image:
    """Run img2img using an already-loaded pipeline."""
    print(f"[3/3] Running img2img (strength={strength})...")
    print(f"      {int((1-strength)*100)}% GAN structure kept, "
          f"{int(strength*100)}% SD realism added")

    image = upscaled_image.resize((512, 512), Image.BICUBIC)

    result = sd_pipe(
        prompt=PROMPT,
        image=image,
        strength=strength,
        guidance_scale=GUIDANCE_SCALE,
        negative_prompt=NEGATIVE_PROMPT,
        num_inference_steps=steps,
    ).images[0]

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def make_comparison(original_path: str, upscaled: Image.Image, final: Image.Image):
    """Save a side-by-side: Original | Upscaled | Final"""
    from PIL import ImageDraw
    original = Image.open(original_path).resize((512, 512), Image.NEAREST)
    upscaled_resized = upscaled.resize((512, 512), Image.BICUBIC)

    comparison = Image.new("RGB", (512 * 3 + 20, 512 + 60), (30, 30, 30))
    comparison.paste(original,         (0,          30))
    comparison.paste(upscaled_resized, (512 + 10,   30))
    comparison.paste(final,            (1024 + 20,  30))

    draw = ImageDraw.Draw(comparison)
    draw.text((200,  8), "Original GAN",   fill=(200, 200, 200))
    draw.text((680,  8), "Upscaled",        fill=(200, 200, 200))
    draw.text((1180, 8), "Final (img2img)", fill=(200, 200, 200))

    comparison.save("comparison.png")
    print("   Comparison saved -> comparison.png")


def run_strength_sweep(sd_pipe: StableDiffusionImg2ImgPipeline, upscaled_image: Image.Image):
    """Generate 4 versions at different strengths. Pass pipe in, never reload."""
    from PIL import ImageDraw
    image     = upscaled_image.resize((512, 512), Image.BICUBIC)
    strengths = [0.3, 0.45, 0.6, 0.75]
    results   = []

    print("Running strength sweep...")
    for s in strengths:
        print(f"  strength={s}...")
        out = sd_pipe(
            prompt=PROMPT,
            image=image,
            strength=s,
            guidance_scale=GUIDANCE_SCALE,
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=STEPS,
        ).images[0]
        results.append(out)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    strip = Image.new("RGB", (512 * 4 + 30, 512 + 40), (30, 30, 30))
    draw  = ImageDraw.Draw(strip)
    for i, (img, s) in enumerate(zip(results, strengths)):
        x = i * (512 + 10)
        strip.paste(img, (x, 30))
        draw.text((x + 185, 8), f"strength = {s}", fill=(200, 200, 200))

    strip.save("strength_sweep.png")
    print("Strength sweep saved -> strength_sweep.png")
    print("Pick your favourite and set STRENGTH = <value> in CONFIG.")


# ── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Allow the user to customise the prompt when running standalone
    _base = "photorealistic portrait of a person, natural skin texture, detailed face, soft studio lighting, sharp focus, 4k, professional photography, neutral background"
    T = input("Enter a prompt to describe the face: ")
    PROMPT = _base.replace("a person", T.strip()) if T.strip() else _base

    print("=" * 55)
    print("  GAN Face Enhancement Pipeline")
    print(f"  Device : {device.upper()}")
    print("=" * 55)

    # Step 1: Upscale the blurry GAN image
    upscaled = upscale_image(INPUT_IMAGE, UPSCALE_FACTOR)

    # Step 2: Load pipeline ONCE — this is the key fix
    # Never load the pipeline inside a loop or inside run_img2img
    sd_pipe = load_pipeline(device)

    # Step 3: Enhance
    final = run_img2img(sd_pipe, upscaled, STRENGTH)

    # Step 4: Save outputs
    final.save(OUTPUT_IMAGE)
    make_comparison(INPUT_IMAGE, upscaled, final)

    print(f"\nDone!")
    print(f"  enhanced_face.png         <- final result")
    print(f"  upscaled_intermediate.png <- after upscaling only")
    print(f"  comparison.png            <- all 3 stages side by side")
    print(f"\nTip: lower STRENGTH (try 0.4) if face drifted too far from GAN")
    print(f"Tip: raise STRENGTH (try 0.6) if output is still too blurry")

    # Uncomment to generate 4 strength variations at once:
    # run_strength_sweep(sd_pipe, upscaled)