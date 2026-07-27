# train_lora.py
import torch
import os
import sys
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from diffusers import UNet2DConditionModel, DDPMScheduler, AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
import gc

# ── CONFIG ─────────────────────────────────────────────────────────────────
MODEL_ID       = "runwayml/stable-diffusion-v1-5"
DATA_DIR       = "celeba_processed"
OUTPUT_DIR     = "lora_celeba"
RESOLUTION     = 256
BATCH_SIZE     = 1
GRAD_ACCUM     = 4
LEARNING_RATE  = 1e-4
NUM_EPOCHS     = 3
SAVE_EVERY     = 500
LORA_RANK      = 4
# ───────────────────────────────────────────────────────────────────────────


# ── STEP 0: Verify everything before starting ───────────────────────────────
def verify_setup():
    print("=" * 55)
    print("  Pre-flight Check")
    print("=" * 55)

    # Check CUDA
    cuda_ok = torch.cuda.is_available()
    print(f"  CUDA available : {'✓ ' + torch.cuda.get_device_name(0) if cuda_ok else '✗ CPU only'}")

    # Check dataset folder exists
    data_path = Path(DATA_DIR)
    images_path = data_path / "images"
    captions_path = data_path / "captions"

    if not data_path.exists():
        print(f"\n  ✗ ERROR: '{DATA_DIR}' folder not found!")
        print(f"    Run prepare_celeba.py first to download and process the dataset.")
        sys.exit(1)
            
    if not images_path.exists():
        print(f"\n  ✗ ERROR: '{DATA_DIR}/images' folder not found!")
        print(f"    Run prepare_celeba.py first.")
        sys.exit(1)

    # Count images and captions
    images   = list(images_path.glob("*.png")) + list(images_path.glob("*.jpg"))
    captions = list(captions_path.glob("*.txt")) if captions_path.exists() else []

    print(f"  Images found   : {len(images)}")
    print(f"  Captions found : {len(captions)}")

    if len(images) == 0:
        print(f"\n  ✗ ERROR: No images found in {images_path}")
        print(f"    Run prepare_celeba.py first.")
        sys.exit(1)

    if len(captions) == 0:
        print(f"\n  ✗ ERROR: No captions found in {captions_path}")
        print(f"    Run generate_captions.py first.")
        sys.exit(1)

    if len(images) != len(captions):
        print(f"\n  ⚠ WARNING: Image count ({len(images)}) != Caption count ({len(captions)})")
        print(f"    Some files may be missing. Continuing with matched pairs only.")

    print(f"\n  ✓ Setup looks good. Starting training...\n")
    return cuda_ok, len(images)


class CelebADataset(Dataset):
    def __init__(self, data_dir, resolution):
        self.image_dir   = Path(data_dir) / "images"
        self.caption_dir = Path(data_dir) / "captions"

        # Only include images that have a matching caption
        all_images = sorted(
            list(self.image_dir.glob("*.png")) +
            list(self.image_dir.glob("*.jpg"))
        )
        self.image_paths = [
            p for p in all_images
            if (self.caption_dir / (p.stem + ".txt")).exists()
        ]

        self.resolution = resolution
        self.transform  = transforms.Compose([
            transforms.Resize(resolution),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        image = self.transform(image)
        caption_path = self.caption_dir / (self.image_paths[idx].stem + ".txt")
        with open(caption_path) as f:
            caption = f.read().strip()
        return {"image": image, "caption": caption}


def train():
    cuda_ok, num_images = verify_setup()
    device = "cuda" if cuda_ok else "cpu"

    print("=" * 55)
    print("  CelebA LoRA Fine-Tuning")
    print(f"  Device    : {device.upper()}")
    print(f"  Images    : {num_images}")
    print(f"  Epochs    : {NUM_EPOCHS}")
    print(f"  LoRA rank : {LORA_RANK}")
    print("=" * 55)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Load tokenizer ─────────────────────────────────────────────────
    print("\n[1/5] Loading tokenizer...")
    sys.stdout.flush()  # force print to show immediately
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    print("      ✓ Tokenizer ready")

    # ── Load text encoder ──────────────────────────────────────────────
    print("[2/5] Loading text encoder...")
    sys.stdout.flush()
    text_encoder = CLIPTextModel.from_pretrained(
        MODEL_ID, subfolder="text_encoder", torch_dtype=torch.float16
    ).to(device)
    text_encoder.requires_grad_(False)
    print("      ✓ Text encoder ready")

    # ── Load VAE ───────────────────────────────────────────────────────
    print("[3/5] Loading VAE...")
    sys.stdout.flush()
    vae = AutoencoderKL.from_pretrained(
        MODEL_ID, subfolder="vae", torch_dtype=torch.float16
    ).to(device)  # keep VAE on GPU — CPU transfer was causing the hang
    vae.requires_grad_(False)
    print("      ✓ VAE ready")

    # ── Load noise scheduler ───────────────────────────────────────────
    noise_scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")

    # ── Load UNet + apply LoRA ─────────────────────────────────────────
    print("[4/5] Loading UNet and applying LoRA...")
    sys.stdout.flush()
    unet = UNet2DConditionModel.from_pretrained(
        MODEL_ID, subfolder="unet", torch_dtype=torch.float16
    )
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_RANK,
        target_modules=["to_q", "to_v"],
        lora_dropout=0.1,
    )
    unet = get_peft_model(unet, lora_config)
    unet = unet.to(device, dtype=torch.float16)
    unet.train()

    trainable, total = 0, 0
    for p in unet.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    print(f"      ✓ UNet ready — training {trainable:,} / {total:,} parameters "
          f"({100*trainable/total:.2f}%)")

    # ── Dataset ────────────────────────────────────────────────────────
    print("[5/5] Loading dataset...")
    sys.stdout.flush()
    dataset = CelebADataset(DATA_DIR, RESOLUTION)

    # pin_memory=False on Windows — pin_memory=True can cause silent hangs
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,       # 0 = no multiprocessing — safer on Windows
        pin_memory=False,    # False prevents the silent hang you experienced
    )
    print(f"      ✓ {len(dataset)} samples ready\n")

    # ── Optimizer ──────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, unet.parameters()),
        lr=LEARNING_RATE
    )

    # ── Report estimated training time ─────────────────────────────────
    steps_per_epoch = len(dataloader)
    total_steps     = steps_per_epoch * NUM_EPOCHS
    # Rough estimate: ~1.5s per step on RTX 3050 at 256px
    est_minutes     = (total_steps * 1.5) / 60
    print(f"  Steps per epoch : {steps_per_epoch}")
    print(f"  Total steps     : {total_steps}")
    print(f"  Est. time       : ~{est_minutes:.0f} mins ({est_minutes/60:.1f} hrs)")
    print(f"  Checkpoints     : every {SAVE_EVERY} steps → {OUTPUT_DIR}/\n")

    # ── Training loop ──────────────────────────────────────────────────
    global_step = 0

    for epoch in range(NUM_EPOCHS):
        print(f"{'='*55}")
        print(f"  Epoch {epoch+1} / {NUM_EPOCHS}")
        print(f"{'='*55}")
        epoch_loss = 0

        progress = tqdm(dataloader, desc=f"Epoch {epoch+1}", unit="step")

        for step, batch in enumerate(progress):
            images   = batch["image"].to(device, dtype=torch.float16)
            captions = batch["caption"]

            # A: Encode images → latents via VAE
            with torch.no_grad():
                latents = vae.encode(images).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

            # B: Add noise (forward diffusion)
            noise     = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (images.shape[0],), device=device
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # C: Encode captions → text embeddings
            with torch.no_grad():
                tokens = tokenizer(
                    captions,
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt"
                ).input_ids.to(device)
                text_embeddings = text_encoder(tokens)[0]

            # D: Predict noise
            with torch.autocast("cuda" if device == "cuda" else "cpu"):
                noise_pred = unet(
                    noisy_latents.float(),
                    timesteps,
                    encoder_hidden_states=text_embeddings.float()
                ).sample

            # E: Compute loss and backprop
            loss = torch.nn.functional.mse_loss(
                noise_pred.float(), noise.float()
            ) / GRAD_ACCUM
            loss.backward()
            epoch_loss += loss.item()

            # Gradient accumulation
            if (step + 1) % GRAD_ACCUM == 0:
                optimizer.step()
                optimizer.zero_grad()
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()

            global_step += 1

            # Update progress bar with live loss
            progress.set_postfix({
                "loss": f"{loss.item()*GRAD_ACCUM:.4f}",
                "step": global_step
            })

            # Save checkpoint
            if global_step % SAVE_EVERY == 0:
                ckpt_path = f"{OUTPUT_DIR}/checkpoint_{global_step}"
                unet.save_pretrained(ckpt_path)
                tqdm.write(f"\n  ✓ Checkpoint saved → {ckpt_path}")

        avg_loss = epoch_loss / len(dataloader)
        print(f"\n  Epoch {epoch+1} complete — avg loss: {avg_loss:.4f}")

        # Save after every epoch as well
        epoch_path = f"{OUTPUT_DIR}/epoch_{epoch+1}"
        unet.save_pretrained(epoch_path)
        print(f"  ✓ Epoch checkpoint saved → {epoch_path}/")

    # ── Save final weights ─────────────────────────────────────────────
    final_path = f"{OUTPUT_DIR}/final"
    unet.save_pretrained(final_path)
    print(f"\n{'='*55}")
    print(f"  ✓ Training complete!")
    print(f"  Final weights → {final_path}/")
    print(f"  To use: load into enhance_face.py via PeftModel")
    print(f"{'='*55}")


if __name__ == "__main__":
    train()