# generate_captions.py
from datasets import load_dataset
from tqdm import tqdm
import os

OUTPUT_DIR = "celeba_processed"
NUM_IMAGES = 10000

# CelebA's 40 attribute names in order
ATTR_NAMES = [
    "5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes",
    "Bald", "Bangs", "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair",
    "Blurry", "Brown_Hair", "Bushy_Eyebrows", "Chubby", "Double_Chin",
    "Eyeglasses", "Goatee", "Gray_Hair", "Heavy_Makeup", "High_Cheekbones",
    "Male", "Mouth_Slightly_Open", "Mustache", "Narrow_Eyes", "No_Beard",
    "Oval_Face", "Pale_Skin", "Pointy_Nose", "Receding_Hairline",
    "Rosy_Cheeks", "Sideburns", "Smiling", "Straight_Hair", "Wavy_Hair",
    "Wearing_Earrings", "Wearing_Hat", "Wearing_Lipstick", "Wearing_Necklace",
    "Wearing_Necktie", "Young"
]

def attrs_to_caption(attrs: dict) -> str:
    """Convert CelebA attribute dict into a natural language caption."""
    parts = ["a photo of a"]

    # Gender
    parts.append("man" if attrs.get("Male") else "woman")

    # Age
    if attrs.get("Young"):
        parts.append("who is young")

    # Hair color
    for hair in ["Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair"]:
        if attrs.get(hair):
            color = hair.replace("_Hair", "").lower()
            parts.append(f"with {color} hair")
            break

    if attrs.get("Bald"):
        parts.append("who is bald")

    # Hair style
    if attrs.get("Wavy_Hair"):
        parts.append("and wavy hair")
    elif attrs.get("Straight_Hair"):
        parts.append("and straight hair")
    elif attrs.get("Bangs"):
        parts.append("with bangs")

    # Facial features
    if attrs.get("Smiling"):
        parts.append("smiling")
    if attrs.get("Eyeglasses"):
        parts.append("wearing glasses")
    if attrs.get("Goatee") or attrs.get("Mustache"):
        parts.append("with facial hair")
    if attrs.get("Heavy_Makeup"):
        parts.append("wearing makeup")
    if attrs.get("Rosy_Cheeks"):
        parts.append("with rosy cheeks")
    if attrs.get("High_Cheekbones"):
        parts.append("with high cheekbones")

    # Always end with quality tags for SD
    caption = " ".join(parts)
    caption += ", portrait photography, photorealistic, detailed face, sharp focus"
    return caption


def generate_captions():
    print("Loading CelebA with attributes...")
    dataset = load_dataset(
        "nielsr/CelebA-faces",
        split=f"train[:{NUM_IMAGES}]",
        trust_remote_code=True
    )

    os.makedirs(f"{OUTPUT_DIR}/captions", exist_ok=True)

    print("Generating attribute-based captions...")
    for idx, sample in enumerate(tqdm(dataset)):
        caption = attrs_to_caption(sample)
        with open(f"{OUTPUT_DIR}/captions/{idx:06d}.txt", "w") as f:
            f.write(caption)

    # Show a few examples
    print("\nExample captions generated:")
    for i in range(3):
        with open(f"{OUTPUT_DIR}/captions/{i:06d}.txt") as f:
            print(f"  [{i}] {f.read()}")

if __name__ == "__main__":
    generate_captions()
