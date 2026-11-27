import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from basicsr.archs import build_network


# --------------------------------------------------
# Existing C_Final and D_Final checkpoints
# --------------------------------------------------

C_YAML = "options/train/SAFMN/train_ModelCFinal_four_direction_zoom.yml"

D_YAML = "options/train/SAFMN/train_ModelDFinal_FourDirectionZoom_FiLM.yml"

C_CHECKPOINT = (
    "experiments/"
    "SAFMN_ModelCFinal_FourDirectionZoom_b256_lr0.002_5.2K_DF2K_x4/"
    "models/net_g_5200.pth"
)

D_CHECKPOINT = (
    "experiments/"
    "SAFMN_ModelDFinal_FourDirectionZoom_FiLM_b256_lr0.002_5.2K_DF2K_x4/"
    "models/net_g_5200.pth"
)

LR_DIR = Path("/data/DATASETS/DIV2K/DIV2K_valid_LR_bicubic/X4")
HR_DIR = Path("/data/DATASETS/DIV2K/DIV2K_valid_HR")

SCALE = 4
CROP = 64

# ORIGINAL C_Final augmentation parameters
ANGLE_MAX = 35.0
TRANSLATION_MAX = 0.16
ZOOM_MIN = 0.65
ZOOM_MAX = 1.35


def read_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)

    return cv2.cvtColor(
        img, cv2.COLOR_BGR2RGB
    ).astype(np.float32) / 255.0


def save_image(path, img):
    img = np.clip(img, 0, 1)
    img = (img * 255.0 + 0.5).astype(np.uint8)

    cv2.imwrite(
        str(path),
        cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    )


# --------------------------------------------------
# Four-direction independent zoom augmentation
# --------------------------------------------------

def four_direction_warp(img, zooms, angle, dx, dy):
    h, w = img.shape[:2]

    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0

    znx, zpx, zny, zpy = zooms

    src = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float32)

    dst = np.array([
        [cx - znx * cx, cy - zny * cy],
        [cx + zpx * cx, cy - zny * cy],
        [cx + zpx * cx, cy + zpy * cy],
        [cx - znx * cx, cy + zpy * cy]
    ], dtype=np.float32)

    rad = np.deg2rad(angle)
    c, sn = np.cos(rad), np.sin(rad)

    x = dst[:, 0] - cx
    y = dst[:, 1] - cy

    dst = np.stack([
        c * x - sn * y + cx + dx,
        sn * x + c * y + cy + dy
    ], axis=1).astype(np.float32)

    matrix = cv2.getPerspectiveTransform(src, dst)

    return cv2.warpPerspective(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101
    )


# --------------------------------------------------
# Load SAFMN / SAFMNFiLM checkpoints
# --------------------------------------------------

def load_model(yaml_path, checkpoint_path, device):
    if not Path(yaml_path).is_file():
        raise FileNotFoundError(yaml_path)

    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(checkpoint_path)

    with open(yaml_path, "r") as f:
        options = yaml.safe_load(f)

    network_options = options["network_g"]
    model = build_network(network_options)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu"
    )

    if "params_ema" in checkpoint:
        weights = checkpoint["params_ema"]
        weight_type = "params_ema"
    elif "params" in checkpoint:
        weights = checkpoint["params"]
        weight_type = "params"
    else:
        weights = checkpoint
        weight_type = "raw"

    if all(k.startswith("module.") for k in weights):
        weights = {
            k[len("module."):]: v
            for k, v in weights.items()
        }

    model.load_state_dict(weights, strict=True)
    model = model.to(device)
    model.eval()

    print(
        "Loaded:",
        network_options["type"],
        "| weights:",
        weight_type
    )

    return model


@torch.no_grad()
def predict(model, lr_image, device):
    x = np.ascontiguousarray(
        lr_image.transpose(2, 0, 1)[None]
    )

    x = torch.from_numpy(x).float().to(device)

    output = model(x)

    if isinstance(output, (tuple, list)):
        output = output[0]

    output = (
        output[0]
        .detach()
        .float()
        .cpu()
        .numpy()
        .transpose(1, 2, 0)
    )

    if not np.isfinite(output).all():
        raise ValueError("Model output contains NaN or Inf")

    return output


# --------------------------------------------------
# Build labeled visualization panels
# --------------------------------------------------

def make_panel(img, title):
    img = np.clip(img, 0, 1)
    img = (img * 255 + 0.5).astype(np.uint8)

    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    interpolation = (
        cv2.INTER_NEAREST
        if img.shape[0] <= 64
        else cv2.INTER_AREA
    )

    img = cv2.resize(
        img,
        (320, 320),
        interpolation=interpolation
    )

    header = np.zeros((45, 320, 3), dtype=np.uint8)

    cv2.putText(
        header,
        title,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return np.vstack([header, img])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--image-id", default="0801")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "--out",
        default="visualization_CFinal_DFinal_0801"
    )

    args = parser.parse_args()

    out_dir = Path(args.out)

    if out_dir.exists():
        raise FileExistsError(
            f"Output folder already exists: {out_dir}"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)

    device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    lr_path = LR_DIR / f"{args.image_id}x4.png"
    hr_path = HR_DIR / f"{args.image_id}.png"

    original_lr = read_image(lr_path)
    original_hr = read_image(hr_path)

    # ----------------------------------------------
    # Select one corresponding LR / HR crop
    # ----------------------------------------------

    max_x = min(
        original_lr.shape[1],
        original_hr.shape[1] // SCALE
    ) - CROP

    max_y = min(
        original_lr.shape[0],
        original_hr.shape[0] // SCALE
    ) - CROP

    if max_x < 0 or max_y < 0:
        raise ValueError("Image too small for crop")

    crop_x = random.randint(0, max_x)
    crop_y = random.randint(0, max_y)

    lr_crop = original_lr[
        crop_y:crop_y + CROP,
        crop_x:crop_x + CROP
    ].copy()

    hr_crop = original_hr[
        crop_y * SCALE:(crop_y + CROP) * SCALE,
        crop_x * SCALE:(crop_x + CROP) * SCALE
    ].copy()

    # ----------------------------------------------
    # Sample C_Final augmentation parameters
    # ----------------------------------------------

    zooms = [
        random.uniform(ZOOM_MIN, ZOOM_MAX)
        for _ in range(4)
    ]

    angle = random.uniform(
        -ANGLE_MAX,
        ANGLE_MAX
    )

    tx = random.uniform(
        -TRANSLATION_MAX,
        TRANSLATION_MAX
    ) * CROP

    ty = random.uniform(
        -TRANSLATION_MAX,
        TRANSLATION_MAX
    ) * CROP

    distorted_lr = four_direction_warp(
        lr_crop,
        zooms,
        angle,
        tx,
        ty
    )

    distorted_hr = four_direction_warp(
        hr_crop,
        zooms,
        angle,
        tx * SCALE,
        ty * SCALE
    )

    # Same additional 90-degree rotation
    k = random.choice([1, 2, 3])

    distorted_lr = np.rot90(
        distorted_lr, k=k
    ).copy()

    distorted_hr = np.rot90(
        distorted_hr, k=k
    ).copy()

    # ----------------------------------------------
    # Load both models
    # ----------------------------------------------

    model_c = load_model(
        C_YAML,
        C_CHECKPOINT,
        device
    )

    model_d = load_model(
        D_YAML,
        D_CHECKPOINT,
        device
    )

    # SAME distorted LR for both models
    result_c = predict(
        model_c,
        distorted_lr,
        device
    )

    result_d = predict(
        model_d,
        distorted_lr,
        device
    )

    # ----------------------------------------------
    # Save individual images
    # ----------------------------------------------

    out_dir.mkdir(parents=True, exist_ok=False)

    images = {
        "01_original_LR.png": lr_crop,
        "02_distorted_LR.png": distorted_lr,
        "03_Model_C_result.png": result_c,
        "04_Model_D_result.png": result_d,
        "05_distorted_HR_target.png": distorted_hr,
        "06_original_HR_crop.png": hr_crop
    }

    for filename, image in images.items():
        save_image(out_dir / filename, image)

    # ----------------------------------------------
    # Create four-panel comparison
    # ----------------------------------------------

    panels = [
        make_panel(lr_crop, "Original LR"),
        make_panel(distorted_lr, "Distorted LR"),
        make_panel(result_c, "Model C - SAFMN"),
        make_panel(result_d, "Model D - FiLM")
    ]

    comparison = np.hstack(panels)

    cv2.imwrite(
        str(out_dir / "comparison_four_panel.png"),
        comparison
    )

    # Also save HR comparison
    hr_panels = [
        make_panel(result_c, "Model C"),
        make_panel(result_d, "Model D"),
        make_panel(distorted_hr, "Distorted HR target")
    ]

    cv2.imwrite(
        str(out_dir / "comparison_with_HR.png"),
        np.hstack(hr_panels)
    )

    # ----------------------------------------------
    # Save parameters for report reproducibility
    # ----------------------------------------------

    metadata = {
        "image_id": args.image_id,
        "seed": args.seed,
        "crop_x": crop_x,
        "crop_y": crop_y,
        "zoom_neg_x": zooms[0],
        "zoom_pos_x": zooms[1],
        "zoom_neg_y": zooms[2],
        "zoom_pos_y": zooms[3],
        "angle": angle,
        "translation_x_LR": tx,
        "translation_y_LR": ty,
        "additional_rotation_degrees": k * 90,
        "model_c_checkpoint": C_CHECKPOINT,
        "model_d_checkpoint": D_CHECKPOINT,
        "note": (
            "Augmented-image visualization; "
            "not the clean DIV2K validation PSNR."
        )
    }

    with open(
        out_dir / "augmentation_parameters.json", "w"
    ) as f:
        json.dump(metadata, f, indent=2)

    print("\nVisualization completed.")
    print("Output:", out_dir.resolve())
    print("Four-panel:", out_dir / "comparison_four_panel.png")
    print("With HR:", out_dir / "comparison_with_HR.png")


if __name__ == "__main__":
    main()
