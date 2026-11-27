import cv2
import numpy as np
import random
import csv
from pathlib import Path
import argparse

from basicsr.data.data_util import paired_paths_from_folder
from basicsr.data.transforms import paired_random_crop
from basicsr.utils import FileClient, imfrombytes

def save_img(path, img):
    img = np.clip(img * 255.0, 0, 255).round().astype(np.uint8)
    cv2.imwrite(str(path), img)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lq", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--out", default="augmentation_visualization")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--gt-size", type=int, default=256)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    paths = paired_paths_from_folder(
        [args.lq, args.gt], ["lq", "gt"], "{}"
    )

    client = FileClient("disk")

    rows = []
    for idx, item in enumerate(paths[:args.count]):
        lq_path, gt_path = item["lq_path"], item["gt_path"]

        lq = imfrombytes(client.get(lq_path, "lq"), float32=True)
        gt = imfrombytes(client.get(gt_path, "gt"), float32=True)

        # Preserve original images.
        original_lq = lq.copy()
        original_gt = gt.copy()

        # Same paired random crop as the training dataset.
        crop_gt, crop_lq = paired_random_crop(
            gt.copy(), lq.copy(), args.gt_size, args.scale, gt_path
        )

        crop_dir = out / f"sample_{idx:03d}"
        crop_dir.mkdir(exist_ok=True)

        save_img(crop_dir / "01_original_LR.png", original_lq)
        save_img(crop_dir / "02_original_HR.png", original_gt)
        save_img(crop_dir / "03_cropped_LR.png", crop_lq)
        save_img(crop_dir / "04_cropped_HR.png", crop_gt)

        h, w = crop_lq.shape[:2]
        scale = args.scale

        angle = random.uniform(-35.0, 35.0)
        zoom_x = random.uniform(0.65, 1.35)
        zoom_y = random.uniform(0.65, 1.35)
        tx = random.uniform(-0.16, 0.16) * w
        ty = random.uniform(-0.16, 0.16) * h

        rad = np.deg2rad(angle)
        c, sn = np.cos(rad), np.sin(rad)

        def affine_matrix(width, height, dx, dy):
            cx = (width - 1) / 2.0
            cy = (height - 1) / 2.0
            a = c * zoom_x
            b = sn * zoom_y
            cc = -sn * zoom_x
            d = c * zoom_y

            return np.array([
                [a, b, (1-a)*cx - b*cy + dx],
                [cc, d, -cc*cx + (1-d)*cy + dy]
            ], dtype=np.float32)

        mat_lq = affine_matrix(w, h, tx, ty)
        mat_gt = affine_matrix(
            crop_gt.shape[1], crop_gt.shape[0],
            tx * scale, ty * scale
        )

        affine_lq = cv2.warpAffine(
            crop_lq, mat_lq, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101
        )
        affine_gt = cv2.warpAffine(
            crop_gt, mat_gt,
            (crop_gt.shape[1], crop_gt.shape[0]),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101
        )

        save_img(crop_dir / "05_affine_LR.png", affine_lq)
        save_img(crop_dir / "06_affine_HR.png", affine_gt)

        k = random.choice([1, 2, 3])
        final_lq = np.rot90(affine_lq, k=k).copy()
        final_gt = np.rot90(affine_gt, k=k).copy()

        save_img(crop_dir / "07_final_augmented_LR.png", final_lq)
        save_img(crop_dir / "08_final_augmented_HR.png", final_gt)

        rows.append([
            idx, lq_path, gt_path, angle, zoom_x, zoom_y,
            tx, ty, k * 90
        ])

    with open(out / "augmentation_parameters.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample", "LR_path", "HR_path", "angle_degrees",
            "zoom_x", "zoom_y", "translation_x_LR",
            "translation_y_LR", "rotation_90_degrees"
        ])
        writer.writerows(rows)

    print(f"Saved {len(rows)} samples to {out.resolve()}")
    print("Transformation parameters saved to augmentation_parameters.csv")

if __name__ == "__main__":
    main()
