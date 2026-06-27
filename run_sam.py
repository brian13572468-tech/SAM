import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Match the SAM 2 Tiny checkpoint with the real Hydra model config.
checkpoint = "./checkpoints/sam2_hiera_tiny.pt"
model_cfg = "configs/sam2/sam2_hiera_t.yaml"

print("Loading SAM 2 Tiny model...")
sam2 = build_sam2(model_cfg, checkpoint, device=device)
mask_generator = SAM2AutomaticMaskGenerator(sam2)

image_path = "test3.jpg"
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError("Cannot find test.jpg in the current folder.")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("Generating masks...")
with torch.inference_mode():
    masks = mask_generator.generate(image)

image_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)


def get_mask_features(mask):
    segmentation = mask["segmentation"].astype(np.uint8)
    contours, _ = cv2.findContours(
        segmentation,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    circularity = 0.0
    if perimeter > 0:
        circularity = 4 * np.pi * mask["area"] / (perimeter * perimeter)

    x, y, width, height = mask["bbox"]
    aspect_ratio = max(width, height) / max(1.0, min(width, height))
    mask_pixels = segmentation.astype(bool)
    mean_saturation = float(np.mean(image_hsv[:, :, 1][mask_pixels]))
    mean_value = float(np.mean(image_hsv[:, :, 2][mask_pixels]))

    return circularity, aspect_ratio, mean_saturation, mean_value


def touches_image_border(mask, margin=2):
    image_height, image_width = image.shape[:2]
    x, y, width, height = mask["bbox"]
    return (
        x <= margin
        or y <= margin
        or x + width >= image_width - margin
        or y + height >= image_height - margin
    )


def is_background_hole(mask):
    circularity, aspect_ratio, mean_saturation, mean_value = get_mask_features(mask)
    return (
        (
            circularity >= 0.70
            and aspect_ratio <= 1.35
            and mean_saturation <= 100
        )
        or (
            circularity >= 0.50
            and aspect_ratio <= 1.60
            and mean_saturation <= 90
            and mean_value <= 170
        )
        or (
            circularity >= 0.45
            and aspect_ratio <= 2.60
            and mean_saturation <= 45
            and mean_value >= 180
        )
    )


def remove_duplicate_masks(candidate_masks, overlap_threshold=0.9):
    kept_masks = []
    for mask in sorted(candidate_masks, key=lambda item: item["area"], reverse=True):
        current = mask["segmentation"]
        is_duplicate = False
        for kept_mask in kept_masks:
            kept = kept_mask["segmentation"]
            intersection = np.logical_and(current, kept).sum()
            smaller_area = min(mask["area"], kept_mask["area"])
            if smaller_area > 0 and intersection / smaller_area >= overlap_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept_masks.append(mask)
    return kept_masks


candidate_masks = [
    mask for mask in masks
    if not touches_image_border(mask)
    and not is_background_hole(mask)
]
filtered_masks = remove_duplicate_masks(candidate_masks)
filtered_masks = sorted(
    filtered_masks,
    key=lambda mask: (mask["bbox"][1], mask["bbox"][0]),
)

print(f"Generated {len(masks)} masks.")
print(f"Kept {len(filtered_masks)} object masks after filtering.")

output_dir = Path("mask_outputs")
output_dir.mkdir(exist_ok=True)

mask_stack = []
label_map = np.zeros(image.shape[:2], dtype=np.uint16)
metadata = []

for object_id, mask in enumerate(filtered_masks, start=1):
    circularity, aspect_ratio, mean_saturation, mean_value = get_mask_features(mask)
    segmentation = mask["segmentation"].astype(bool)
    mask_stack.append(segmentation)
    label_map[segmentation] = object_id
    metadata.append(
        {
            "id": object_id,
            "bbox_xywh": [float(value) for value in mask["bbox"]],
            "area_pixels": int(mask["area"]),
            "circularity": float(circularity),
            "aspect_ratio": float(aspect_ratio),
            "mean_saturation": float(mean_saturation),
            "mean_value": float(mean_value),
        }
    )
    print(
        f"ID {object_id}: "
        f"bbox={mask['bbox']}, "
        f"circularity={circularity:.2f}, "
        f"aspect_ratio={aspect_ratio:.2f}, "
        f"mean_saturation={mean_saturation:.1f}, "
        f"mean_value={mean_value:.1f}"
    )

if mask_stack:
    np.savez_compressed(
        output_dir / "masks.npz",
        masks=np.stack(mask_stack),
        label_map=label_map,
    )
else:
    np.savez_compressed(
        output_dir / "masks.npz",
        masks=np.empty((0, *image.shape[:2]), dtype=bool),
        label_map=label_map,
    )

cv2.imwrite(str(output_dir / "label_map.png"), label_map)
with open(output_dir / "metadata.json", "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=2)

print(f"Saved mask data to {output_dir}.")

plt.figure(figsize=(10, 10))
plt.imshow(image)
ax = plt.gca()
ax.set_autoscale_on(False)

for object_id, mask in enumerate(filtered_masks, start=1):
    m = mask["segmentation"]
    color = np.concatenate([np.random.random(3), [0.6]])
    ax.imshow(m.reshape(m.shape[0], m.shape[1], 1) * color.reshape(1, 1, 4))

    y_coords, x_coords = np.where(m)
    if len(x_coords) > 0 and len(y_coords) > 0:
        label_x = float(np.mean(x_coords))
        label_y = float(np.mean(y_coords))
    else:
        x, y, w, h = mask["bbox"]
        label_x = x + w / 2
        label_y = y + h / 2

    ax.text(
        label_x,
        label_y,
        f"ID {object_id}",
        color="white",
        fontsize=20,
        fontweight="bold",
        ha="center",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "black",
            "edgecolor": "white",
            "alpha": 0.75,
        },
    )

plt.axis("off")
output_path = "result.png"
plt.savefig(output_path, bbox_inches="tight", pad_inches=0)
print(f"Saved result to {output_path}.")
plt.show()
