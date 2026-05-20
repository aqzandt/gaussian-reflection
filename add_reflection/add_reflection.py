# This script changes the color of gaussians within a bounding box to black. The synthetic scene geometry is not great so it is currently not used.

import copy
from pathlib import Path

import numpy as np
import torch

CKPT_PATH = Path(__file__).with_name("ckpt_29999.pt")
OUT_PATH = Path(__file__).with_name("ckpt_29999_black_bbox.pt")

C0 = 0.28209479177387814  # SH DC coefficient: RGB = C0 * sh0 + 0.5

BBOX_MIN = np.array([-1, 0.2, -1.4], dtype=np.float64)
BBOX_MAX = np.array([1, 1.4, 0.7], dtype=np.float64)

ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
out = copy.deepcopy(ckpt)
means = out["splats"]["means"].cpu().numpy()

bbox_mask = (
	(means[:, 0] >= BBOX_MIN[0]) & (means[:, 0] <= BBOX_MAX[0]) &
	(means[:, 1] >= BBOX_MIN[1]) & (means[:, 1] <= BBOX_MAX[1]) &
	(means[:, 2] >= BBOX_MIN[2]) & (means[:, 2] <= BBOX_MAX[2])
)

print(f"BBox min: {BBOX_MIN.tolist()}")
print(f"BBox max: {BBOX_MAX.tolist()}")
print(f"Gaussians inside bbox: {int(bbox_mask.sum())} / {means.shape[0]}")

sh0_black = torch.tensor([-0.5 / C0, -0.5 / C0, -0.5 / C0], dtype=out["splats"]["sh0"].dtype)
out["splats"]["sh0"][bbox_mask] = sh0_black.view(1, 1, 3)
out["splats"]["shN"][bbox_mask] = 0.0

torch.save(out, OUT_PATH)
print(f"Saved to {OUT_PATH.name}")
