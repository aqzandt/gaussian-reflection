# This script turns every gaussian inside an (arbitrarily oriented) box fully
# black and fully opaque, e.g. to paint a flat mirror/reflector into the scene.
#
# The box is given by its 8 corners below. The corners may be rotated relative
# to the world axes, and they are only approximate (they do not describe a
# perfect box). To cope with this we don't test against the raw corners; instead
# we fit a clean oriented box to them via PCA:
#   - the box centre is the average of the 8 corners,
#   - the 3 box axes are the principal directions of the corner cloud,
#   - the box half-sizes are how far the corners reach along each axis.
# A gaussian is "inside" when, expressed in this box frame, it lies within the
# half-sizes on all 3 axes. This is rotation-aware and robust to noisy corners.

import copy
from pathlib import Path

import numpy as np
import torch

CKPT_PATH = Path(__file__).with_name("ckpt_29999.pt")
OUT_PATH = Path(__file__).with_name("ckpt_29999_black_bbox.pt")

C0 = 0.28209479177387814  # SH DC coefficient: RGB = C0 * sh0 + 0.5

# Camera position and look-at position for calculating local axes
cam_right_pos = np.array([-0.438,0.413,0.396], dtype=np.float64)
right_pos = np.array([-0.429,0.417,0.398], dtype=np.float64)
cam_back_pos = np.array([-0.425,0.409,0.395], dtype=np.float64)
back_pos = np.array([-0.429,0.417,0.398], dtype=np.float64)

# --- Build box corners from a compact parameterization. ---
# Bottom-left anchor of the box.
BOTTOM_LEFT = np.array([-0.880,1.208,0.677], dtype=np.float64)
# Two in-plane directions describing where "right" and "back" point.
RIGHT_DIR = right_pos - cam_right_pos
BACK_DIR = back_pos - cam_back_pos
# Box span along RIGHT_DIR and BACK_DIR.
WIDTH = 0.7
HEIGHT = 0.7
THICKNESS = 0.2

right = RIGHT_DIR / np.linalg.norm(RIGHT_DIR)
print(f"Right dir: {right}")
back = BACK_DIR - np.dot(BACK_DIR, right) * right
back = back / np.linalg.norm(back)
print(f"Back dir: {back}")
normal = np.cross(right, back)
normal = normal / np.linalg.norm(normal)
print(f"Normal dir: {normal}")
base_bl = BOTTOM_LEFT
base_br = base_bl + WIDTH * right
base_tl = base_bl + THICKNESS * back
base_tr = base_br + THICKNESS * back

top_bl = base_bl + HEIGHT * normal
top_br = base_br + HEIGHT * normal
top_tl = base_tl + HEIGHT * normal
top_tr = base_tr + HEIGHT * normal

corners = np.stack([
    base_bl, base_br, base_tl, base_tr,
    top_bl, top_br, top_tl, top_tr,
])

# Fit an oriented box to the (approximate) corners.
center = corners.mean(axis=0)
centered = corners - center
# Principal axes of the corner cloud = the box's own axes (columns are unit vectors).
_, _, axes = np.linalg.svd(centered, full_matrices=False)
# Half-size along each axis = furthest a corner reaches in that direction.
half_sizes = np.abs(centered @ axes.T).max(axis=0)

ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
out = copy.deepcopy(ckpt)
means = out["splats"]["means"].cpu().numpy()

# Express every gaussian in the box frame and test against the half-sizes.
local = (means - center) @ axes.T
inside = np.all(np.abs(local) <= half_sizes, axis=1)

print(f"Box center: {center.tolist()}")
print(f"Box half-sizes: {half_sizes.tolist()}")
print(f"Gaussians inside box: {int(inside.sum())} / {means.shape[0]}")

# Fully black: choose sh0 so that RGB = C0 * sh0 + 0.5 = 0, and kill higher SH.
sh0_black = torch.tensor([-0.5 / C0] * 3, dtype=out["splats"]["sh0"].dtype)
out["splats"]["sh0"][inside] = sh0_black.view(1, 1, 3)
out["splats"]["shN"][inside] = 0.0

# Fully opaque: opacities are raw logits (sigmoid is applied at load time),
# so a large positive value gives sigmoid(opacity) = 1.
out["splats"]["opacities"][inside] = 30.0

torch.save(out, OUT_PATH)
print(f"Saved to {OUT_PATH.name}")
