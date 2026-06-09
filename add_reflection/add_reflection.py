# This script marks every gaussian inside an (arbitrarily oriented) box as a
# mirror by writing a per-gaussian boolean "mirror" flag into the checkpoint,
# e.g. to paint a flat mirror/reflector into the scene.
#
# The flag is the single source of truth: the renderer reads it to identify the
# mirror, blacks those gaussians out at render time, and builds the reflection
# from them. Color and opacity in the checkpoint are left untouched, so this
# step is non-destructive and reversible.
#

import copy
from pathlib import Path

import numpy as np
import torch

# Values for playroom mirror example

# CKPT_PATH = Path(__file__).with_name("ckpt_29999.pt")
# OUT_PATH = Path(__file__).with_name("ckpt_29999_black_bbox.pt")

# WIDTH = 0.7
# HEIGHT = 0.7
# THICKNESS = 0.2
# OFFSET_BACK = -0.03
# OFFSET_RIGHT = 0
# OFFSET_UP = 0
# CAM_RIGHT_POS = np.array([-0.438,0.413,0.396], dtype=np.float64)
# RIGHT_POS = np.array([-0.429,0.417,0.398], dtype=np.float64)
# CAM_BACK_POS = np.array([-0.425,0.409,0.395], dtype=np.float64)
# BACK_POS = np.array([-0.429,0.417,0.398], dtype=np.float64)
# BOTTOM_LEFT = np.array([-0.880,1.208,0.677], dtype=np.float64)

CKPT_PATH = Path(__file__).with_name("playroom_2dgs.pt")
OUT_PATH = Path(__file__).with_name("playroom_2dgs_cubemap.pt")

WIDTH = 0.3
HEIGHT = 0.3
THICKNESS = 0.3
OFFSET_BACK = 0
OFFSET_RIGHT = -0.05
OFFSET_UP = -0.01

# Camera position and look-at position for calculating local axes
CAM_RIGHT_POS = np.array([-0.438,0.413,0.396], dtype=np.float64)
RIGHT_POS = np.array([-0.429,0.417,0.398], dtype=np.float64)
CAM_BACK_POS = np.array([-0.425,0.409,0.395], dtype=np.float64)
BACK_POS = np.array([-0.429,0.417,0.398], dtype=np.float64)

# --- Build box corners from a compact parameterization. ---
# Bottom-left anchor of the box.
BOTTOM_LEFT = np.array([-0.592,1.033,0.399], dtype=np.float64)
# Two in-plane directions describing where "right" and "back" point.
right_dir = (RIGHT_POS - CAM_RIGHT_POS) / np.linalg.norm(RIGHT_POS - CAM_RIGHT_POS)
back_dir = (BACK_POS - CAM_BACK_POS) / np.linalg.norm(BACK_POS - CAM_BACK_POS)

# Orthonormalize the frame: RIGHT_DIR, back, and normal are mutually
# perpendicular unit vectors, so they directly form the box's axes.
back = back_dir - np.dot(back_dir, right_dir) * right_dir
back = back / np.linalg.norm(back)
print(f"Back dir: {back}")
normal = np.cross(right_dir, back)
normal = normal / np.linalg.norm(normal)

BOTTOM_LEFT += OFFSET_RIGHT * right_dir + OFFSET_BACK * back_dir + OFFSET_UP * normal

axes = np.stack([right_dir, back, normal])              # rows are unit axes
half_sizes = np.array([WIDTH, THICKNESS, HEIGHT]) / 2.0
center = BOTTOM_LEFT + 0.5 * (WIDTH * right_dir + THICKNESS * back + HEIGHT * normal)

ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
out = copy.deepcopy(ckpt)
means = out["splats"]["means"].cpu().numpy()

# Express every gaussian in the box frame and test against the half-sizes.
local = (means - center) @ axes.T
inside = np.all(np.abs(local) <= half_sizes, axis=1)

print(f"Box center: {center.tolist()}")
print(f"Box half-sizes: {half_sizes.tolist()}")
print(f"Gaussians inside box: {int(inside.sum())} / {means.shape[0]}")

# Write the per-gaussian mirror flag. The renderer uses this to identify the
# mirror; it does the black-out at render time, so we leave color/opacity as-is.
out["splats"]["mirror"] = torch.from_numpy(inside).bool()

torch.save(out, OUT_PATH)
print(f"Saved to {OUT_PATH.name}")
