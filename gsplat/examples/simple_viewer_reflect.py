# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import math
import os
import time

import imageio
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import viser
from pathlib import Path
from gsplat._helper import load_test_data
from gsplat.distributed import cli
from gsplat.rendering import rasterization

from nerfview import CameraState, RenderTabState, apply_float_colormap
from gsplat_viewer import GsplatViewer, GsplatRenderTabState


# A pixel counts as part of the mirror when its mirror coverage exceeds this.
_COVERAGE_THRESHOLD = 0.1

# Resolution of each cube map face. Lower = faster, higher = sharper reflections.
_CUBEMAP_FACE_SIZE = 1024

# (look_dir, up_hint) for the 6 cube map faces: ±X, ±Y, ±Z.
# up_hint avoids degeneracy when look_dir is parallel to world Y.
_CUBE_FACE_CONFIGS = [
    ([1.0, 0.0, 0.0],  [0.0, 1.0, 0.0]),
    ([-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ([0.0, 1.0, 0.0],  [0.0, 0.0, 1.0]),
    ([0.0, -1.0, 0.0], [0.0, 0.0, -1.0]),
    ([0.0, 0.0, 1.0],  [0.0, 1.0, 0.0]),
    ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
]

# SH DC-term scale factor (C0 coefficient).
_SH_C0 = 0.28209479177387814


def _make_c2w(
    origin: torch.Tensor, look_dir: torch.Tensor, up_hint: torch.Tensor
) -> torch.Tensor:
    """Build a 4x4 c2w for an OpenCV-convention camera (Y-down, Z-forward).

    For OpenCV: right × down = forward (right-handed).
    Given forward z and an up hint:
        x (right) = normalize(cross(z, up_hint))
        y (down)  = cross(z, x)
    Falls back to [0,0,1] as up_hint if look_dir is parallel to up_hint.
    """
    z = F.normalize(look_dir, dim=0)
    x_raw = torch.linalg.cross(z, up_hint)
    if x_raw.norm() < 1e-6:
        fallback = torch.tensor([0.0, 0.0, 1.0], dtype=origin.dtype, device=origin.device)
        x_raw = torch.linalg.cross(z, fallback)
    x = F.normalize(x_raw, dim=0)
    y = torch.linalg.cross(z, x)
    c2w = torch.eye(4, dtype=origin.dtype, device=origin.device)
    c2w[:3, 0] = x
    c2w[:3, 1] = y
    c2w[:3, 2] = z
    c2w[:3, 3] = origin
    return c2w


@torch.no_grad()
def _render_cubemap(
    means, quats, scales, opacities, colors, sh_degree,
    origin, device, render_tab_state,
):
    """Render 6 cube map faces from origin.

    Returns:
        face_images   [6, S, S, 3]  clamped RGB per face
        K_cm          [3, 3]        shared intrinsics (90° FOV, square)
        face_viewmats [6, 4, 4]     world-to-camera per face
    """
    S = _CUBEMAP_FACE_SIZE
    f = S / 2.0  # focal length for an exact 90° FOV
    K_cm = torch.tensor(
        [[f, 0.0, S / 2.0], [0.0, f, S / 2.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32, device=device,
    )
    bg = torch.tensor(
        [render_tab_state.backgrounds], dtype=torch.float32, device=device
    ) / 255.0

    face_images, face_viewmats = [], []
    for look_list, up_list in _CUBE_FACE_CONFIGS:
        look_dir = torch.tensor(look_list, dtype=torch.float32, device=device)
        up_hint = torch.tensor(up_list, dtype=torch.float32, device=device)
        c2w_f = _make_c2w(origin, look_dir, up_hint)
        viewmat_f = c2w_f.inverse()

        face_rgb, _, _ = rasterization(
            means, quats, scales, opacities, colors,
            viewmat_f[None], K_cm[None], S, S,
            sh_degree=sh_degree,
            near_plane=render_tab_state.near_plane,
            far_plane=render_tab_state.far_plane,
            packed=False,
            with_eval3d=True,
            backgrounds=bg,
        )
        face_images.append(face_rgb[0, ..., :3].clamp(0.0, 1.0))
        face_viewmats.append(viewmat_f)

    return torch.stack(face_images), K_cm, torch.stack(face_viewmats)


def _sample_cubemap(
    face_images: torch.Tensor,
    K_cm: torch.Tensor,
    face_viewmats: torch.Tensor,
    directions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Sample cube map colors at world-space reflection directions.

    Selects the face whose camera Z-axis is most aligned with each direction
    (largest z in that face's camera space), then does a perspective projection
    and bilinear sample.

    Args:
        face_images:   [6, S, S, 3]
        K_cm:          [3, 3]
        face_viewmats: [6, 4, 4]
        directions:    [H, W, 3] normalised world-space directions
    Returns:           [H, W, 3]
    """
    H, W = directions.shape[:2]
    S = face_images.shape[1]
    dirs_flat = directions.reshape(-1, 3)

    z_per_face = torch.stack(
        [(face_viewmats[i, :3, :3] @ dirs_flat.T)[2] for i in range(6)],
        dim=1,
    )  # [N, 6]
    best_face = z_per_face.argmax(dim=1).reshape(H, W)

    result = torch.zeros(H, W, 3, device=device)
    for i in range(6):
        mask = best_face == i
        if not mask.any():
            continue
        R = face_viewmats[i, :3, :3]
        dir_cam = (R @ dirs_flat.T).T.reshape(H, W, 3)

        z = dir_cam[..., 2].clamp(min=1e-6)
        # u, v are continuous pixel coordinates (pixel centers at i+0.5), since
        # the faces are rendered with f = S/2, cx = cy = S/2.
        u = (dir_cam[..., 0] / z) * K_cm[0, 0] + K_cm[0, 2]
        v = (dir_cam[..., 1] / z) * K_cm[1, 1] + K_cm[1, 2]

        # Normalize with the half-pixel (align_corners=False) convention:
        # [0, S] pixel-edges map to [-1, 1]. This makes the 6 faces tile exactly
        # at their shared 90° boundaries. The previous (S-1)/align_corners=True
        # mapping was off by half a pixel and left visible edge seams.
        u_n = (u / S) * 2.0 - 1.0
        v_n = (v / S) * 2.0 - 1.0
        grid = torch.stack([u_n, v_n], dim=-1).unsqueeze(0)

        face_img = face_images[i].permute(2, 0, 1).unsqueeze(0)
        sampled = (
            F.grid_sample(face_img, grid, align_corners=False, padding_mode="border", mode="bilinear")
            .squeeze(0).permute(1, 2, 0)
        )
        result[mask] = sampled[mask]

    return result


@torch.no_grad()
def _render_mirror_coverage(
    means, quats, scales, opacities, mirror_colors,
    viewmat, K, width, height, render_tab_state, device, with_ut,
):
    """Render screen-space mirror coverage in [0, 1].

    Mirror Gaussians are colored white and every other Gaussian black, then
    rendered with the *original* opacities over a black background. Front-to-
    back alpha compositing makes each pixel equal to the fraction of its final
    color contributed by mirror Gaussians: ~1 where an opaque mirror is the
    frontmost surface, 0 where empty or fully occluded by a non-mirror object,
    and a smooth ramp across a stretched Gaussian's soft, faded edge.

    This replaces thresholding the composited RGB, which left a hard black rim
    wherever a stretched mirror Gaussian's edge was dark-but-not-black or
    not-quite-opaque. Because it is rendered with the full scene's opacities and
    depth ordering, it is also occlusion-aware for free.

    Returns:
        coverage [H, W, 1] in [0, 1]
    """
    cov_colors, _, _ = rasterization(
        means, quats, scales, opacities, mirror_colors,
        viewmat[None], K[None], width, height,
        sh_degree=None,
        near_plane=render_tab_state.near_plane,
        far_plane=render_tab_state.far_plane,
        radius_clip=render_tab_state.radius_clip,
        eps2d=render_tab_state.eps2d,
        camera_model=render_tab_state.camera_model,
        rasterize_mode=render_tab_state.rasterize_mode,
        packed=False,
        with_ut=with_ut,
        with_eval3d=True,
        render_mode="RGB",
        backgrounds=torch.zeros(1, 3, device=device),
    )
    return cov_colors[0, ..., 0:1].clamp(0.0, 1.0)  # [H, W, 1]


def _reflect_camera(
    c2w: torch.Tensor, plane_point: torch.Tensor, plane_normal: torch.Tensor
) -> torch.Tensor:
    """Reflect a camera c2w about a plane, returning the reflected c2w.

    Reflects both the camera position and its forward/up directions about the
    plane. The right vector is recomputed via _make_c2w to ensure the result
    is always a proper (det=+1) rotation matrix.
    """
    n = F.normalize(plane_normal, dim=0)

    # Reflect position
    eye = c2w[:3, 3]
    dist = ((eye - plane_point) * n).sum()
    reflected_eye = eye - 2.0 * dist * n

    # Reflect forward (camera Z) and up (negative camera Y) as directions
    forward = c2w[:3, 2]
    cam_up = -c2w[:3, 1]  # camera Y is down, so world-up = -col1

    reflected_forward = forward - 2.0 * (forward * n).sum() * n
    reflected_up = cam_up - 2.0 * (cam_up * n).sum() * n

    return _make_c2w(reflected_eye, reflected_forward, reflected_up)


def main(local_rank: int, world_rank, world_size: int, args):
    torch.manual_seed(42)
    device = torch.device("cuda", local_rank)

    # Optional forced surface normal (world space). When set, this overrides the
    # per-pixel normals returned by the rasterizer and, in planar mode, the
    # estimated plane normal — so every mirror pixel reflects about this single
    # direction and the mirror surface is treated as the plane with this normal.
    forced_normal = None
    if args.normal is not None:
        vals = [float(x) for x in args.normal.split(",")]
        assert len(vals) == 3, "--normal must be three comma-separated values 'a,b,c'"
        forced_normal = F.normalize(
            torch.tensor(vals, dtype=torch.float32, device=device), dim=0
        )

    # Optional forced mirror mean (world-space point). When set, this overrides
    # the mirror Gaussian centroid used as the planar plane point and the cube
    # map render origin. For the planar reflection only its offset along the
    # plane normal matters, so any point lying on the true mirror plane removes
    # the depth offset that makes the reflection drift with camera distance.
    forced_mirror_mean = None
    if args.mirror_mean is not None:
        vals = [float(x) for x in args.mirror_mean.split(",")]
        assert len(vals) == 3, "--mirror_mean must be three comma-separated values 'x,y,z'"
        forced_mirror_mean = torch.tensor(vals, dtype=torch.float32, device=device)

    # Per-Gaussian mirror flag (bool [N]) loaded from the checkpoint. None for
    # the synthetic test-data path (no mirrors).
    mirror_flag = None

    if args.ckpt is None:
        (
            means,
            quats,
            scales,
            opacities,
            colors,
            viewmats,
            Ks,
            width,
            height,
        ) = load_test_data(device=device, scene_grid=args.scene_grid)

        assert world_size <= 2
        means = means[world_rank::world_size].contiguous()
        means.requires_grad = True
        quats = quats[world_rank::world_size].contiguous()
        quats.requires_grad = True
        scales = scales[world_rank::world_size].contiguous()
        scales.requires_grad = True
        opacities = opacities[world_rank::world_size].contiguous()
        opacities.requires_grad = True
        colors = colors[world_rank::world_size].contiguous()
        colors.requires_grad = True

        viewmats = viewmats[world_rank::world_size][:1].contiguous()
        Ks = Ks[world_rank::world_size][:1].contiguous()

        sh_degree = None
        C = len(viewmats)
        N = len(means)
        print("rank", world_rank, "Number of Gaussians:", N, "Number of Cameras:", C)

        # batched render
        for _ in tqdm.trange(1):
            render_colors, render_alphas, meta = rasterization(
                means,  # [N, 3]
                quats,  # [N, 4]
                scales,  # [N, 3]
                opacities,  # [N]
                colors,  # [N, S, 3]
                viewmats,  # [C, 4, 4]
                Ks,  # [C, 3, 3]
                width,
                height,
                render_mode="RGB+D",
                packed=False,
                distributed=world_size > 1,
            )
        C = render_colors.shape[0]
        assert render_colors.shape == (C, height, width, 4)
        assert render_alphas.shape == (C, height, width, 1)
        render_colors.sum().backward()

        render_rgbs = render_colors[..., 0:3]
        render_depths = render_colors[..., 3:4]
        render_depths = render_depths / render_depths.max()

        # dump batch images
        os.makedirs(args.output_dir, exist_ok=True)
        canvas = (
            torch.cat(
                [
                    render_rgbs.reshape(C * height, width, 3),
                    render_depths.reshape(C * height, width, 1).expand(-1, -1, 3),
                    render_alphas.reshape(C * height, width, 1).expand(-1, -1, 3),
                ],
                dim=1,
            )
            .detach()
            .cpu()
            .numpy()
        )
        imageio.imsave(
            f"{args.output_dir}/render_rank{world_rank}.png",
            (canvas * 255).astype(np.uint8),
        )
    else:
        means, quats, scales, opacities, sh0, shN = [], [], [], [], [], []
        mirror = []
        for ckpt_path in args.ckpt:
            ckpt = torch.load(ckpt_path, map_location=device)["splats"]
            means.append(ckpt["means"])
            quats.append(F.normalize(ckpt["quats"], p=2, dim=-1))
            scales.append(torch.exp(ckpt["scales"]))
            opacities.append(torch.sigmoid(ckpt["opacities"]))
            sh0.append(ckpt["sh0"])
            shN.append(ckpt["shN"])
            n = ckpt["means"].shape[0]
            assert "mirror" in ckpt, (
                f"checkpoint {ckpt_path} has no 'mirror' flag; mark mirrors with "
                "add_reflection.py (or create_scene)."
            )
            mirror.append(ckpt["mirror"].to(device).bool().reshape(-1))
        means = torch.cat(means, dim=0)
        quats = torch.cat(quats, dim=0)
        scales = torch.cat(scales, dim=0)
        opacities = torch.cat(opacities, dim=0)
        sh0 = torch.cat(sh0, dim=0)
        shN = torch.cat(shN, dim=0)
        colors = torch.cat([sh0, shN], dim=-2)
        sh_degree = int(math.sqrt(colors.shape[-2]) - 1)
        mirror_flag = torch.cat(mirror, dim=0)
        print(f"Number of Gaussians: {len(means)} (mirror: {int(mirror_flag.sum())})")

    # --- Cached scene-static reflection data ----------------------------
    # mirror_cache[0]: dict with keys:
    #   "opacities_refl"  – opacities with mirror Gaussians zeroed out
    #   "mirror_colors"   – [N, 3] direct colors: white for mirror Gaussians,
    #                       black for the rest (used to render coverage)
    #   "colors_display"  – colors with mirror Gaussians blacked out, used for
    #                       the main render so the additive reflection composite
    #                       works (mirror reads as a black hole at render time
    #                       instead of having black baked into the checkpoint)
    #   "mirror_origin"   – mean world position of mirror Gaussians
    #   "plane_normal"    – unit planar-mirror normal (world space) or None
    #   "cubemap"         – (face_images, K_cm, face_viewmats) or None
    mirror_cache = [None]

    def _ensure_mirror_cache(render_tab_state):
        """Populate mirror_cache on first call."""
        if mirror_cache[0] is not None:
            return

        # Mirror Gaussians come from the explicit per-Gaussian flag.
        if mirror_flag is not None:
            is_mirror_gauss = mirror_flag
        else:
            is_mirror_gauss = torch.zeros(
                means.shape[0], dtype=torch.bool, device=device
            )

        calculated_origin = means[is_mirror_gauss].mean(dim=0)
        print("Calculated mirror mean:", calculated_origin.tolist())
        if forced_mirror_mean is not None:
            origin = forced_mirror_mean
            print("Using forced mirror mean at", origin.tolist())
        elif is_mirror_gauss.any():
            origin = calculated_origin
        else:
            origin = means.mean(dim=0)
        opacities_refl = opacities.clone()
        opacities_refl[is_mirror_gauss] = 0.0
        mirror_colors = (
            is_mirror_gauss.to(means.dtype).unsqueeze(-1).repeat(1, 3).contiguous()
        )

        # Runtime black-out of mirror Gaussians for the main render so the
        # additive reflection composite works: set the DC term so
        # RGB = C0*sh0 + 0.5 = 0 and zero the higher-order SH. The checkpoint
        # keeps the original color (the flag is the source of truth).
        colors_display = colors.clone()
        if sh_degree is not None:
            colors_display[is_mirror_gauss, 0, :] = -0.5 / _SH_C0
            colors_display[is_mirror_gauss, 1:, :] = 0.0
        else:
            colors_display[is_mirror_gauss, 0, :] = 0.0

        # Scene-static planar-mirror normal. The mirror is flat and fixed, so
        # its normal is too — we fit it once to the mirror Gaussian point cloud
        # via PCA (the smallest-variance eigenvector of the covariance is the
        # plane normal). This is robust and distance-invariant, unlike averaging
        # the rasterized per-pixel normals per frame, which got noisy as the
        # mirror shrank in view and made the reflected-camera pose error grow
        # with viewing distance. A forced --normal overrides it. Sign is fixed
        # toward the camera each frame, so the orientation here is arbitrary.
        if forced_normal is not None:
            plane_normal = forced_normal
            print("Using forced plane normal", plane_normal.tolist())
        elif is_mirror_gauss.sum() >= 3:
            pts = means[is_mirror_gauss]
            centered = pts - pts.mean(dim=0)
            _, eigvecs = torch.linalg.eigh(centered.T @ centered)
            plane_normal = F.normalize(eigvecs[:, 0], dim=0)
            print("PCA plane normal:", plane_normal.tolist())
        else:
            plane_normal = None

        mirror_cache[0] = {
            "opacities_refl": opacities_refl,
            "mirror_colors": mirror_colors,
            "colors_display": colors_display,
            "mirror_origin": origin,
            "plane_normal": plane_normal,
            "cubemap": None,
        }

    # register and open viewer
    @torch.no_grad()
    def viewer_render_fn(camera_state: CameraState, render_tab_state: RenderTabState):
        assert isinstance(render_tab_state, GsplatRenderTabState)
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height
        c2w = camera_state.c2w
        K = camera_state.get_K((width, height))
        c2w = torch.from_numpy(c2w).float().to(device)
        K = torch.from_numpy(K).float().to(device)
        viewmat = c2w.inverse()

        RENDER_MODE_MAP = {
            "rgb": "RGB",
            "depth(accumulated)": "D",
            "depth(expected)": "ED",
            "alpha": "RGB",
            "normal": "RGB",
            "cubemap": "RGB",
            "planar": "RGB",
        }

        # In reflection modes the mirror Gaussians must read as black in the
        # main render, so the additive coverage composite below replaces them
        # with the reflection. The blackout is applied at render time from the
        # per-Gaussian mirror flag (see _ensure_mirror_cache); other modes show
        # the mirror's original appearance.
        if render_tab_state.render_mode in ("cubemap", "planar"):
            _ensure_mirror_cache(render_tab_state)
            main_colors = mirror_cache[0]["colors_display"]
        else:
            main_colors = colors

        render_colors, render_alphas, info = rasterization(
            means,  # [N, 3]
            quats,  # [N, 4]
            scales,  # [N, 3]
            opacities,  # [N]
            main_colors,  # [N, S, 3]
            viewmat[None],  # [1, 4, 4]
            K[None],  # [1, 3, 3]
            width,
            height,
            sh_degree=(
                min(render_tab_state.max_sh_degree, sh_degree)
                if sh_degree is not None
                else None
            ),
            near_plane=render_tab_state.near_plane,
            far_plane=render_tab_state.far_plane,
            radius_clip=render_tab_state.radius_clip,
            eps2d=render_tab_state.eps2d,
            backgrounds=torch.tensor([render_tab_state.backgrounds], device=device)
            / 255.0,
            render_mode=RENDER_MODE_MAP[render_tab_state.render_mode],
            rasterize_mode=render_tab_state.rasterize_mode,
            camera_model=render_tab_state.camera_model,
            packed=False,
            with_ut=args.with_ut,
            with_eval3d=True,
            return_normals=render_tab_state.render_mode in ("cubemap", "normal"),
        )
        render_tab_state.total_gs_count = len(means)
        render_tab_state.rendered_gs_count = (info["radii"] > 0).all(-1).sum().item()

        if render_tab_state.render_mode == "rgb":
            render_colors = render_colors[0, ..., 0:3].clamp(0, 1)
            renders = render_colors.cpu().numpy()

        elif render_tab_state.render_mode in ["depth(accumulated)", "depth(expected)"]:
            depth = render_colors[0, ..., 0:1]
            if render_tab_state.normalize_nearfar:
                near_plane = render_tab_state.near_plane
                far_plane = render_tab_state.far_plane
            else:
                near_plane = depth.min()
                far_plane = depth.max()
            depth_norm = (depth - near_plane) / (far_plane - near_plane + 1e-10)
            depth_norm = torch.clip(depth_norm, 0, 1)
            if render_tab_state.inverse:
                depth_norm = 1 - depth_norm
            renders = (
                apply_float_colormap(depth_norm, render_tab_state.colormap)
                .cpu()
                .numpy()
            )

        elif render_tab_state.render_mode == "alpha":
            alpha = render_alphas[0, ..., 0:1]
            renders = (
                apply_float_colormap(alpha, render_tab_state.colormap).cpu().numpy()
            )

        elif render_tab_state.render_mode == "normal":
            # World-space per-pixel normals mapped to RGB ([-1,1] -> [0,1]).
            # Masked by alpha so empty background stays black instead of gray.
            normals = F.normalize(info["normals"][0], dim=-1)  # [H, W, 3]
            normals_rgb = normals * 0.5 + 0.5
            normals_rgb = normals_rgb * render_alphas[0]
            renders = normals_rgb.clamp(0.0, 1.0).cpu().numpy()

        elif render_tab_state.render_mode == "cubemap":
            normals = info["normals"][0]           # [H, W, 3]
            if forced_normal is not None:
                normals = forced_normal.view(1, 1, 3).expand(height, width, 3)
            rgb = render_colors[0, ..., :3].clamp(0.0, 1.0)

            # Per-pixel view ray directions (world space)
            uu, vv = torch.meshgrid(
                torch.arange(width, device=device, dtype=torch.float32),
                torch.arange(height, device=device, dtype=torch.float32),
                indexing="xy",
            )
            ray_dirs = torch.stack(
                [
                    (uu - K[0, 2]) / K[0, 0],
                    (vv - K[1, 2]) / K[1, 1],
                    torch.ones(height, width, device=device),
                ],
                dim=-1,
            )
            ray_dirs = F.normalize(ray_dirs, dim=-1)
            ray_dirs = (c2w[:3, :3] @ ray_dirs.reshape(-1, 3).T).T.reshape(height, width, 3)

            # Reflect ray about surface normal
            n = F.normalize(normals, dim=-1)
            dot = (ray_dirs * n).sum(dim=-1, keepdim=True)
            reflected = ray_dirs - 2.0 * dot * n

            # Populate mirror cache and render cube map on first use
            _ensure_mirror_cache(render_tab_state)
            cache = mirror_cache[0]
            if cache["cubemap"] is None:
                print(
                    f"Rendering cube map from {cache['mirror_origin'].tolist()} "
                    f"({_CUBEMAP_FACE_SIZE}px per face)..."
                )
                cache["cubemap"] = _render_cubemap(
                    means, quats, scales, cache["opacities_refl"], colors,
                    sh_degree, cache["mirror_origin"], device, render_tab_state,
                )
                print("Cube map ready.")

            face_images, K_cm, face_viewmats = cache["cubemap"]
            reflection_color = _sample_cubemap(face_images, K_cm, face_viewmats, reflected, device)

            # Soft, occlusion-aware mirror coverage replaces the hard threshold
            # mask, so stretched mirror Gaussians no longer leave a black rim.
            coverage = _render_mirror_coverage(
                means, quats, scales, opacities, cache["mirror_colors"],
                viewmat, K, width, height, render_tab_state, device, args.with_ut,
            )

            # Additive composite: mirror Gaussians render as black, so rgb
            # already holds background*(1 - coverage). Adding coverage *
            # reflection replaces the black mirror contribution with the
            # reflection and feathers the mirror's soft edges.
            renders = (
                (rgb + coverage * reflection_color)
                .clamp(0.0, 1.0)
                .cpu()
                .numpy()
            )

        elif render_tab_state.render_mode == "planar":
            rgb = render_colors[0, ..., :3].clamp(0.0, 1.0)

            _ensure_mirror_cache(render_tab_state)
            cache = mirror_cache[0]

            # Soft, occlusion-aware mirror coverage in [0, 1] (replaces a hard
            # RGB/alpha threshold mask so stretched mirror Gaussians no longer
            # leave a black rim). Used to locate the mirror and to feather its
            # soft edges in the composite.
            coverage = _render_mirror_coverage(
                means, quats, scales, opacities, cache["mirror_colors"],
                viewmat, K, width, height, render_tab_state, device, args.with_ut,
            )
            has_mirror = (coverage[..., 0] > _COVERAGE_THRESHOLD).any()

            if cache["plane_normal"] is None or not has_mirror:
                renders = rgb.cpu().numpy()
            else:
                # Scene-static mirror plane: cached PCA normal + mirror
                # centroid, with the normal oriented toward the current camera.
                plane_point = cache["mirror_origin"]
                plane_normal = cache["plane_normal"]
                if ((c2w[:3, 3] - plane_point) * plane_normal).sum() < 0:
                    plane_normal = -plane_normal

                # Reflect the camera about the plane and render the scene from
                # the mirror-image viewpoint, with the mirror Gaussians removed
                # (opacities_refl = 0) so they don't occlude the reflection.
                c2w_refl = _reflect_camera(c2w, plane_point, plane_normal)
                viewmat_refl = c2w_refl.inverse()

                # Plane-clip the reflected render: a planar mirror only reflects
                # the half-space in front of it (the +plane_normal side). The
                # mirror-image camera sits behind the plane, so any Gaussian on
                # the back side lies between it and the reflected scene and would
                # occlude it — worse the farther the camera recedes, which is why
                # the reflection degraded with distance. Cull the back half-space
                # (equivalent to an oblique near-plane clip at the mirror plane).
                side = (means - plane_point) @ plane_normal          # [N]
                opacities_refl = cache["opacities_refl"].clone()
                opacities_refl[side < 0.0] = 0.0

                refl_colors, _, _ = rasterization(
                    means, quats, scales, opacities_refl, colors,
                    viewmat_refl[None], K[None], width, height,
                    sh_degree=(
                        min(render_tab_state.max_sh_degree, sh_degree)
                        if sh_degree is not None else None
                    ),
                    near_plane=render_tab_state.near_plane,
                    far_plane=render_tab_state.far_plane,
                    packed=False,
                    with_eval3d=True,
                    backgrounds=torch.tensor(
                        [render_tab_state.backgrounds], device=device
                    ) / 255.0,
                )
                refl_rgb = refl_colors[0, ..., :3].clamp(0.0, 1.0)  # [H, W, 3]

                # _reflect_camera builds an exact mirror-image camera (only the
                # right axis is rebuilt to keep det=+1, which horizontally flips
                # the rendered image), so the reflected render *is* the
                # reflection and just needs un-flipping. For any point on the
                # mirror plane, projecting it into this camera reduces to a
                # horizontal flip about the principal point — the depth along
                # the view ray cancels in the perspective divide. So the
                # ray-plane-intersect + reproject + grid_sample collapses to
                # flipping refl_rgb along the width axis (assumes a centred
                # principal point, as the viewer cameras use).
                reflection_color = torch.flip(refl_rgb, dims=[1])  # [H, W, 3]

                # Additive, coverage-weighted composite: mirror Gaussians render
                # as black, so rgb already holds background*(1 - coverage);
                # adding coverage * reflection replaces the black mirror
                # contribution and feathers the mirror's soft edges.
                renders = (
                    (rgb + coverage * reflection_color)
                    .clamp(0.0, 1.0)
                    .cpu()
                    .numpy()
                )

        return renders

    server = viser.ViserServer(port=args.port, verbose=False)
    _ = GsplatViewer(
        server=server,
        render_fn=viewer_render_fn,
        output_dir=Path(args.output_dir),
        mode="rendering",
    )
    print("Viewer running... Ctrl+C to exit.")
    time.sleep(100000)


if __name__ == "__main__":
    """
    # Use single GPU to view the scene
    CUDA_VISIBLE_DEVICES=9 python -m simple_viewer \
        --ckpt results/garden/ckpts/ckpt_6999_rank0.pt \
        --output_dir results/garden/ \
        --port 8082

    CUDA_VISIBLE_DEVICES=9 python -m simple_viewer \
        --output_dir results/garden/ \
        --port 8082
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir", type=str, default="results/", help="where to dump outputs"
    )
    parser.add_argument(
        "--scene_grid", type=int, default=1, help="repeat the scene into a grid of NxN"
    )
    parser.add_argument(
        "--ckpt", type=str, nargs="+", default=None, help="path to the .pt file"
    )
    parser.add_argument(
        "--port", type=int, default=8080, help="port for the viewer server"
    )
    parser.add_argument(
        "--with_ut", action="store_true", help="use uncentered transform"
    )
    parser.add_argument("--with_eval3d", action="store_true", help="use eval 3D")
    parser.add_argument(
        "--normal",
        type=str,
        default=None,
        help="force the surface normal as a comma-separated world-space direction "
        "'a,b,c' (e.g. '-0.503,0.941,1.447'); overrides the per-pixel normals and "
        "the estimated planar plane normal",
    )
    parser.add_argument(
        "--mirror_mean",
        type=str,
        default=None,
        help="force the mirror mean as a comma-separated world-space point "
        "'x,y,z'; overrides the mirror Gaussian centroid used as the planar "
        "plane point and the cube map origin (use a point on the true mirror "
        "plane)",
    )
    args = parser.parse_args()
    assert args.scene_grid % 2 == 1, "scene_grid must be odd"

    cli(main, args, verbose=True)
