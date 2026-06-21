import torch
import math

# Synthetic scene to verify the cubemap reflection on a curved (sphere) mirror.
#
# A black mirror sphere sits at the room center, surrounded by a checkerboard
# room: each of the 6 walls has a distinct base hue checkered with white, plus
# one off-center solid-colored landmark ball.

C0 = 0.28209479177387814


def color_to_sh0(rgb):
    rgb = torch.tensor(rgb, dtype=torch.float32)
    return (rgb - 0.5) / C0


def make_checker_plane(origin, u_vec, v_vec, color_a, color_b, grid_n, checks):
    # grid_n x grid_n Gaussians across the plane, colored as a checkerboard of
    # `checks` x `checks` squares alternating color_a / color_b.
    xs = torch.linspace(-0.5, 0.5, steps=grid_n)
    a, b = torch.meshgrid(xs, xs, indexing="ij")
    ia, ib = torch.meshgrid(torch.arange(grid_n), torch.arange(grid_n), indexing="ij")
    a = a.reshape(-1, 1)
    b = b.reshape(-1, 1)
    pts = origin + a * u_vec + b * v_vec

    check = (((ia * checks) // grid_n) + ((ib * checks) // grid_n)) % 2
    check = check.reshape(-1, 1).bool()
    ca = color_to_sh0(color_a).view(1, 3)
    cb = color_to_sh0(color_b).view(1, 3)
    sh0 = torch.where(check, cb, ca).unsqueeze(1)  # [n, 1, 3]
    return pts, sh0


def fibonacci_sphere(n):
    # Roughly uniform unit directions on the sphere (golden-angle spiral).
    i = torch.arange(n, dtype=torch.float32)
    z = 1.0 - 2.0 * (i + 0.5) / n
    r = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
    theta = math.pi * (3.0 - math.sqrt(5.0)) * i
    x = r * torch.cos(theta)
    y = r * torch.sin(theta)
    return torch.stack([x, y, z], dim=1)


def quat_from_z_to(dirs):
    # Quaternion (gsplat w,x,y,z) rotating local +z to each unit dir, so the
    # Gaussian's thin (local-z) axis points radially and the rasterized normal
    # follows the surface curvature.
    bx, by, bz = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    w = 1.0 + bz
    x = -by
    y = bx
    z = torch.zeros_like(bz)
    q = torch.stack([w, x, y, z], dim=1)
    anti = (1.0 + bz) < 1e-6
    q[anti] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    return q / q.norm(dim=1, keepdim=True)


def make_sphere(n, center, radius, color, tan_scale_logit, thin_scale_logit):
    # Shell of flat disk Gaussians tangent to the sphere, normals radial.
    dirs = fibonacci_sphere(n)
    pts = center + radius * dirs
    sh0 = color_to_sh0(color).view(1, 3).repeat(n, 1).unsqueeze(1)
    quats = quat_from_z_to(dirs)
    scales = torch.empty(n, 3, dtype=torch.float32)
    scales[:, 0] = tan_scale_logit
    scales[:, 1] = tan_scale_logit
    scales[:, 2] = thin_scale_logit
    return pts, sh0, scales, quats


def main():
    R = 3.0
    plane_size = 2.0 * R
    OPACITY_LOGIT = 12.0

    # Checkerboard walls.
    WALL_GRID = 64        # Gaussians per side per wall
    WALL_CHECKS = 8       # checker squares per side
    WALL_SCALE = -2.5     # in-plane std ~ point spacing -> crisp-ish squares
    WALL_THIN = -10.0

    # Central mirror sphere.
    SPHERE_N = 40000
    SPHERE_RADIUS = 1.0
    SPHERE_CENTER = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    SPHERE_SCALE_TAN = -3.5
    SPHERE_SCALE_THIN = -8.0

    # Off-center landmark ball (breaks symmetry to catch flips/rotations).
    LM_N = 4000
    LM_RADIUS = 0.35
    LM_CENTER = torch.tensor([1.5, 1.5, 1.0], dtype=torch.float32)
    LM_COLOR = (1.0, 0.5, 0.0)  # orange, unused elsewhere
    LM_SCALE_TAN = -3.5
    LM_SCALE_THIN = -8.0

    white = (1.0, 1.0, 1.0)
    red = (0.85, 0.10, 0.10)
    cyan = (0.10, 0.80, 0.80)
    green = (0.10, 0.70, 0.20)
    magenta = (0.85, 0.10, 0.70)
    yellow = (0.90, 0.85, 0.10)
    blue = (0.10, 0.30, 0.90)
    black = (0.0, 0.0, 0.0)

    span_x = torch.tensor([plane_size, 0.0, 0.0], dtype=torch.float32)
    span_y = torch.tensor([0.0, plane_size, 0.0], dtype=torch.float32)
    span_z = torch.tensor([0.0, 0.0, plane_size], dtype=torch.float32)

    # (origin, u_vec, v_vec, base_color, normal_axis) — distinct hue per wall.
    walls = [
        (torch.tensor([ R, 0.0, 0.0]), span_y, span_z, red,     0),  # +X
        (torch.tensor([-R, 0.0, 0.0]), span_y, span_z, cyan,    0),  # -X
        (torch.tensor([0.0,  R, 0.0]), span_x, span_z, green,   1),  # +Y
        (torch.tensor([0.0, -R, 0.0]), span_x, span_z, magenta, 1),  # -Y
        (torch.tensor([0.0, 0.0,  R]), span_x, span_y, yellow,  2),  # +Z ceiling
        (torch.tensor([0.0, 0.0, -R]), span_x, span_y, blue,    2),  # -Z floor
    ]

    means_list, sh0_list, scales_list, quats_list, mirror_list = [], [], [], [], []

    for origin, uvec, vvec, color, normal_axis in walls:
        pts, s0 = make_checker_plane(origin, uvec, vvec, color, white, WALL_GRID, WALL_CHECKS)
        nw = pts.shape[0]
        means_list.append(pts)
        sh0_list.append(s0)

        s = torch.full((3,), WALL_SCALE, dtype=torch.float32)
        s[normal_axis] = WALL_THIN
        scales_list.append(s.unsqueeze(0).repeat(nw, 1))

        q = torch.zeros(nw, 4, dtype=torch.float32)
        q[:, 0] = 1.0  # identity (gsplat quats are w,x,y,z)
        quats_list.append(q)

        mirror_list.append(torch.zeros(nw, dtype=torch.bool))

    # Off-center landmark ball (non-mirror, solid orange).
    lm_pts, lm_sh0, lm_scales, lm_quats = make_sphere(
        LM_N, LM_CENTER, LM_RADIUS, LM_COLOR, LM_SCALE_TAN, LM_SCALE_THIN
    )
    means_list.append(lm_pts)
    sh0_list.append(lm_sh0)
    scales_list.append(lm_scales)
    quats_list.append(lm_quats)
    mirror_list.append(torch.zeros(LM_N, dtype=torch.bool))

    # Central mirror sphere (black, flagged as mirror).
    sph_pts, sph_sh0, sph_scales, sph_quats = make_sphere(
        SPHERE_N, SPHERE_CENTER, SPHERE_RADIUS, black, SPHERE_SCALE_TAN, SPHERE_SCALE_THIN
    )
    means_list.append(sph_pts)
    sh0_list.append(sph_sh0)
    scales_list.append(sph_scales)
    quats_list.append(sph_quats)
    mirror_list.append(torch.ones(SPHERE_N, dtype=torch.bool))

    means = torch.cat(means_list, dim=0)
    sh0 = torch.cat(sh0_list, dim=0)
    scales = torch.cat(scales_list, dim=0)
    quats = torch.cat(quats_list, dim=0)
    mirror = torch.cat(mirror_list, dim=0)

    N = means.shape[0]
    opacities = torch.full((N,), OPACITY_LOGIT, dtype=torch.float32)
    shN = torch.zeros((N, 15, 3), dtype=torch.float32)

    out = {
        "step": 0,
        "splats": {
            "means": means,
            "opacities": opacities,
            "quats": quats,
            "scales": scales,
            "sh0": sh0,
            "shN": shN,
            "mirror": mirror,
        },
    }

    out_path = "cube_sphere.pt"
    torch.save(out, out_path)
    print("Saved", out_path)
    print(f"Total Gaussians: {N} (mirror sphere: {SPHERE_N})")


if __name__ == "__main__":
    main()
