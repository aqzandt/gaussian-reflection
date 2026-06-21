import torch
import math

C0 = 0.28209479177387814

def color_to_sh0(rgb):
    rgb = torch.tensor(rgb, dtype=torch.float32)
    return (rgb - 0.5) / C0

def make_plane(n, origin, u_vec, v_vec, color):
    # origin: center of plane
    # u_vec, v_vec: vectors spanning plane (full extents)
    # Places n points on a regular grid across the plane.
    side = int(math.ceil(math.sqrt(n)))
    xs = torch.linspace(-0.5, 0.5, steps=side)
    ys = torch.linspace(-0.5, 0.5, steps=side)
    a, b = torch.meshgrid(xs, ys, indexing='ij')
    a = a.reshape(-1, 1)[:n]
    b = b.reshape(-1, 1)[:n]
    pts = origin + a * u_vec + b * v_vec
    sh0 = color_to_sh0(color).view(1, 3).repeat(n, 1).unsqueeze(1)
    return pts, sh0

def main():
    per_plane = 1000
    R = 3.0
    plane_size = 2.0 * R

    OPACITY_LOGIT = 12.0
    SCALE_LARGE = -1.5
    SCALE_THIN = -10.0

    gray = (128/255.0, 128/255.0, 128/255.0)
    # blue = (0/255.0, 148/255.0, 222/255.0)
    green = (105/255.0, 177/255.0, 87/255.0)
    orange = (167/255.0, 129/255.0, 43/255.0)
    purple = (178/255.0, 0/255.0, 255/255.0)
    red = (208/255.0, 72/255.0, 63/255.0)
    black = (0, 0, 0)

    span_x = torch.tensor([plane_size, 0.0, 0.0], dtype=torch.float32)
    span_y = torch.tensor([0.0, plane_size, 0.0], dtype=torch.float32)
    span_z = torch.tensor([0.0, 0.0, plane_size], dtype=torch.float32)

    # (origin, u_vec, v_vec, color, normal_axis, is_mirror)
    # normal_axis: 0=x, 1=y, 2=z — the axis the plane's normal points along
    # is_mirror: True marks this plane's Gaussians as a mirror via an explicit
    #            per-Gaussian flag (no longer relying on the black-color test).
    planes = [
        (torch.tensor([0.0, 0.0, -R]), span_x, span_y, black,   2, True),   # reflective floor
        (torch.tensor([0.0, 0.0,  R]), span_x, span_y, gray,   2, False),  # ceiling
        (torch.tensor([0.0, -R, 0.0]), span_x, span_z, green,  1, False),  # back
        (torch.tensor([0.0,  R, 0.0]), span_x, span_z, orange, 1, False),  # front
        (torch.tensor([-R, 0.0, 0.0]), span_y, span_z, purple, 0, False),  # left
        (torch.tensor([ R, 0.0, 0.0]), span_y, span_z, red,    0, False),  # right
    ]

    means_list = []
    sh0_list = []
    scales_list = []
    mirror_list = []
    for origin, uvec, vvec, color, normal_axis, is_mirror in planes:
        pts, s0 = make_plane(per_plane, origin, uvec, vvec, color)
        means_list.append(pts)
        sh0_list.append(s0)

        s = torch.full((3,), SCALE_LARGE, dtype=torch.float32)
        s[normal_axis] = SCALE_THIN
        scales_list.append(s.unsqueeze(0).repeat(per_plane, 1))

        mirror_list.append(
            torch.full((per_plane,), is_mirror, dtype=torch.bool)
        )

    means = torch.cat(means_list, dim=0)
    sh0 = torch.cat(sh0_list, dim=0)
    scales = torch.cat(scales_list, dim=0)
    mirror = torch.cat(mirror_list, dim=0)

    N = means.shape[0]

    opacities = torch.full((N,), OPACITY_LOGIT, dtype=torch.float32)
    quats = torch.zeros((N, 4), dtype=torch.float32)
    quats[:, 3] = 1.0
    shN = torch.zeros((N, 15, 3), dtype=torch.float32)

    out = {
        'step': 0,
        'splats': {
            'means': means,
            'opacities': opacities,
            'quats': quats,
            'scales': scales,
            'sh0': sh0,
            'shN': shN,
            'mirror': mirror,
        }
    }

    out_path = 'cube.pt'
    torch.save(out, out_path)
    print('Saved', out_path)


if __name__ == '__main__':
    main()
