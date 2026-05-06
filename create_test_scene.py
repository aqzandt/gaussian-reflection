import math
import torch

def quat_from_z_axis(normal):
    normal = torch.tensor(normal, dtype=torch.float32)
    source = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
    dot = torch.clamp(torch.dot(source, normal), -1.0, 1.0).item()

    if dot > 0.999999:
        return [1.0, 0.0, 0.0, 0.0]
    if dot < -0.999999:
        return [0.0, 1.0, 0.0, 0.0]

    axis = torch.linalg.cross(source, normal)
    axis = axis / torch.linalg.norm(axis)
    angle = math.acos(dot)
    half_angle = 0.5 * angle
    sine = math.sin(half_angle)
    return [math.cos(half_angle), axis[0].item() * sine, axis[1].item() * sine, axis[2].item() * sine]


def build_surface(
    points,
    colors,
    quats,
    scale_list,
    fixed_axis,
    fixed_value,
    u_axis,
    v_axis,
    u_values,
    v_values,
    color,
    normal,
    scale_values,
):
    for u in u_values:
        for v in v_values:
            point = [0.0, 0.0, 0.0]
            point[fixed_axis] = fixed_value
            point[u_axis] = float(u)
            point[v_axis] = float(v)
            points.append(point)
            colors.append(color)
            quats.append(quat_from_z_axis(normal))
            scale_list.append(scale_values)


points = []
colors = []
quats = []
scales = []

grid_floor = torch.linspace(-1.0, 1.0, 21)
grid_wall = torch.linspace(-1.0, 1.0, 19)
cube_size = 0.2
grid_cube = torch.linspace(-cube_size, cube_size, 13)

room_scale = [math.log(0.07), math.log(0.07), math.log(0.004)]
cube_scale = [math.log(0.035), math.log(0.035), math.log(0.004)]

build_surface(points, colors, quats, scales, fixed_axis=1, fixed_value=-1.0, u_axis=0, v_axis=2, u_values=grid_floor, v_values=grid_floor, color=[0.78, 0.74, 0.66], normal=[0.0, 1.0, 0.0], scale_values=room_scale)
build_surface(points, colors, quats, scales, fixed_axis=2, fixed_value=-1.0, u_axis=0, v_axis=1, u_values=grid_wall, v_values=grid_wall, color=[0.32, 0.50, 0.86], normal=[0.0, 0.0, 1.0], scale_values=room_scale)
build_surface(points, colors, quats, scales, fixed_axis=0, fixed_value=-1.0, u_axis=2, v_axis=1, u_values=grid_wall, v_values=grid_wall, color=[0.88, 0.36, 0.30], normal=[1.0, 0.0, 0.0], scale_values=room_scale)
build_surface(points, colors, quats, scales, fixed_axis=0, fixed_value=1.0, u_axis=2, v_axis=1, u_values=grid_wall, v_values=grid_wall, color=[0.35, 0.80, 0.46], normal=[-1.0, 0.0, 0.0], scale_values=room_scale)

cube_faces = [
    (0, cube_size, 2, 1, [1.0, 1.0, 1.0], [1.0, 0.0, 0.0]),
    (0, -cube_size, 2, 1, [1.0, 1.0, 1.0], [-1.0, 0.0, 0.0]),
    (1, cube_size, 0, 2, [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]),
    (1, -cube_size, 0, 2, [1.0, 1.0, 1.0], [0.0, -1.0, 0.0]),
    (2, cube_size, 0, 1, [1.0, 1.0, 1.0], [0.0, 0.0, 1.0]),
    (2, -cube_size, 0, 1, [1.0, 1.0, 1.0], [0.0, 0.0, -1.0]),
]

for fixed_axis, fixed_value, u_axis, v_axis, color, normal in cube_faces:
    build_surface(
        points,
        colors,
        quats,
        scales,
        fixed_axis=fixed_axis,
        fixed_value=fixed_value,
        u_axis=u_axis,
        v_axis=v_axis,
        u_values=grid_cube,
        v_values=grid_cube,
        color=color,
        normal=normal,
        scale_values=cube_scale,
    )

means = torch.tensor(points, dtype=torch.float32)
num_splats = means.shape[0]

ckpt = {
    "splats": {
        "means": means,
        "quats": torch.tensor(quats, dtype=torch.float32),
        "scales": torch.tensor(scales, dtype=torch.float32),
        "opacities": torch.full((num_splats,), 12.0, dtype=torch.float32),
        "sh0": torch.tensor(colors, dtype=torch.float32).unsqueeze(1),
        "shN": torch.empty((num_splats, 0, 3), dtype=torch.float32),
    }
}

torch.save(ckpt, "scene.pt")