# Convert a Blender2Nerf dataset (transforms_train.json + points3d.ply) into a COLMAP sparse reconstruction

import json
import math
import struct
import shutil
import numpy as np
from pathlib import Path

# ── config ────────────────────────────────────────────────────────────────────
TRANSFORMS_JSON = "data/transforms_train.json"
POINTS_PLY      = "data/points3d.ply"
OUTPUT_DIR      = "cornell"
SOURCE_IMAGES_DIR = "data/train"
IMAGE_W         = 1024
IMAGE_H         = 1024
# ─────────────────────────────────────────────────────────────────────────────

def write_cameras_bin(path, fl_x, fl_y, cx, cy, w, h):
    """One shared PINHOLE camera."""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", 1))          # num cameras
        f.write(struct.pack("<i", 1))          # camera_id = 1 (int32)
        f.write(struct.pack("<i", 1))          # model = PINHOLE
        f.write(struct.pack("<QQ", w, h))      # width, height
        f.write(struct.pack("<4d", fl_x, fl_y, cx, cy))  # params


def write_images_bin(path, frames):
    """One entry per frame with pose + no 2D keypoints."""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(frames)))
        for image_id, frame in enumerate(frames, start=1):
            mat = np.array(frame["transform_matrix"])  # 4x4 cam-to-world

            # Blender (OpenGL) → COLMAP (OpenCV): flip Y and Z
            mat[:, 1] *= -1
            mat[:, 2] *= -1

            # world-to-camera
            R = mat[:3, :3].T
            t = -R @ mat[:3, 3]

            # rotation matrix → quaternion (w, x, y, z)
            trace = R[0,0] + R[1,1] + R[2,2]
            if trace > 0:
                s = 0.5 / math.sqrt(trace + 1.0)
                qw = 0.25 / s
                qx = (R[2,1] - R[1,2]) * s
                qy = (R[0,2] - R[2,0]) * s
                qz = (R[1,0] - R[0,1]) * s
            elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
                s = 2.0 * math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
                qw = (R[2,1] - R[1,2]) / s
                qx = 0.25 * s
                qy = (R[0,1] + R[1,0]) / s
                qz = (R[0,2] + R[2,0]) / s
            elif R[1,1] > R[2,2]:
                s = 2.0 * math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
                qw = (R[0,2] - R[2,0]) / s
                qx = (R[0,1] + R[1,0]) / s
                qy = 0.25 * s
                qz = (R[1,2] + R[2,1]) / s
            else:
                s = 2.0 * math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
                qw = (R[1,0] - R[0,1]) / s
                qx = (R[0,2] + R[2,0]) / s
                qy = (R[1,2] + R[2,1]) / s
                qz = 0.25 * s

            name = Path(frame["file_path"]).name
            if not name.endswith(".png"):
                name += ".png"

            f.write(struct.pack("<i", image_id))   # image_id (int32)
            f.write(struct.pack("<4d", qw, qx, qy, qz))
            f.write(struct.pack("<3d", *t))
            f.write(struct.pack("<i", 1))          # camera_id = 1 (int32)
            f.write(name.encode() + b"\x00")       # null-terminated name
            f.write(struct.pack("<Q", 0))          # num 2D points = 0


PLY_TYPE_TO_NUMPY = {
    "char":   "i1", "int8":    "i1",
    "uchar":  "u1", "uint8":   "u1",
    "short":  "i2", "int16":   "i2",
    "ushort": "u2", "uint16":  "u2",
    "int":    "i4", "int32":   "i4",
    "uint":   "u4", "uint32":  "u4",
    "float":  "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


def _parse_ply_header(f):
    """Read the PLY header. Returns (format, vertex_count, vertex_props, has_color).

    vertex_props is a list of (name, ply_type) tuples in order.
    """
    magic = f.readline().strip()
    if magic != b"ply":
        raise ValueError(f"Not a PLY file: {magic!r}")

    fmt = None
    vertex_count = 0
    vertex_props = []
    current_element = None

    while True:
        line = f.readline().decode("ascii", errors="ignore").strip()
        if line == "end_header":
            break
        if not line or line.startswith("comment") or line.startswith("obj_info"):
            continue
        if line.startswith("format"):
            parts = line.split()
            fmt = parts[1]  # ascii | binary_little_endian | binary_big_endian
        elif line.startswith("element"):
            _, name, count = line.split()
            current_element = name
            if name == "vertex":
                vertex_count = int(count)
        elif line.startswith("property") and current_element == "vertex":
            parts = line.split()
            if parts[1] == "list":
                # e.g. "property list uchar uint vertex_indices" — not valid on vertex,
                # but handle gracefully by skipping.
                continue
            ply_type, prop_name = parts[1], parts[2]
            vertex_props.append((prop_name, ply_type))

    color_names = {"red", "green", "blue"}
    has_color = color_names.issubset({n for n, _ in vertex_props})
    return fmt, vertex_count, vertex_props, has_color


def write_points3d_bin(path, ply_path):
    """Read PLY (ASCII or binary little-endian) and write points3D.bin."""
    with open(ply_path, "rb") as f:
        fmt, n_points, vertex_props, has_color = _parse_ply_header(f)

        if fmt == "ascii":
            vertices = []
            for _ in range(n_points):
                tokens = f.readline().split()
                row = {}
                for (name, ply_type), tok in zip(vertex_props, tokens):
                    row[name] = float(tok) if ply_type in ("float", "float32", "double", "float64") else int(tok)
                vertices.append(row)
        elif fmt == "binary_little_endian":
            dtype = np.dtype([(name, "<" + PLY_TYPE_TO_NUMPY[t]) for name, t in vertex_props])
            raw = f.read(dtype.itemsize * n_points)
            arr = np.frombuffer(raw, dtype=dtype, count=n_points)
            vertices = [{name: arr[i][name] for name, _ in vertex_props} for i in range(n_points)]
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", n_points))
        for i, p in enumerate(vertices):
            f.write(struct.pack("<Q", i + 1))           # point3D_id
            f.write(struct.pack("<3d", float(p["x"]), float(p["y"]), float(p["z"])))
            if has_color:
                f.write(struct.pack("<3B", int(p["red"]), int(p["green"]), int(p["blue"])))
            else:
                f.write(struct.pack("<3B", 128, 128, 128))  # grey fallback
            f.write(struct.pack("<d", 0.0))             # reprojection error
            f.write(struct.pack("<Q", 0))               # num track elements


def copy_images_to_colmap_folder(source_dir, destination_dir):
    """Copy all files from source_dir into the COLMAP images folder."""
    source_dir = Path(source_dir)
    destination_dir = Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    for existing in destination_dir.iterdir():
        if existing.is_file() or existing.is_symlink():
            existing.unlink()
        elif existing.is_dir():
            shutil.rmtree(existing)

    copied = 0
    for image_path in sorted(source_dir.iterdir()):
        if image_path.is_file():
            shutil.copy2(image_path, destination_dir / image_path.name)
            copied += 1

    return copied


def main():
    with open(TRANSFORMS_JSON) as f:
        data = json.load(f)

    camera_angle_x = data["camera_angle_x"]
    fl_x = (IMAGE_W / 2) / math.tan(camera_angle_x / 2)
    fl_y = fl_x  # square pixels assumed
    cx, cy = IMAGE_W / 2, IMAGE_H / 2

    sparse_dir = Path(OUTPUT_DIR) / "sparse" / "0"
    images_dir = Path(OUTPUT_DIR) / "images"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    write_cameras_bin(sparse_dir / "cameras.bin", fl_x, fl_y, cx, cy, IMAGE_W, IMAGE_H)
    write_images_bin(sparse_dir / "images.bin", data["frames"])
    write_points3d_bin(sparse_dir / "points3D.bin", POINTS_PLY)
    copied_images = copy_images_to_colmap_folder(SOURCE_IMAGES_DIR, images_dir)

    print(f"Done — COLMAP dataset written to {OUTPUT_DIR}/")
    print(f"  cameras : 1 shared PINHOLE")
    print(f"  images  : {len(data['frames'])} frames")
    print(f"  copied  : {copied_images} files from {SOURCE_IMAGES_DIR}")
    print(f"  fl_x/y  : {fl_x:.2f}")
    print(f"  cx/cy   : {cx}/{cy}")
    print()
    print("Images exported to:")
    print(f"  {images_dir}")


if __name__ == "__main__":
    main()