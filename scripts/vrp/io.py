"""File formats: COLMAP text models, COLMAP dense depth maps, PLY point clouds."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import PipelineError

# ---------------------------------------------------------------------------
# COLMAP text model (cameras.txt, images.txt, points3D.txt)
# ---------------------------------------------------------------------------

SUPPORTED_MODELS = {"PINHOLE", "SIMPLE_PINHOLE"}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def K(self) -> np.ndarray:
        if self.model == "PINHOLE":
            fx, fy, cx, cy = self.params[:4]
        elif self.model == "SIMPLE_PINHOLE":
            f, cx, cy = self.params[:3]
            fx = fy = f
        else:
            raise PipelineError(
                f"Camera model {self.model} is not supported for projection. Use PINHOLE "
                "(fixed RealSense intrinsics) or run image_undistorter and use the dense model.")
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


@dataclass
class Image:
    id: int
    qvec: np.ndarray          # w, x, y, z (world -> camera)
    tvec: np.ndarray          # world -> camera
    camera_id: int
    name: str
    xys: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    point3d_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def R(self) -> np.ndarray:
        return qvec_to_rotmat(self.qvec)

    def center(self) -> np.ndarray:
        return -self.R().T @ self.tvec


@dataclass
class Point3D:
    id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    image_ids: np.ndarray
    point2d_idxs: np.ndarray


def qvec_to_rotmat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rotmat_to_qvec(R) -> np.ndarray:
    R = np.asarray(R, float)
    K = np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
        [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
        [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]],
    ]) / 3.0
    vals, vecs = np.linalg.eigh(K)
    q = vecs[[3, 0, 1, 2], np.argmax(vals)]
    return -q if q[0] < 0 else q


def _data_lines(p: Path):
    if not p.is_file():
        raise PipelineError(f"Missing COLMAP file: {p}")
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line


def read_cameras_text(p: Path) -> dict[int, Camera]:
    cams = {}
    for line in _data_lines(p):
        e = line.split()
        cams[int(e[0])] = Camera(int(e[0]), e[1], int(e[2]), int(e[3]),
                                 np.array([float(v) for v in e[4:]]))
    return cams


def read_images_text(p: Path) -> dict[int, Image]:
    images = {}
    if not p.is_file():
        raise PipelineError(f"Missing COLMAP file: {p}")
    with open(p) as f:
        lines = [l.rstrip("\n") for l in f if not l.startswith("#")]
    # Each image uses two lines; the second (2D points) may be empty.
    for i in range(0, len(lines) - 1, 2):
        e = lines[i].split()
        if not e:
            continue
        img = Image(int(e[0]), np.array(e[1:5], float), np.array(e[5:8], float), int(e[8]),
                    " ".join(e[9:]))
        pts = lines[i + 1].split()
        if pts:
            a = np.array(pts, float).reshape(-1, 3)
            img.xys = a[:, :2]
            img.point3d_ids = a[:, 2].astype(np.int64)
        images[img.id] = img
    return images


def read_points3d_text(p: Path) -> dict[int, Point3D]:
    pts = {}
    for line in _data_lines(p):
        e = line.split()
        track = np.array(e[8:], dtype=np.int64).reshape(-1, 2)
        pts[int(e[0])] = Point3D(int(e[0]), np.array(e[1:4], float), np.array(e[4:7], int),
                                 float(e[7]), track[:, 0], track[:, 1])
    return pts


def read_model_text(folder: Path):
    folder = Path(folder)
    return (read_cameras_text(folder / "cameras.txt"),
            read_images_text(folder / "images.txt"),
            read_points3d_text(folder / "points3D.txt"))


def write_model_text(folder: Path, cameras, images, points3d) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "cameras.txt", "w") as f:
        f.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n")
        for c in cameras.values():
            f.write(f"{c.id} {c.model} {c.width} {c.height} " + " ".join(f"{v:.10g}" for v in c.params) + "\n")
    with open(folder / "images.txt", "w") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for im in images.values():
            f.write(f"{im.id} " + " ".join(f"{v:.12g}" for v in (*im.qvec, *im.tvec)) + f" {im.camera_id} {im.name}\n")
            f.write(" ".join(f"{x:.4f} {y:.4f} {int(pid)}" for (x, y), pid in zip(im.xys, im.point3d_ids)) + "\n")
    with open(folder / "points3D.txt", "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        for p in points3d.values():
            track = " ".join(f"{a} {b}" for a, b in zip(p.image_ids, p.point2d_idxs))
            f.write(f"{p.id} " + " ".join(f"{v:.10g}" for v in p.xyz) + " " +
                    " ".join(str(int(v)) for v in p.rgb) + f" {p.error:.6g} {track}\n")


# ---------------------------------------------------------------------------
# COLMAP dense depth maps (stereo/depth_maps/<name>.geometric.bin)
# ---------------------------------------------------------------------------

def read_colmap_array(p: Path) -> np.ndarray:
    with open(p, "rb") as f:
        header = b""
        amp = 0
        while amp < 3:
            ch = f.read(1)
            if not ch:
                raise PipelineError(f"Bad COLMAP array header: {p}")
            header += ch
            amp += ch == b"&"
        w, h, c = (int(v) for v in header.decode().strip("&").split("&"))
        data = np.fromfile(f, np.float32)
    if data.size != w * h * c:
        raise PipelineError(f"COLMAP array size mismatch in {p}")
    arr = data.reshape((w, h, c), order="F").transpose(1, 0, 2)
    return arr[:, :, 0] if c == 1 else arr


def write_colmap_array(p: Path, arr: np.ndarray) -> None:
    a = arr if arr.ndim == 3 else arr[:, :, None]
    h, w, c = a.shape
    with open(p, "wb") as f:
        f.write(f"{w}&{h}&{c}&".encode())
        a.transpose(1, 0, 2).reshape(-1, order="F").astype(np.float32).tofile(f)


# ---------------------------------------------------------------------------
# PLY (ascii and binary little-endian; vertices only)
# ---------------------------------------------------------------------------

_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4",
              "uint": "u4", "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1",
              "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4",
              "float32": "f4", "float64": "f8"}


def read_ply(p: Path) -> dict[str, np.ndarray]:
    """Return a dict of vertex properties (x, y, z, and any others such as red, nx, label)."""
    p = Path(p)
    if not p.is_file():
        raise PipelineError(f"Missing PLY file: {p}")
    with open(p, "rb") as f:
        if f.readline().strip() != b"ply":
            raise PipelineError(f"Not a PLY file: {p}")
        fmt, n, props, in_vertex = None, 0, [], False
        while True:
            line = f.readline()
            if not line:
                raise PipelineError(f"Truncated PLY header: {p}")
            t = line.decode("ascii", "replace").split()
            if not t:
                continue
            if t[0] == "format":
                fmt = t[1]
            elif t[0] == "element":
                in_vertex = t[1] == "vertex"
                if in_vertex:
                    n = int(t[2])
                elif n and fmt != "ascii":
                    pass  # other elements after the vertices are ignored
            elif t[0] == "property" and in_vertex:
                if t[1] == "list":
                    raise PipelineError(f"List properties on vertices are not supported: {p}")
                props.append((t[2], _PLY_TYPES[t[1]]))
            elif t[0] == "end_header":
                break
        if fmt == "ascii":
            rows = [f.readline().split() for _ in range(n)]
            a = np.array(rows, dtype=float).reshape(n, len(props))
            return {name: a[:, i].astype(dt) for i, (name, dt) in enumerate(props)}
        if fmt != "binary_little_endian":
            raise PipelineError(f"PLY format {fmt} not supported: {p}")
        dt = np.dtype([(name, "<" + d) for name, d in props])
        data = np.fromfile(f, dtype=dt, count=n)
    if len(data) != n:
        raise PipelineError(f"PLY has fewer vertices than declared: {p}")
    return {name: np.asarray(data[name]) for name, _ in props}


def ply_xyz(v: dict) -> np.ndarray:
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)


def ply_rgb(v: dict) -> np.ndarray | None:
    if all(k in v for k in ("red", "green", "blue")):
        return np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8)
    return None


def write_ply(p: Path, xyz: np.ndarray, rgb: np.ndarray | None = None, extra: dict | None = None) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, np.float32).reshape(-1, 3)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if rgb is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    extra = extra or {}
    for k, v in extra.items():
        fields.append((k, "<f4" if np.asarray(v).dtype.kind == "f" else "<i4"))
    data = np.empty(len(xyz), dtype=fields)
    data["x"], data["y"], data["z"] = xyz.T
    if rgb is not None:
        rgb = np.asarray(rgb, np.uint8).reshape(-1, 3)
        data["red"], data["green"], data["blue"] = rgb.T
    for k, v in extra.items():
        data[k] = v
    names = {"<f4": "float", "u1": "uchar", "<i4": "int"}
    with open(p, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(xyz)}\n".encode())
        for name, t in fields:
            f.write(f"property {names[t]} {name}\n".encode())
        f.write(b"end_header\n")
        data.tofile(f)
