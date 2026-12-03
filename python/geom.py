"""Geometry helpers. Conventions are those of the challenge's common.py:
camera x right, y up, z forward (pixel v grows downward); world y up; R = cam->world.
ERP: lon = atan2(x, z), lat = asin(y)."""
import numpy as np
import cv2

W_IMG, H_IMG = 864, 648
CX, CY = (W_IMG - 1) / 2.0, (H_IMG - 1) / 2.0


def hfov_to_f(hfov_deg, w=W_IMG):
    return (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)


def f_to_hfov(f, w=W_IMG):
    return np.degrees(2 * np.arctan((w / 2.0) / f))


def pix_to_bearing(xy, f):
    """(N,2) pixel coords -> (N,3) unit camera rays."""
    d = np.empty((len(xy), 3))
    d[:, 0] = (xy[:, 0] - CX) / f
    d[:, 1] = -(xy[:, 1] - CY) / f
    d[:, 2] = 1.0
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def bearing_to_pix(d, f):
    x = d[..., 0] / d[..., 2] * f + CX
    y = -d[..., 1] / d[..., 2] * f + CY
    return x, y


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def pose_to_R(yaw_deg, pitch_deg, roll_deg=0.0):
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    return rot_y(y) @ rot_x(p) @ rot_z(r)


def capture_plan():
    plan = [(45.0 * k, 0.0) for k in range(8)]
    plan += [(360.0 / 7 * k, 45.0) for k in range(7)]
    plan += [(360.0 / 14 + 360.0 / 7 * k, -45.0) for k in range(7)]
    plan += [(0.0, 90.0), (0.0, -90.0)]
    return plan


def expm(w):
    """Rodrigues: rotation vector(s) (...,3) -> rotation matrix (...,3,3)."""
    w = np.asarray(w, float)
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    K = np.zeros(w.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -w[..., 2], w[..., 1]
    K[..., 1, 0], K[..., 1, 2] = w[..., 2], -w[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -w[..., 1], w[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(th < 1e-9, 1.0 - th ** 2 / 6, np.sin(th) / th)
        b = np.where(th < 1e-9, 0.5 - th ** 2 / 24, (1 - np.cos(th)) / th ** 2)
    return np.eye(3) + a * K + b * (K @ K)


def logm(R):
    rv, _ = cv2.Rodrigues(np.asarray(R, float))
    return rv.ravel()


def rot_angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def proj_so3(M):
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def erp_dirs(W, H):
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    lon = (u - 0.5) * 2 * np.pi
    lat = (0.5 - v) * np.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)


def vignette_map(w=W_IMG, h=H_IMG):
    """Lens vignetting of the capture simulation (make_set.py): 1 - 0.18 r^2."""
    xs, ys = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h) * h / w)
    return (1.0 - 0.18 * (xs ** 2 + ys ** 2)).astype(np.float32)
