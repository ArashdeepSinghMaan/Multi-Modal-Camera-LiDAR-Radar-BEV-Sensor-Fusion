"""Rigid transforms, camera model, ground-plane homography and rotated-box IoU."""
import numpy as np

# camera_link (x fwd, y left, z up) -> optical (z fwd, x right, y down)
R_LINK_FROM_OPTICAL = np.array([[0.0, 0.0, 1.0],
                                [-1.0, 0.0, 0.0],
                                [0.0, -1.0, 0.0]])


def rpy_to_R(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def make_T(xyz, rpy_deg=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = rpy_to_R(*np.deg2rad(rpy_deg))
    T[:3, 3] = xyz
    return T


def extrinsic_T(ext):
    """base_link <- sensor transform from config {xyz, rpy_deg}."""
    return make_T(ext["xyz"], ext["rpy_deg"])


def inv_T(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def transform_points(T, P):
    """P_B = R P_A + t for an (N,3) array."""
    return P @ T[:3, :3].T + T[:3, 3]


def relative_T(T_base_a, T_base_b):
    """Transform taking points in frame a into frame b (e.g. camera <-> lidar)."""
    return inv_T(T_base_b) @ T_base_a


def intrinsics(cam_cfg):
    return np.array([[cam_cfg["fx"], 0, cam_cfg["cx"]],
                     [0, cam_cfg["fy"], cam_cfg["cy"]],
                     [0, 0, 1.0]])


def T_base_optical(cam_ext_T, extra_pitch_rad=0.0):
    """base_link <- camera optical frame, optionally with an unmodelled pitch error."""
    T = cam_ext_T.copy()
    if extra_pitch_rad:
        T[:3, :3] = T[:3, :3] @ rpy_to_R(0, extra_pitch_rad, 0)
    T2 = np.eye(4)
    T2[:3, :3] = R_LINK_FROM_OPTICAL
    return T @ T2


def project(K, T_base_opt, P_base):
    """p = K [R|t] P. Returns (N,2) pixels and (N,) depth."""
    Pc = transform_points(inv_T(T_base_opt), P_base)
    z = Pc[:, 2]
    uv = (Pc @ K.T)[:, :2] / np.maximum(z, 1e-6)[:, None]
    return uv, z


def ground_homography(K, T_base_opt):
    """H mapping ground-plane BEV points (x, y, 1) with Z=0 to image pixels."""
    T = inv_T(T_base_opt)
    R, t = T[:3, :3], T[:3, 3]
    return K @ np.column_stack([R[:, 0], R[:, 1], t])


def image_to_ground(H_inv, uv):
    """p_BEV = H^-1 p_image."""
    uv = np.atleast_2d(uv)
    p = np.column_stack([uv, np.ones(len(uv))]) @ H_inv.T
    return p[:, :2] / p[:, 2:3]


# ---------------------------------------------------------------- boxes
def box_corners_bev(x, y, l, w, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    dx = np.array([l, l, -l, -l]) / 2
    dy = np.array([w, -w, -w, w]) / 2
    return np.column_stack([x + c * dx - s * dy, y + s * dx + c * dy])


def box_corners_3d(x, y, z, l, w, h, yaw):
    b = box_corners_bev(x, y, l, w, yaw)
    zz = np.array([z - h / 2] * 4 + [z + h / 2] * 4)
    return np.column_stack([np.vstack([b, b]), zz])


def _poly_area(P):
    if len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clip(subject, clipper):
    """Sutherland-Hodgman clipping of convex polygons (both CCW)."""
    out = list(subject)
    n = len(clipper)
    for i in range(n):
        a, b = clipper[i], clipper[(i + 1) % n]
        inp, out = out, []
        if not inp:
            break

        def inside(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

        def inter(p, q):
            d1 = np.array(q) - np.array(p)
            d2 = b - a
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-12:
                return p
            t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / den
            return np.array(p) + t * d1

        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            if inside(q):
                if not inside(p):
                    out.append(inter(p, q))
                out.append(q)
            elif inside(p):
                out.append(inter(p, q))
    return np.array(out) if out else np.zeros((0, 2))


def _ccw(P):
    x, y = P[:, 0], P[:, 1]
    return P if (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) > 0 else P[::-1]


def bev_intersection(a, b):
    """a, b: (x, y, l, w, yaw). Returns intersection area."""
    pa = _ccw(box_corners_bev(*a))
    pb = _ccw(box_corners_bev(*b))
    return _poly_area(_clip(pa, pb))


def bev_iou(a, b):
    inter = bev_intersection(a, b)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def iou_3d(a, b):
    """a, b: (x, y, z, l, w, h, yaw) with z the box centre."""
    inter = bev_intersection((a[0], a[1], a[3], a[4], a[6]), (b[0], b[1], b[3], b[4], b[6]))
    zo = max(0.0, min(a[2] + a[5] / 2, b[2] + b[5] / 2) - max(a[2] - a[5] / 2, b[2] - b[5] / 2))
    vi = inter * zo
    return vi / (a[3] * a[4] * a[5] + b[3] * b[4] * b[5] - vi + 1e-9)


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
