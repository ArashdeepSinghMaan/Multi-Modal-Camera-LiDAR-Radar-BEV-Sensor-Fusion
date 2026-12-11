"""BEV grid and per-sensor BEV encoders (LiDAR, Radar, Camera) + fused tensor F_BEV."""
import numpy as np
from .geometry import (extrinsic_T, transform_points, intrinsics, T_base_optical,
                       ground_homography, image_to_ground)


class BEVGrid:
    def __init__(self, bev_cfg):
        self.x_min, self.x_max = bev_cfg["x_min"], bev_cfg["x_max"]
        self.y_min, self.y_max = bev_cfg["y_min"], bev_cfg["y_max"]
        self.res = bev_cfg["resolution"]
        self.nx = int(round((self.x_max - self.x_min) / self.res))
        self.ny = int(round((self.y_max - self.y_min) / self.res))

    def to_cells(self, xy):
        """x_bev = (x - x_min)/res, y_bev = (y - y_min)/res. Returns ix, iy, valid."""
        ix = np.floor((xy[:, 0] - self.x_min) / self.res).astype(int)
        iy = np.floor((xy[:, 1] - self.y_min) / self.res).astype(int)
        valid = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return ix, iy, valid

    def cell_centers(self, ix, iy):
        return np.column_stack([self.x_min + (ix + 0.5) * self.res, self.y_min + (iy + 0.5) * self.res])

    def _scatter(self, ix, iy, vals, op="add"):
        out = np.zeros((self.nx, self.ny), np.float32)
        if op == "add":
            np.add.at(out, (ix, iy), vals)
        elif op == "max":
            out.fill(-np.inf)
            np.maximum.at(out, (ix, iy), vals)
            out[np.isinf(out)] = 0
        return out


LIDAR_CHANNELS = ["height_max", "intensity_mean", "log_density", "ground", "obstacle"]
RADAR_CHANNELS = ["occupancy", "velocity_comp", "rcs_mean", "log_density"]


def lidar_to_base(points, cfg):
    T = extrinsic_T(cfg["sensors"]["lidar"]["extrinsic"])
    return np.column_stack([transform_points(T, points[:, :3].astype(float)), points[:, 3]])


def lidar_bev(points_base, grid, cfg):
    dc = cfg["lidar_detector"]
    ix, iy, v = grid.to_cells(points_base[:, :2])
    P, ix, iy = points_base[v], ix[v], iy[v]
    ground = P[:, 2] < dc["ground_z"]
    obst = (~ground) & (P[:, 2] < dc["max_z"])
    cnt = grid._scatter(ix, iy, np.ones(len(P)))
    F = np.zeros((len(LIDAR_CHANNELS), grid.nx, grid.ny), np.float32)
    F[0] = grid._scatter(ix[obst], iy[obst], P[obst, 2], "max")
    F[1] = grid._scatter(ix, iy, P[:, 3]) / np.maximum(cnt, 1)
    F[2] = np.log1p(cnt)
    F[3] = grid._scatter(ix[ground], iy[ground], np.ones(ground.sum())) > 0
    F[4] = grid._scatter(ix[obst], iy[obst], np.ones(obst.sum())) > 0
    return F


def radar_to_base(points, ego_vel, cfg):
    """Radar frame -> base_link, plus ego-motion compensated radial velocity.

    Measured v_r = (v_obj - v_ego) . u   =>   v_obj . u = v_r + v_ego . u
    """
    T = extrinsic_T(cfg["sensors"]["radar"]["extrinsic"])
    if len(points) == 0:
        return np.zeros((0, 7))
    q = points[:, :3].astype(float)
    u = q / np.linalg.norm(q, axis=1, keepdims=True)
    u_base = u @ T[:3, :3].T
    P = transform_points(T, q)
    v_comp = points[:, 3] + u_base[:, :2] @ np.asarray(ego_vel[:2])
    # columns: x, y, z, v_comp, rcs, ux, uy (unit ray in base, from radar origin)
    return np.column_stack([P, v_comp, points[:, 4], u_base[:, 0], u_base[:, 1]])


def radar_bev(radar_base, grid):
    F = np.zeros((len(RADAR_CHANNELS), grid.nx, grid.ny), np.float32)
    if len(radar_base) == 0:
        return F
    ix, iy, v = grid.to_cells(radar_base[:, :2])
    R, ix, iy = radar_base[v], ix[v], iy[v]
    cnt = grid._scatter(ix, iy, np.ones(len(R)))
    F[0] = cnt > 0
    F[1] = grid._scatter(ix, iy, R[:, 3]) / np.maximum(cnt, 1)
    F[2] = grid._scatter(ix, iy, R[:, 4]) / np.maximum(cnt, 1)
    F[3] = np.log1p(cnt)
    return F


class CameraBEVProjector:
    """Ground-plane (Z=0) homography projection of 2D detections into BEV."""

    def __init__(self, cfg):
        c = cfg["sensors"]["camera"]
        self.K = intrinsics(c)
        self.T = T_base_optical(extrinsic_T(c["extrinsic"]))
        self.H = ground_homography(self.K, self.T)
        self.H_inv = np.linalg.inv(self.H)
        self.cam_xy = self.T[:3, 3][:2]
        self.cam_h = self.T[2, 3]
        self.f = c["fy"]
        self.priors = cfg["class_priors"]
        self.pitch_std = np.deg2rad(cfg["simulation"]["camera_pitch_jitter_deg"])

    def project(self, dets):
        """2D boxes -> BEV centre + covariance (depth uncertainty grows with r^2)."""
        out = []
        for d in dets:
            u1, v1, u2, v2 = d["box"]
            uc = 0.5 * (u1 + u2)
            if v2 <= self.K[1, 2] + 1:          # bottom edge above horizon: no ground intersection
                continue
            g = image_to_ground(self.H_inv, [[uc, v2]])[0]    # nearest ground contact point
            ray = g - self.cam_xy
            r0 = np.linalg.norm(ray)
            if r0 < 1 or r0 > 150:
                continue
            u = ray / r0
            l, w, h = self.priors[d["cls"]]
            ctr = g + u * (l + w) / 4                          # contact point -> box centre
            r = r0 + (l + w) / 4
            sig_pix = 0.04 * (v2 - v1) + 1.5
            sig_ang = np.hypot(self.pitch_std, sig_pix / self.f)
            sig_depth = (r ** 2 / self.cam_h) * sig_ang + 0.3
            sig_lat = r * (0.02 * (u2 - u1) + 1.5) / self.f + 0.15
            Rm = np.array([[u[0], -u[1]], [u[1], u[0]]])
            cov = Rm @ np.diag([sig_depth ** 2, sig_lat ** 2]) @ Rm.T
            out.append(dict(x=ctr[0], y=ctr[1], cov=cov, cls=d["cls"], score=d["score"], ray=u,
                            l=l, w=w, h=h))
        return out


def camera_bev(cam_bev_dets, grid, classes):
    """Semantic camera BEV features: class-score Gaussians elongated along the camera ray."""
    F = np.zeros((len(classes), grid.nx, grid.ny), np.float32)
    for d in cam_bev_dets:
        ci = classes.index(d["cls"])
        S = d["cov"]
        ext = 3 * np.sqrt(np.max(np.linalg.eigvalsh(S)))
        x0, x1 = d["x"] - ext, d["x"] + ext
        y0, y1 = d["y"] - ext, d["y"] + ext
        ixa, iya, _ = grid.to_cells(np.array([[x0, y0]]))
        ixb, iyb, _ = grid.to_cells(np.array([[x1, y1]]))
        ixa, ixb = np.clip([ixa[0], ixb[0]], 0, grid.nx - 1)
        iya, iyb = np.clip([iya[0], iyb[0]], 0, grid.ny - 1)
        if ixb <= ixa or iyb <= iya:
            continue
        IX, IY = np.meshgrid(np.arange(ixa, ixb + 1), np.arange(iya, iyb + 1), indexing="ij")
        C = grid.cell_centers(IX.ravel(), IY.ravel()) - [d["x"], d["y"]]
        m = np.einsum("ni,ij,nj->n", C, np.linalg.inv(S), C)
        val = (d["score"] * np.exp(-0.5 * m)).reshape(IX.shape)
        F[ci, ixa:ixb + 1, iya:iyb + 1] = np.maximum(F[ci, ixa:ixb + 1, iya:iyb + 1], val)
    return F


def fused_tensor(F_cam, F_lidar, F_radar):
    """F_BEV = [F_camera, F_lidar, F_radar] (early-fusion input, C x X x Y)."""
    return np.concatenate([F_cam, F_lidar, F_radar], axis=0)
