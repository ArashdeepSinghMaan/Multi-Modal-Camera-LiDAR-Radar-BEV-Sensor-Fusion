"""Per-sensor 3D detectors operating in base_link / BEV."""
import numpy as np
from scipy import ndimage
from sklearn.cluster import DBSCAN


def _det(sensor, x, y, cls, score, cov, z=None, l=None, w=None, h=None, yaw=0.0,
         yaw_valid=False, vel=None, vel_cov=None, priors=None):
    pl, pw, ph = priors[cls]
    return dict(sensor=sensor, x=float(x), y=float(y), z=float(z if z is not None else ph / 2),
                l=float(l or pl), w=float(w or pw), h=float(h or ph), yaw=float(yaw),
                yaw_valid=yaw_valid, cls=cls, score=float(score), cov=cov,
                vel=vel, vel_cov=vel_cov)


# ------------------------------------------------------------------ LiDAR
def _lshape_fit(xy):
    """Search-based rectangle fit with the closeness criterion (Zhang et al. 2017)."""
    best, best_th = -np.inf, 0.0
    for th in np.deg2rad(np.arange(0, 90, 3)):
        e1, e2 = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
        c1, c2 = xy @ e1, xy @ e2
        d1 = np.minimum(c1.max() - c1, c1 - c1.min())
        d2 = np.minimum(c2.max() - c2, c2 - c2.min())
        d = np.maximum(np.minimum(d1, d2), 0.05)
        score = (1.0 / d).sum()
        if score > best:
            best, best_th = score, th
    e1 = np.array([np.cos(best_th), np.sin(best_th)])
    e2 = np.array([-np.sin(best_th), np.cos(best_th)])
    c1, c2 = xy @ e1, xy @ e2
    a = (c1.max() - c1.min(), c2.max() - c2.min())
    ctr = e1 * (c1.max() + c1.min()) / 2 + e2 * (c2.max() + c2.min()) / 2
    if a[0] >= a[1]:
        return ctr, a[0], a[1], best_th, e1, e2
    return ctr, a[1], a[0], best_th + np.pi / 2, e2, e1


def _classify_lidar(l, w, h, inten):
    # geometry + mean reflectivity (vehicle paint/plates return stronger than people/bikes)
    if l > 2.6 or w > 1.35 or (inten > 0.42 and h < 1.9):
        return "car"
    if l > 1.2 and h > 1.2:
        return "cyclist"
    return "pedestrian"


def lidar_detect(points_base, grid, cfg, lidar_origin):
    dc, pri = cfg["lidar_detector"], cfg["class_priors"]
    P = points_base[(points_base[:, 2] > dc["ground_z"]) & (points_base[:, 2] < dc["max_z"])
                    & (points_base[:, 3] > 0.05)]                         # drops weak fog backscatter
    ix, iy, v = grid.to_cells(P[:, :2])
    P, ix, iy = P[v], ix[v], iy[v]
    occ = np.zeros((grid.nx, grid.ny), bool)
    occ[ix, iy] = True
    occ = ndimage.binary_dilation(occ, np.ones((3, 3)))
    lab, n = ndimage.label(occ)
    plab = lab[ix, iy]
    dets = []
    for k in range(1, n + 1):
        Q = P[plab == k]
        if len(Q) < dc["min_points"]:
            continue
        ctr, l, w, yaw, e1, e2 = _lshape_fit(Q[:, :2])
        hmax = Q[:, 2].max()
        cls = _classify_lidar(l, w, hmax, Q[:, 3].mean())
        if cls == "car" and (l > 7.5 or w > 3.2):
            continue                                                       # walls / merged blobs
        pl, pw, ph = pri[cls]
        # partial (L-shaped / one-sided) views: push centre away from sensor up to prior extent
        to_s = lidar_origin[:2] - ctr
        if cls == "car" and w < 0.6:
            # single visible face: decide whether it is the short (rear/front) or long side
            away = e2 * (-np.sign(e2 @ to_s) or 1.0)
            if l < 3.0:                                   # rear / front face -> length is along the normal
                ctr, yaw, l, w = ctr + away * pl / 2, np.arctan2(away[1], away[0]), pl, max(l, pw)
            else:                                         # side face
                ctr, w, l = ctr + away * pw / 2, pw, max(l, pl)
        else:
            for ax, ext, pe in ((e1, l, pl), (e2, w, pw)):
                if ext < pe:
                    sgn = -np.sign(ax @ to_s) or 1.0
                    ctr = ctr + sgn * ax * (pe - ext) / 2
            l, w = max(l, pl), max(w, pw)
        r = np.hypot(*(ctr - lidar_origin[:2]))
        sig = 0.15 + 0.004 * r + (0.25 if len(Q) < 20 else 0.0)
        score = (1 - np.exp(-len(Q) / 12)) * 0.95
        if cls == "car" and hmax < 0.9:
            score *= 0.5
        dets.append(_det("lidar", ctr[0], ctr[1], cls, score, np.eye(2) * sig ** 2,
                         z=max(hmax, ph) / 2, l=l, w=w, h=max(hmax, 0.5), yaw=yaw, yaw_valid=True,
                         priors=pri))
    return dets


# ------------------------------------------------------------------ Radar
def radar_detect(radar_base, cfg, radar_origin):
    """DBSCAN on (x, y, v_comp); full 2D velocity by least squares over the cluster's rays."""
    dc, pri = cfg["radar_detector"], cfg["class_priors"]
    if len(radar_base) == 0:
        return []
    X = np.column_stack([radar_base[:, :2], radar_base[:, 3] * dc["velocity_scale"]])
    lab = DBSCAN(eps=dc["dbscan_eps"], min_samples=1).fit_predict(X)
    az_std = np.deg2rad(cfg["sensors"]["radar"]["azimuth_noise_deg"])
    dets = []
    for k in np.unique(lab):
        Q = radar_base[lab == k]
        n, rcs = len(Q), Q[:, 4].mean()
        vr = Q[:, 3]
        moving = abs(np.median(vr)) > 0.6
        if not moving and (n < 2 or rcs < 4.0):
            continue                                                       # static clutter
        if n == 1 and rcs < -6:
            continue
        cls = "car" if rcs > 6.5 else ("pedestrian" if rcs < 0.5 else "cyclist")
        U = Q[:, 5:7]
        # least squares v from v_r,i = u_i . v, regularised across the mean ray
        um = U.mean(0) / np.linalg.norm(U.mean(0))
        up = np.array([-um[1], um[0]])
        lam = 25.0
        A = U.T @ U + lam * np.outer(up, up)
        vel = np.linalg.solve(A, U.T @ vr)
        spread = np.ptp(np.arctan2(U[:, 1], U[:, 0])) if n > 1 else 0.0
        s_rad, s_tan = 0.12 / np.sqrt(n), (6.0 if spread < np.deg2rad(2) else 2.5)
        Rm = np.column_stack([um, up])
        vel_cov = Rm @ np.diag([s_rad ** 2, s_tan ** 2]) @ Rm.T
        l, w, h = pri[cls]
        ctr = Q[:, :2].mean(0) + um * (l + w) / 4                          # hits lie on near face
        r = np.hypot(*(ctr - radar_origin[:2]))
        s_r, s_t = 0.6, max(0.4, r * az_std / np.sqrt(n)) + 0.4
        cov = Rm @ np.diag([s_r ** 2, s_t ** 2]) @ Rm.T
        score = (1 - np.exp(-n / 2.5)) * (0.75 if moving else 0.55) + 0.02 * np.clip(rcs, 0, 10)
        yaw = np.arctan2(vel[1], vel[0]) if np.hypot(*vel) > 1.0 else 0.0
        dets.append(_det("radar", ctr[0], ctr[1], cls, min(score, 0.95), cov, yaw=yaw,
                         yaw_valid=False, vel=vel, vel_cov=vel_cov, priors=pri))
    return dets


# ------------------------------------------------------------------ Camera
def camera_detect(cam_bev_dets, cfg):
    pri = cfg["class_priors"]
    return [_det("camera", d["x"], d["y"], d["cls"], d["score"], d["cov"], priors=pri)
            for d in cam_bev_dets]
