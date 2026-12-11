"""Late (detection-level) fusion in BEV with Mahalanobis gating + Hungarian assignment."""
import numpy as np
from scipy.optimize import linear_sum_assignment

ORDER = ("lidar", "camera", "radar")   # most to least geometrically precise


def _in_nominal_fov(x, y, sensor, cfg):
    r = np.hypot(x, y)
    if r > cfg["fusion"]["nominal_range"][sensor]:
        return False
    az = abs(np.degrees(np.arctan2(y, x)))
    if sensor == "camera":
        return x > 1 and az < 30
    if sensor == "radar":
        return x > 1 and az < cfg["sensors"]["radar"]["fov_deg"] / 2
    return True


def _fuse_cluster(members, enabled, cfg):
    by = {m["sensor"]: m for m in members}
    infos = [np.linalg.inv(m["cov"]) for m in members]
    I = sum(infos)
    cov = np.linalg.inv(I)
    xy = cov @ sum(Ii @ np.array([m["x"], m["y"]]) for Ii, m in zip(infos, members))
    if "camera" in by:
        cls = by["camera"]["cls"]
    elif "lidar" in by:
        cls = by["lidar"]["cls"]
    else:
        cls = by["radar"]["cls"]
    pl, pw, ph = cfg["class_priors"][cls]
    if "lidar" in by:
        L = by["lidar"]
        l, w, h, z, yaw, yaw_valid = L["l"], L["w"], L["h"], L["z"], L["yaw"], True
        if cfg["class_priors"][L["cls"]] != cfg["class_priors"][cls]:
            l, w = max(min(l, pl * 1.3), pl * 0.7), max(min(w, pw * 1.3), pw * 0.7)
    else:
        l, w, h, z, yaw, yaw_valid = pl, pw, ph, ph / 2, 0.0, False
    vel, vel_cov = None, None
    if "radar" in by:
        vel, vel_cov = by["radar"]["vel"], by["radar"]["vel_cov"]
        if not yaw_valid and np.hypot(*vel) > 1.0:
            yaw, yaw_valid = float(np.arctan2(vel[1], vel[0])), True
    score = 1 - np.prod([1 - m["score"] for m in members])
    for s in enabled:                               # negative evidence from sensors that should have seen it
        if s not in by and _in_nominal_fov(xy[0], xy[1], s, cfg):
            score *= 1 - cfg["fusion"]["miss_penalty"][s]
    return dict(x=float(xy[0]), y=float(xy[1]), z=float(z), l=float(l), w=float(w), h=float(h),
                yaw=float(yaw), yaw_valid=yaw_valid, cls=cls, score=float(score), cov=cov,
                vel=vel, vel_cov=vel_cov, sources=tuple(sorted(by)))


def late_fusion(dets_by_sensor, enabled, cfg):
    fc = cfg["fusion"]
    clusters = []
    for s in ORDER:
        if s not in enabled:
            continue
        new = dets_by_sensor.get(s, [])
        if not clusters:
            clusters = [[d] for d in new]
            continue
        if not new:
            continue
        reps = [_fuse_cluster(c, [], cfg) for c in clusters]
        C = np.full((len(reps), len(new)), 1e6)
        for i, r in enumerate(reps):
            for j, d in enumerate(new):
                dxy = np.array([d["x"] - r["x"], d["y"] - r["y"]])
                if np.hypot(*dxy) > fc["max_gate_dist"][s]:
                    continue
                m2 = dxy @ np.linalg.solve(r["cov"] + d["cov"], dxy)
                if m2 < fc["gate_chi2"]:
                    C[i, j] = m2 + (1.0 if r["cls"] != d["cls"] else 0.0)
        ri, ci = linear_sum_assignment(C)
        used = set()
        for i, j in zip(ri, ci):
            if C[i, j] < 1e5:
                clusters[i].append(new[j])
                used.add(j)
        clusters += [[d] for j, d in enumerate(new) if j not in used]
    return [_fuse_cluster(c, enabled, cfg) for c in clusters]
