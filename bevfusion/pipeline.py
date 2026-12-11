"""Frame-level pipeline: time synchronisation -> per-sensor BEV encoding & detection."""
import time
import numpy as np
from .bev import (BEVGrid, lidar_to_base, lidar_bev, radar_to_base, radar_bev,
                  CameraBEVProjector, camera_bev, fused_tensor)
from .detectors import lidar_detect, radar_detect, camera_detect
from .geometry import extrinsic_T


class TemporalSynchronizer:
    """Explicit temporal buffer: pairs each LiDAR sweep (reference clock) with the
    nearest camera / radar message within `tolerance` seconds (ROS 2 equivalent:
    message_filters.ApproximateTimeSynchronizer)."""

    def __init__(self, tolerance, maxlen=10):
        self.tol, self.maxlen = tolerance, maxlen
        self.buf = {"camera": [], "radar": []}
        self.stats = {"camera": [0, 0], "radar": [0, 0]}  # [paired, missing]

    def push(self, sensor, msg):
        if msg is not None:
            self.buf[sensor].append(msg)
            self.buf[sensor] = self.buf[sensor][-self.maxlen:]

    def match(self, t_ref):
        out = {}
        for s, b in self.buf.items():
            best = min(b, key=lambda m: abs(m["t"] - t_ref), default=None)
            if best is not None and abs(best["t"] - t_ref) <= self.tol:
                out[s] = best
                b.remove(best)
                self.stats[s][0] += 1
            else:
                out[s] = None
                self.stats[s][1] += 1
        return out


class SensorProcessor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.grid = BEVGrid(cfg["bev"])
        self.cam = CameraBEVProjector(cfg)
        self.lidar_origin = extrinsic_T(cfg["sensors"]["lidar"]["extrinsic"])[:3, 3]
        self.radar_origin = extrinsic_T(cfg["sensors"]["radar"]["extrinsic"])[:3, 3]
        self.timing = {k: [] for k in ("lidar", "radar", "camera", "bev_tensor")}

    def process(self, lidar_msg, radar_msg, camera_msg, ego_vel, keep_tensors=False):
        cfg, g = self.cfg, self.grid
        t0 = time.perf_counter()
        Pl = lidar_to_base(lidar_msg["points"], cfg)
        F_l = lidar_bev(Pl, g, cfg)
        d_l = lidar_detect(Pl, g, cfg, self.lidar_origin)
        t1 = time.perf_counter()
        Pr = radar_to_base(radar_msg["points"], ego_vel, cfg) if radar_msg else np.zeros((0, 7))
        F_r = radar_bev(Pr, g)
        d_r = radar_detect(Pr, cfg, self.radar_origin)
        t2 = time.perf_counter()
        cb = self.cam.project(camera_msg["dets"]) if camera_msg else []
        F_c = camera_bev(cb, g, cfg["classes"])
        d_c = camera_detect(cb, cfg)
        t3 = time.perf_counter()
        F = fused_tensor(F_c, F_l, F_r)
        t4 = time.perf_counter()
        for k, v in zip(self.timing, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            self.timing[k].append(v)
        out = dict(dets={"lidar": d_l, "radar": d_r, "camera": d_c})
        if keep_tensors:
            out.update(F_bev=F, lidar_base=Pl, radar_base=Pr)
        return out
