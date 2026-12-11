"""Multi-object tracker: constant-acceleration Kalman filter, state x = [x, y, vx, vy, ax, ay]^T,
tracked in the odom frame so that ego motion is removed. Radar velocity enters as a measurement."""
import numpy as np
from collections import Counter
from scipy.optimize import linear_sum_assignment


def to_odom(det, ego):
    c, s = np.cos(ego["yaw"]), np.sin(ego["yaw"])
    R = np.array([[c, -s], [s, c]])
    d = dict(det)
    p = R @ [det["x"], det["y"]] + [ego["x"], ego["y"]]
    d["x"], d["y"] = float(p[0]), float(p[1])
    d["cov"] = R @ det["cov"] @ R.T
    d["yaw"] = det["yaw"] + ego["yaw"]
    if det.get("vel") is not None:
        d["vel"] = R @ det["vel"]
        d["vel_cov"] = R @ det["vel_cov"] @ R.T
    return d


def to_base(obj, ego):
    c, s = np.cos(-ego["yaw"]), np.sin(-ego["yaw"])
    R = np.array([[c, -s], [s, c]])
    o = dict(obj)
    p = R @ [obj["x"] - ego["x"], obj["y"] - ego["y"]]
    o["x"], o["y"] = float(p[0]), float(p[1])
    o["vel"] = R @ obj["vel"]
    o["yaw"] = obj["yaw"] - ego["yaw"]
    return o


class Track:
    _next = 0

    def __init__(self, det, P0_vel):
        self.id = Track._next
        Track._next += 1
        self.x = np.zeros(6)
        self.x[:2] = det["x"], det["y"]
        self.P = np.diag([1, 1, P0_vel, P0_vel, 4.0, 4.0])
        self.P[:2, :2] = det["cov"] + np.eye(2) * 0.01
        if det.get("vel") is not None:
            self.x[2:4] = det["vel"]
            self.P[2:4, 2:4] = det["vel_cov"] + np.eye(2) * 0.05
        self.hits, self.misses, self.age, self.confirmed = 1, 0, 1, False
        self.cls_votes = Counter({det["cls"]: det["score"]})
        self.dims = np.array([det["l"], det["w"], det["h"]])
        self.z, self.yaw, self.score = det["z"], det["yaw"], det["score"]

    def predict(self, dt, q):
        F = np.eye(6)
        F[0, 2] = F[1, 3] = dt
        F[2, 4] = F[3, 5] = dt
        F[0, 4] = F[1, 5] = 0.5 * dt ** 2
        G = np.array([dt ** 3 / 6, dt ** 2 / 2, dt])
        Q1 = np.outer(G, G) * q ** 2
        Q = np.zeros((6, 6))
        for i, idx in enumerate([(0, 2, 4), (1, 3, 5)]):
            Q[np.ix_(idx, idx)] = Q1
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1

    def update(self, det):
        z = [det["x"], det["y"]]
        H = np.zeros((2, 6))
        H[0, 0] = H[1, 1] = 1
        R = det["cov"] + np.eye(2) * 0.01
        if det.get("vel") is not None:
            z = z + list(det["vel"])
            H = np.vstack([H, np.zeros((2, 6))])
            H[2, 2] = H[3, 3] = 1
            Rf = np.zeros((4, 4))
            Rf[:2, :2], Rf[2:, 2:] = R, det["vel_cov"] + np.eye(2) * 0.01
            R = Rf
        y = np.array(z) - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        self.hits += 1
        self.misses = 0
        self.cls_votes[det["cls"]] += det["score"]
        if det["yaw_valid"]:
            self.dims = 0.7 * self.dims + 0.3 * np.array([det["l"], det["w"], det["h"]])
            self.z = det["z"]
        self.score = 0.7 * self.score + 0.3 * det["score"]
        sp = np.hypot(*self.x[2:4])
        self.yaw = np.arctan2(self.x[3], self.x[2]) if sp > 1.5 else det["yaw"]

    def output(self):
        cls = self.cls_votes.most_common(1)[0][0]
        return dict(track_id=self.id, cls=cls, x=self.x[0], y=self.x[1], z=self.z,
                    l=self.dims[0], w=self.dims[1], h=self.dims[2], yaw=self.yaw,
                    vel=self.x[2:4].copy(), acc=self.x[4:6].copy(), score=self.score, age=self.age)


class MultiObjectTracker:
    def __init__(self, cfg):
        self.c = cfg["tracker"]
        self.tracks = []
        self.t = None

    def reset(self):
        self.tracks, self.t = [], None

    def step(self, dets_odom, t):
        c = self.c
        dt = 0.1 if self.t is None else t - self.t
        self.t = t
        dets = [d for d in dets_odom if d["score"] >= c["score_threshold"]]
        for tr in self.tracks:
            tr.predict(dt, c["jerk_std"])
        C = np.full((len(self.tracks), len(dets)), 1e6)
        for i, tr in enumerate(self.tracks):
            S = tr.P[:2, :2]
            for j, d in enumerate(dets):
                y = np.array([d["x"], d["y"]]) - tr.x[:2]
                if np.hypot(*y) > 6:
                    continue
                m2 = y @ np.linalg.solve(S + d["cov"] + np.eye(2) * 0.05, y)
                if m2 < c["gate_chi2"]:
                    C[i, j] = m2
        matched_t, matched_d = set(), set()
        if C.size:
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] < 1e5:
                    self.tracks[i].update(dets[j])
                    matched_t.add(i)
                    matched_d.add(j)
        for i, tr in enumerate(self.tracks):
            if i not in matched_t:
                tr.misses += 1
            if tr.hits >= c["min_hits"]:
                tr.confirmed = True
        self.tracks = [tr for tr in self.tracks
                       if tr.misses <= (c["max_age"] if tr.confirmed else 0)]
        for j, d in enumerate(dets):
            if j not in matched_d and d["score"] >= c["birth_threshold"]:
                self.tracks.append(Track(d, P0_vel=100.0))
        return [tr.output() for tr in self.tracks if tr.confirmed and tr.misses == 0]

    def predict_future(self, horizon):
        """Constant-velocity + damped acceleration extrapolation of confirmed tracks."""
        out = {}
        for tr in self.tracks:
            if tr.confirmed and tr.misses == 0:
                out[tr.id] = tr.x[:2] + tr.x[2:4] * horizon + 0.25 * tr.x[4:6] * horizon ** 2
        return out
