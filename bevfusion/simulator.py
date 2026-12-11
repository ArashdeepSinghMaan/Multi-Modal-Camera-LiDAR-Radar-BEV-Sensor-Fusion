"""Synthetic multi-sensor driving-scene generator with 3D ground truth.

Stands in for a multimodal dataset (nuScenes / View-of-Delft ...) when none is
available. Produces, per frame and with independent timestamps:
  * a 32-beam spinning LiDAR, ray-cast against 3D boxes and the ground (occlusion
    is physical), with fog attenuation and backscatter;
  * a 4D imaging radar: sparse points with range/azimuth/elevation noise,
    radial (Doppler) velocity relative to the moving ego, RCS, SNR, clutter, ghosts;
  * a front camera "YOLO": 2D boxes obtained by projecting the true 3D boxes
    through the true camera (incl. unmodelled pitch jitter), with size- and
    visibility-dependent miss rate, pixel noise, class confusion and false alarms.
Everything is published in the sensor's own frame; the pipeline must use the
extrinsics to bring it back into base_link.
"""
import numpy as np
from .geometry import (extrinsic_T, inv_T, transform_points, intrinsics, T_base_optical,
                       project, box_corners_3d, box_corners_bev, wrap_angle)

REFLECTIVITY = {"car": 0.5, "pedestrian": 0.25, "cyclist": 0.35}
RCS_DBSM = {"car": 10.0, "pedestrian": -3.0, "cyclist": 3.0}
RADAR_PTS = {"car": 6.0, "pedestrian": 1.5, "cyclist": 2.5}


class Obj:
    __slots__ = ("id", "cls", "x", "y", "yaw", "l", "w", "h", "speed", "acc", "acc_t", "vy_cross")

    def __init__(self, oid, cls, x, y, yaw, dims, speed, vy_cross=0.0):
        self.id, self.cls, self.x, self.y, self.yaw = oid, cls, x, y, yaw
        self.l, self.w, self.h = dims
        self.speed, self.acc, self.acc_t, self.vy_cross = speed, 0.0, 0.0, vy_cross

    @property
    def vel(self):
        return np.array([self.speed * np.cos(self.yaw), self.speed * np.sin(self.yaw) + self.vy_cross])


def _dims(cls, rng):
    if cls == "car":
        if rng.random() < 0.1:
            return (rng.normal(5.3, 0.3), rng.normal(2.0, 0.08), rng.normal(2.0, 0.15))
        return (rng.normal(4.4, 0.35), rng.normal(1.85, 0.08), rng.normal(1.55, 0.1))
    if cls == "pedestrian":
        return (rng.normal(0.65, 0.08), rng.normal(0.6, 0.06), rng.normal(1.73, 0.09))
    return (rng.normal(1.75, 0.08), rng.normal(0.6, 0.05), rng.normal(1.7, 0.07))


class Scene:
    def __init__(self, cfg, scene_id, rng):
        self.cfg, self.rng, self.id = cfg, rng, scene_id
        sim = cfg["simulation"]
        conds, probs = zip(*sim["condition_probs"].items())
        self.condition = rng.choice(conds, p=probs)
        self.dt = sim["dt"]
        self.ego_x, self.ego_y, self.ego_yaw = 0.0, 0.0, 0.0
        self.ego_speed = rng.uniform(8.0, 14.0)
        self.objs = []
        self._next_id = scene_id * 1000
        self._spawn()

    def _add(self, cls, x, y, yaw, speed, vy_cross=0.0):
        self.objs.append(Obj(self._next_id, cls, x, y, yaw, _dims(cls, self.rng), speed, vy_cross))
        self._next_id += 1

    def _lane(self, cls, y, yaw, x0, x1, gap, speed_fn):
        x = x0 + self.rng.uniform(0, gap[1])
        while x < x1:
            self._add(cls, x, y + self.rng.normal(0, 0.15), yaw, speed_fn())
            x += self.rng.uniform(*gap)

    def _spawn(self):
        r, v = self.rng, self.ego_speed
        self._lane("car", 0.0, 0.0, 15, 220, (25, 60), lambda: v * r.uniform(0.6, 1.15))
        self._lane("car", 0.0, 0.0, -45, -12, (20, 40), lambda: v * r.uniform(0.95, 1.1))
        self._lane("car", 3.5, 0.0, -40, 220, (18, 45), lambda: r.uniform(6, 18))
        self._lane("car", -3.5, np.pi, 0, 260, (25, 60), lambda: r.uniform(8, 16))
        self._lane("car", -7.0, np.pi, 0, 260, (30, 70), lambda: r.uniform(8, 16))
        for y in (9.5, -10.5):
            self._lane("car", y, r.choice([0.0, np.pi]), -20, 220, (6, 30), lambda: 0.0)
        self._lane("cyclist", 6.5, 0.0, -10, 200, (30, 90), lambda: r.uniform(3, 7))
        for y in (12.5, -13.5):
            for yaw in (0.0, np.pi):
                self._lane("pedestrian", y + r.uniform(-0.6, 0.6), yaw, -15, 200, (15, 50),
                           lambda: r.uniform(0.8, 1.6))
        for _ in range(r.integers(1, 4)):  # crossing pedestrians
            side = r.choice([-1, 1])
            self._add("pedestrian", r.uniform(20, 110), side * 12.0, -side * np.pi / 2,
                      r.uniform(1.0, 1.6))

    def step(self):
        r, dt = self.rng, self.dt
        for o in self.objs:
            if o.cls != "pedestrian" and o.speed > 0.1:
                if o.acc_t <= 0 and r.random() < 0.03:       # braking / accelerating episodes
                    o.acc, o.acc_t = r.uniform(-3.5, 2.0), r.uniform(1.0, 3.0)
                a = o.acc if o.acc_t > 0 else r.normal(0, 0.3)
                o.acc_t -= dt
                o.speed = max(0.0, o.speed + a * dt)
            v = o.vel
            o.x += v[0] * dt
            o.y += v[1] * dt
        self.ego_x += self.ego_speed * dt

    # -------------------------------------------------- ground truth in base_link
    def gt_base(self):
        c, s = np.cos(-self.ego_yaw), np.sin(-self.ego_yaw)
        out = []
        for o in self.objs:
            dx, dy = o.x - self.ego_x, o.y - self.ego_y
            if not (-40 < dx < 160 and abs(dy) < 40):
                continue
            v = o.vel
            out.append(dict(id=o.id, cls=o.cls, x=c * dx - s * dy, y=s * dx + c * dy, z=o.h / 2,
                            l=o.l, w=o.w, h=o.h, yaw=wrap_angle(o.yaw - self.ego_yaw),
                            vx=c * v[0] - s * v[1], vy=s * v[0] + c * v[1]))
        return out


# ------------------------------------------------------------------ occlusion
def occlusion_fraction(gt, origin, n_samples=15):
    """Fraction of each box's angular extent (seen from origin) hidden by nearer boxes."""
    M = len(gt)
    if M == 0:
        return np.zeros(0)
    centers, lo, hi, dist = np.zeros(M), np.zeros(M), np.zeros(M), np.zeros(M)
    for i, g in enumerate(gt):
        C = box_corners_bev(g["x"], g["y"], g["l"], g["w"], g["yaw"]) - origin[:2]
        ac = np.arctan2(g["y"] - origin[1], g["x"] - origin[0])
        a = wrap_angle(np.arctan2(C[:, 1], C[:, 0]) - ac)
        centers[i], lo[i], hi[i] = ac, a.min(), a.max()
        dist[i] = np.hypot(g["x"] - origin[0], g["y"] - origin[1])
    occ = np.zeros(M)
    for i in range(M):
        th = centers[i] + np.linspace(lo[i], hi[i], n_samples)
        covered = np.zeros(n_samples, bool)
        for j in np.where(dist < dist[i] - 0.5)[0]:
            rel = wrap_angle(th - centers[j])
            covered |= (rel >= lo[j]) & (rel <= hi[j])
        occ[i] = covered.mean()
    return occ


# ------------------------------------------------------------------ sensors
class SensorSuite:
    def __init__(self, cfg):
        self.cfg = cfg
        s = cfg["sensors"]
        self.T = {k: extrinsic_T(s[k]["extrinsic"]) for k in ("camera", "lidar", "radar")}
        L = s["lidar"]
        el = np.deg2rad(np.linspace(L["elev_min_deg"], L["elev_max_deg"], L["n_beams"]))
        az = np.deg2rad(np.arange(-180, 180, L["azimuth_res_deg"]))
        E, A = np.meshgrid(el, az, indexing="ij")
        self.lidar_dirs = np.column_stack([(np.cos(E) * np.cos(A)).ravel(),
                                           (np.cos(E) * np.sin(A)).ravel(), np.sin(E).ravel()])
        self.K = intrinsics(s["camera"])

    # ---------------------------------------------------------------- LiDAR
    def lidar(self, gt, condition, rng):
        L = self.cfg["sensors"]["lidar"]
        o = self.T["lidar"][:3, 3]
        D = self.lidar_dirs
        t_best = np.full(len(D), np.inf)
        lab = np.full(len(D), -1)
        tg = np.where(D[:, 2] < 0, -o[2] / np.minimum(D[:, 2], -1e-9), np.inf)
        t_best, lab = np.where(tg < t_best, tg, t_best), lab
        boxes = [g for g in gt if np.hypot(g["x"] - o[0], g["y"] - o[1]) < L["max_range"] + 5]
        if boxes:
            yaw = np.array([g["yaw"] for g in boxes])
            ctr = np.array([[g["x"], g["y"], g["z"]] for g in boxes])
            ext = np.array([[g["l"], g["w"], g["h"]] for g in boxes]) / 2
            c, s = np.cos(-yaw), np.sin(-yaw)
            R = np.zeros((len(boxes), 3, 3))
            R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1
            ol = np.einsum("mij,mj->mi", R, o - ctr)
            dl = np.einsum("mij,nj->mni", R, D)
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-ext[:, None, :] - ol[:, None, :]) / dl
                t2 = (ext[:, None, :] - ol[:, None, :]) / dl
            tmin = np.nanmax(np.minimum(t1, t2), axis=2)
            tmax = np.nanmin(np.maximum(t1, t2), axis=2)
            hit = (tmax >= tmin) & (tmin > 0)
            tb = np.where(hit, tmin, np.inf)
            m = tb.argmin(0)
            tm = tb[m, np.arange(len(D))]
            closer = tm < t_best
            t_best = np.where(closer, tm, t_best)
            ids = np.array([g["id"] for g in boxes])
            lab = np.where(closer, ids[m], -1)
            refl = np.array([REFLECTIVITY[g["cls"]] for g in boxes])[m]
        else:
            refl = np.zeros(len(D))
        max_r = L["max_range"] if condition != "fog" else 45.0
        keep = (t_best < max_r) & (rng.random(len(D)) > (0.05 if condition != "fog" else 0.3))
        t = t_best[keep] + rng.normal(0, L["range_noise"], keep.sum())
        P = o + D[keep] * t[:, None]
        lab = lab[keep]
        inten = np.where(lab >= 0, np.clip(refl[keep] + rng.normal(0, 0.1, keep.sum()), 0.06, 1),
                         np.clip(rng.normal(0.08, 0.03, keep.sum()), 0.0, 0.2))
        if condition == "fog":  # backscatter from droplets
            n = rng.poisson(300)
            r = rng.uniform(1.5, 8.0, n)
            a = rng.uniform(-np.pi, np.pi, n)
            e = np.deg2rad(rng.uniform(-10, 10, n))
            Pf = o + np.column_stack([r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), r * np.sin(e)])
            P = np.vstack([P, Pf])
            inten = np.concatenate([inten, np.clip(rng.normal(0.02, 0.01, n), 0, 0.05)])
            lab = np.concatenate([lab, np.full(n, -2)])
        P_lidar = transform_points(inv_T(self.T["lidar"]), P)
        return np.column_stack([P_lidar, inten]).astype(np.float32), lab

    # ---------------------------------------------------------------- Radar
    def radar(self, gt, ego_vel, rng, occl):
        Rc = self.cfg["sensors"]["radar"]
        o = self.T["radar"][:3, 3]
        half_fov = np.deg2rad(Rc["fov_deg"] / 2)
        pts, labels = [], []
        for g, oc in zip(gt, occl):
            d = np.array([g["x"], g["y"]]) - o[:2]
            r = np.hypot(*d)
            if r < 1 or r > Rc["max_range"] or abs(np.arctan2(d[1], d[0])) > half_fov:
                continue
            lam = RADAR_PTS[g["cls"]] * np.clip(25 / r, 0.4, 1.5) * (1 - 0.7 * oc)
            n = rng.poisson(lam)
            if n == 0:
                continue
            per = _perimeter(g, 40)
            dd = np.hypot(per[:, 0] - o[0], per[:, 1] - o[1])
            near = per[dd <= np.quantile(dd, 0.4)]
            sel = near[rng.integers(0, len(near), n)]
            z = rng.uniform(0.3, g["h"], n)
            P = np.column_stack([sel, z])
            v = np.array([g["vx"], g["vy"], 0.0])
            for p in P:
                pts.append(self._radar_point(p, v, ego_vel, RCS_DBSM[g["cls"]], rng))
                labels.append(g["id"])
        n_cl = rng.poisson(Rc["clutter_rate"])
        for _ in range(n_cl):
            r, a = rng.uniform(3, 100), rng.uniform(-half_fov, half_fov)
            p = o + np.array([r * np.cos(a), r * np.sin(a), rng.uniform(-0.4, 0.6)])
            pts.append(self._radar_point(p, np.zeros(3), ego_vel, -5.0, rng))
            labels.append(-1)
        for _ in range(rng.poisson(0.5)):  # multipath ghosts with arbitrary Doppler
            r, a = rng.uniform(5, 80), rng.uniform(-half_fov, half_fov)
            p = o + np.array([r * np.cos(a), r * np.sin(a), rng.uniform(0, 1.5)])
            q = self._radar_point(p, np.zeros(3), ego_vel, 0.0, rng)
            q[3] = rng.uniform(-15, 15)
            pts.append(q)
            labels.append(-3)
        P = np.array(pts, dtype=np.float32).reshape(-1, 6)
        return P, np.array(labels)

    def _radar_point(self, p_base, v_obj, ego_vel, rcs_mean, rng):
        Rc = self.cfg["sensors"]["radar"]
        q = transform_points(inv_T(self.T["radar"]), p_base[None])[0]
        r = np.linalg.norm(q)
        az, el = np.arctan2(q[1], q[0]), np.arcsin(q[2] / r)
        u = q / r
        v_rel = self.T["radar"][:3, :3].T @ (v_obj - np.array([ego_vel[0], ego_vel[1], 0.0]))
        vr = u @ v_rel + rng.normal(0, Rc["velocity_noise"])
        r += rng.normal(0, Rc["range_noise"])
        az += np.deg2rad(rng.normal(0, Rc["azimuth_noise_deg"]))
        el += np.deg2rad(rng.normal(0, Rc["elevation_noise_deg"]))
        rcs = rcs_mean + rng.normal(0, 3.0)
        snr = rcs - 40 * np.log10(max(r, 1)) + 75 + rng.normal(0, 2)
        return np.array([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el), vr, rcs, snr])

    # ---------------------------------------------------------------- Camera
    def camera(self, gt, condition, rng, occl):
        C = self.cfg["sensors"]["camera"]
        W, Hh = C["width"], C["height"]
        pitch_err = np.deg2rad(rng.normal(0, self.cfg["simulation"]["camera_pitch_jitter_deg"]))
        T_true = T_base_optical(self.T["camera"], pitch_err)
        noise_k = {"clear": 1.0, "night": 1.5, "fog": 1.3}[condition]
        dets = []
        for g, oc in zip(gt, occl):
            P = box_corners_3d(g["x"], g["y"], g["z"], g["l"], g["w"], g["h"], g["yaw"])
            uv, z = project(self.K, T_true, P)
            if (z < 0.5).any():
                continue
            u1, v1 = uv.min(0)
            u2, v2 = uv.max(0)
            area = (u2 - u1) * (v2 - v1)
            cu1, cv1, cu2, cv2 = max(u1, 0), max(v1, 0), min(u2, W), min(v2, Hh)
            if cu2 <= cu1 or cv2 <= cv1 or (cu2 - cu1) * (cv2 - cv1) < 0.3 * area:
                continue
            hpx = v2 - v1
            rng_m = np.hypot(g["x"], g["y"])
            p = 1 / (1 + np.exp(-(hpx - 18) / 5)) * (1 - oc ** 2) * 0.97
            if condition == "night":
                p *= 0.8 * np.exp(-max(0.0, rng_m - 30) / 60)
            elif condition == "fog":
                p *= np.exp(-rng_m / 45)
            if rng.random() > p:
                continue
            sw, sh = u2 - u1, v2 - v1
            n = lambda s: rng.normal(0, (0.04 * s + 1.0) * noise_k)
            box = np.array([u1 + n(sw), v1 + n(sh), u2 + n(sw), v2 + n(sh)])
            box[[0, 2]] = np.clip(box[[0, 2]], 0, W)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, Hh)
            cls = g["cls"]
            if cls != "car" and rng.random() < 0.06:
                cls = "cyclist" if cls == "pedestrian" else "pedestrian"
            score = float(np.clip(0.35 + 0.6 * p + rng.normal(0, 0.08), 0.05, 0.99))
            dets.append(dict(box=box, cls=cls, score=score, gt_id=g["id"]))
        lam_fp = 0.4 if condition == "clear" else 1.0
        for _ in range(rng.poisson(lam_fp)):
            w = rng.uniform(30, 200)
            h = w * rng.uniform(0.6, 1.5)
            u = rng.uniform(0, W - w)
            vb = rng.uniform(C["cy"] + 10, Hh)
            dets.append(dict(box=np.array([u, vb - h, u + w, vb]), cls=str(rng.choice(self.cfg["classes"])),
                             score=float(rng.uniform(0.1, 0.55)), gt_id=-1))
        return dets, pitch_err


def _perimeter(g, n):
    C = box_corners_bev(g["x"], g["y"], g["l"], g["w"], g["yaw"])
    t = np.linspace(0, 4, n, endpoint=False)
    i = t.astype(int)
    f = (t - i)[:, None]
    return C[i] * (1 - f) + C[(i + 1) % 4] * f


def generate_dataset(cfg, n_scenes=None, frames=None, seed=None):
    """Yields frame dicts: timestamps, raw sensor messages (in sensor frames) and GT."""
    sim = cfg["simulation"]
    n_scenes = n_scenes or sim["n_scenes"]
    frames = frames or sim["frames_per_scene"]
    rng = np.random.default_rng(sim["seed"] if seed is None else seed)
    suite = SensorSuite(cfg)
    ev = cfg["evaluation"]
    for sid in range(n_scenes):
        scene = Scene(cfg, sid, rng)
        for k in range(frames):
            t = k * scene.dt
            gt = scene.gt_base()
            ego_vel = np.array([scene.ego_speed, 0.0])
            occ_l = occlusion_fraction(gt, suite.T["lidar"][:3, 3])
            occ_r = occlusion_fraction(gt, suite.T["radar"][:3, 3])
            occ_c = occlusion_fraction(gt, suite.T["camera"][:3, 3])
            lidar_pts, lidar_lab = suite.lidar(gt, scene.condition, rng)
            radar_pts, radar_lab = suite.radar(gt, ego_vel, rng, occ_r)
            cam_dets, pitch_err = suite.camera(gt, scene.condition, rng, occ_c)
            for g, oc in zip(gt, occ_l):
                rr = np.hypot(g["x"], g["y"])
                az = np.degrees(np.arctan2(g["y"], g["x"]))
                g["occlusion"] = float(oc)
                g["range"] = float(rr)
                g["speed"] = float(np.hypot(g["vx"], g["vy"]))
                g["rel_speed"] = float(np.hypot(g["vx"] - ego_vel[0], g["vy"] - ego_vel[1]))
                g["n_lidar"] = int((lidar_lab == g["id"]).sum())
                g["n_radar"] = int((radar_lab == g["id"]).sum())
                g["condition"] = scene.condition
                g["eval"] = bool(in_eval_region(g["x"], g["y"], ev) and oc <= ev["max_occlusion"])
            radar_msg = None if rng.random() < 0.01 else dict(t=t + rng.normal(0, 0.003), points=radar_pts)
            yield dict(scene=sid, frame=k, t=t, condition=scene.condition,
                       ego=dict(x=scene.ego_x, y=scene.ego_y, yaw=scene.ego_yaw, vx=ego_vel[0], vy=ego_vel[1]),
                       gt=gt,
                       lidar=dict(t=t + rng.normal(0, 0.002), points=lidar_pts, labels=lidar_lab),
                       radar=radar_msg, radar_labels=radar_lab,
                       camera=dict(t=round((t + rng.normal(0, 0.003)) * 30) / 30, dets=cam_dets,
                                   pitch_err=pitch_err))
            scene.step()


def in_eval_region(x, y, ev):
    r = np.hypot(x, y)
    return (x > 0.5) & (r <= ev["max_range"]) & (np.abs(np.degrees(np.arctan2(y, x))) <= ev["fov_deg"] / 2)
