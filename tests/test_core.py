import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bevfusion import load_config
from bevfusion.geometry import (extrinsic_T, intrinsics, T_base_optical, ground_homography, image_to_ground,
                                project, bev_iou, iou_3d, relative_T, transform_points)
from bevfusion.bev import BEVGrid, radar_to_base
from bevfusion.tracker import MultiObjectTracker
from bevfusion.metrics import hota, clear_mot, idf1

cfg = load_config()


def test_homography_roundtrip():
    K = intrinsics(cfg["sensors"]["camera"])
    T = T_base_optical(extrinsic_T(cfg["sensors"]["camera"]["extrinsic"]))
    H = ground_homography(K, T)
    pts = np.array([[10.0, 2.0], [35.0, -4.0], [70.0, 6.0]])
    uv, z = project(K, T, np.column_stack([pts, np.zeros(3)]))
    assert np.all(z > 0)
    back = image_to_ground(np.linalg.inv(H), uv)
    assert np.allclose(back, pts, atol=1e-6)


def test_pairwise_calibration_consistent():
    Tc = extrinsic_T(cfg["sensors"]["camera"]["extrinsic"])
    Tl = extrinsic_T(cfg["sensors"]["lidar"]["extrinsic"])
    Tr = extrinsic_T(cfg["sensors"]["radar"]["extrinsic"])
    P = np.random.default_rng(0).normal(size=(5, 3)) * 10
    via = transform_points(relative_T(Tl, Tr), transform_points(relative_T(Tc, Tl), P))
    assert np.allclose(via, transform_points(relative_T(Tc, Tr), P))


def test_iou():
    a = (0, 0, 4, 2, 0.0)
    assert abs(bev_iou(a, a) - 1) < 1e-9
    assert abs(bev_iou(a, (2, 0, 4, 2, 0.0)) - 1 / 3) < 1e-9
    assert abs(bev_iou(a, (0, 0, 4, 2, np.pi)) - 1) < 1e-9
    assert abs(iou_3d((0, 0, 1, 4, 2, 2, 0), (0, 0, 2, 4, 2, 2, 0)) - 1 / 3) < 1e-9


def test_grid_mapping():
    g = BEVGrid(cfg["bev"])
    assert (g.nx, g.ny) == (450, 300)
    ix, iy, v = g.to_cells(np.array([[-10.0, -30.0], [79.99, 29.99], [80.0, 0.0]]))
    assert list(v) == [True, True, False] and ix[0] == 0 and iy[1] == 299


def test_radar_ego_motion_compensation():
    # static target straight ahead, ego driving 10 m/s: measured v_r = -10 -> compensated 0
    pts = np.array([[20.0, 0.0, 0.0, -10.0, 5.0, 20.0]])
    R = radar_to_base(pts, [10.0, 0.0], cfg)
    assert abs(R[0, 3]) < 1e-9


def test_tracker_converges_on_constant_velocity():
    trk = MultiObjectTracker(cfg)
    for k in range(30):
        t = 0.1 * k
        d = dict(x=5 + 8 * t, y=2 - 1 * t, z=0.8, l=4.4, w=1.9, h=1.6, yaw=0.0, yaw_valid=True, cls="car",
                 score=0.9, cov=np.eye(2) * 0.04, vel=None, vel_cov=None)
        out = trk.step([d], t)
    assert len(out) == 1
    assert np.allclose(out[0]["vel"], [8, -1], atol=0.3)


def test_perfect_tracking_scores_one():
    seq = [dict(gt=[dict(id=1, x=float(k), y=0.0), dict(id=2, x=float(k), y=5.0)],
                tracks=[dict(track_id=7, x=float(k), y=0.0), dict(track_id=9, x=float(k), y=5.0)])
           for k in range(10)]
    h = hota(seq)
    c, _ = clear_mot(seq, 2.0)
    assert abs(h["HOTA"] - 1) < 1e-9 and abs(c["MOTA"] - 1) < 1e-9 and abs(idf1(seq, 2.0) - 1) < 1e-9


def test_id_switch_counted():
    seq = [dict(gt=[dict(id=1, x=0.0, y=0.0)], tracks=[dict(track_id=(7 if k < 5 else 8), x=0.0, y=0.0)])
           for k in range(10)]
    c, _ = clear_mot(seq, 2.0)
    assert c["id_switches"] == 1
    assert hota(seq)["AssA"] < 1
