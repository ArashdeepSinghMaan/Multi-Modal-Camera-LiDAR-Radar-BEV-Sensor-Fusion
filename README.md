# Multi-Modal Camera–LiDAR–Radar BEV Sensor Fusion

A perception stack that brings camera, LiDAR and 4D radar measurements into one Bird's-Eye-View
(BEV) frame, fuses them, detects 3D objects and tracks them over time. It also runs the full
single/dual/triple-sensor ablation from the project spec.

```
camera 2D boxes ──► ground-plane homography (p_BEV = H⁻¹ p_img) ──► camera BEV ─┐
LiDAR points ─────► extrinsics ─► BEV grid (height/intensity/density) ─► L-shape boxes ─┤
radar points ─────► extrinsics ─► ego-motion-compensated Doppler ─► DBSCAN + LS velocity ─┤
                                                                                         ▼
                        late fusion (Mahalanobis gating + Hungarian, information-weighted)
                                                                                         ▼
               CA Kalman tracker in odom  x=[x,y,vx,vy,ax,ay]  (radar velocity as measurement)
```

## What is implemented

| Spec section | Where | Status |
|---|---|---|
| BEV grid (−10…80 m × −30…30 m, 0.2 m) | `config/default.yaml`, `bevfusion/bev.py` | done (450 × 300 cells) |
| TF tree / extrinsics, P_B = R P_A + t, pairwise calibration | `bevfusion/geometry.py` | done; sensors publish in their own frames |
| Camera → BEV via homography (Z = 0) with range-dependent depth covariance | `bev.py: CameraBEVProjector` | done |
| LiDAR → BEV channels (height, intensity, density, ground, obstacle) | `bev.py: lidar_bev` | done |
| Radar → BEV channels (occupancy, ego-compensated v_r, RCS, density) | `bev.py: radar_bev` | done |
| Multi-modal tensor F_BEV = [F_cam, F_lidar, F_radar] (12 × 450 × 300) | `bev.py: fused_tensor` | done (input for intermediate fusion) |
| Per-sensor detectors | `bevfusion/detectors.py` | LiDAR: connected components + L-shape fit; Radar: DBSCAN on (x, y, v) + least-squares 2D velocity; Camera: lifted 2D boxes |
| Late fusion | `bevfusion/fusion.py` | done |
| Tracking (predict → associate → Kalman update → track management) | `bevfusion/tracker.py` | done |
| Motion prediction (1 s) | `tracker.py: predict_future` | constant-acceleration extrapolation, scored by FDE |
| Synchronisation | `pipeline.py: TemporalSynchronizer` | explicit temporal buffer (30 ms tolerance); ROS uses `message_filters` |
| Metrics: AP/mAP, precision, recall, BEV & 3D IoU, centre/range/orientation/velocity error, MOTA, MOTP, IDF1, HOTA, ID switches, fragmentation | `bevfusion/metrics.py` | done |
| Ablation (7 sensor combinations) + radar experiment by condition | `scripts/run_experiments.py` | done |
| ROS 2 nodes + launch | `ros2/` | written, **not executed** (no ROS 2 in the build environment) |
| Neural BEV detector / intermediate fusion network | – | not done (no GPU); the F_BEV tensor it would consume is produced |
| TensorRT / Jetson Orin | – | not done; CPU timings only |

## Data

No public multimodal dataset could be downloaded in the build environment. `bevfusion/simulator.py`
therefore generates a synthetic urban road with ground truth. It is not a toy: the LiDAR is
ray-cast, so occlusion and sparsity are physical. The radar has realistic angular noise, Doppler
relative to a moving ego, RCS, clutter and ghosts. The camera boxes come from projecting the true
3D boxes through a camera with unmodelled pitch jitter. There are clear, night and fog conditions.
The detectors and fusion are dataset-agnostic, and swapping in nuScenes / View-of-Delft means
writing a loader that emits the same frame dict.

Tuning was done on a separate dev seed (101). The reported results use the held-out seed in the config (7).

## Run

```bash
pip install numpy scipy scikit-learn matplotlib pyyaml pytest
python -m pytest -q tests                 # 8 unit tests (homography, calibration chain, IoU, ego-motion, KF, metrics)
python scripts/run_experiments.py         # ~12 min on 2 CPU cores -> results/metrics.json
python scripts/make_figures.py            # figures + results/tables.md
```

ROS 2 (Humble): copy `ros2/` into a colcon workspace, put `bevfusion/` on the PYTHONPATH,
`colcon build`, then `ros2 launch bev_fusion_ros bev_fusion.launch.py`. The camera node expects
2D detections on `/camera/detections_2d` (for example from a YOLO node).

See `RESULTS.md` for the results.
