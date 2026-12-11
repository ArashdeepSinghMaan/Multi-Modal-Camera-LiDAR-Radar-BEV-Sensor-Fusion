# Results: Camera–LiDAR–Radar BEV Fusion

**Test split:** 40 synthetic scenes × 60 frames at 10 Hz (2,400 frames, 33,241 evaluated GT boxes), held-out seed 7. The split has 22 clear, 10 night and 8 fog scenes. Tuning used a separate dev seed (101).
**Evaluation region:** the 0.5–80 m forward sector within ±30° (the camera's horizontal FOV is 64°), with boxes ≤95 % occluded. Predictions are filtered to the same region.
**Detection metric:** nuScenes-style centre-distance matching (0.5/1/2/4 m), with 101-point interpolated AP averaged over car, pedestrian and cyclist. P/R and TP errors use a 2 m match with score ≥ 0.3. Orientation error is taken modulo π.
**Tracking metric:** class-agnostic matching with a 2 m gate. HOTA uses BEV-distance similarity, s = max(0, 1 − d/2 m).

> **Read this first.** All numbers come from a simulator, not a real dataset, because no dataset could be downloaded in the build environment. The **relative** effects between sensor combinations are the meaningful result. Absolute values depend on the simulator's noise models. Re-run on nuScenes or View-of-Delft before quoting them in a portfolio.

## Headline findings

1. **Full fusion is best overall.** C+L+R reaches **0.581 mAP** (LiDAR alone 0.427, C+L 0.513, L+R 0.454), **HOTA 0.558** and **MOTA 0.565**, the best of all 7 combinations.
2. **Radar's main contribution is motion, as hypothesised.** Adding radar to C+L:
   - cuts tracker velocity error from 1.39 to **0.74 m/s** (−47 %);
   - cuts velocity error on newly born tracks (age ≤ 3 frames) from 4.42 to **1.78 m/s**, because radar gives velocity in the first frame where LiDAR/camera need several frames to differentiate;
   - cuts 1 s motion-prediction error (FDE) from 1.71 to **1.11 m**.
3. **Radar also fills range and visibility gaps.** Recall beyond 50 m rises from 0.38 to **0.63**, recall at night/in fog from 0.58 to **0.74**, and recall under partial occlusion from 0.37 to **0.55**.
4. **Camera mainly contributes semantics, not geometry.** Adding the camera to L+R raises cyclist AP from 0.26 to **0.52** and pedestrian AP from 0.41 to **0.49**. Its BEV localisation is poor on its own (0.95 m centre error, 0.12 mAP), because ground-plane depth error grows with r² and is amplified by unmodelled pitch jitter.
5. **The camera has a cost.** Its false positives and noisy depth slightly worsen some L+R numbers:
   - velocity error on new tracks: 1.48 → 1.78 m/s;
   - ID switches: 1,114 → 1,231;
   - low-visibility recall: 0.75 → 0.74.
6. **LiDAR is the geometric backbone.** It has the best centre error (0.31 m), BEV IoU (0.78) and 3D IoU (0.70). But the simulated 32-beam sensor gets sparse beyond 50 m (recall 0.29) and is hurt by fog (45 m range cap).
7. **Runtime misses the target.** Full fusion takes **54 ms/frame (18 FPS)** on 2 CPU cores in Python, short of the <50 ms / >20 FPS target. Python Gaussian splatting for the camera BEV takes 25 ms of that. This timing excludes the YOLO CNN itself (detections are simulated) and was not measured on a Jetson.

## Figures (in `results/`)
- `fig_ablation.png`: mAP, HOTA, IDF1 and velocity error for all 7 combinations.
- `fig_radar_experiment.png`: C+L vs C+L+R recall by condition, plus motion errors.
- `fig_velocity_vs_age.png`: how quickly track velocity converges, with and without radar.
- `fig_bev_example.png`: camera, LiDAR and radar BEV, plus the fused result vs ground truth for one frame.
- `fig_camera_lidar_projection.png`: calibration check, with LiDAR projected into the image.

## Tables
| Sensors | mAP | AP@0.5m | AP@1m | AP@2m | AP@4m | Precision | Recall | Center err (m) | Range err (m) | Orient. err (rad) | BEV IoU | 3D IoU | Det. vel. err (m/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C | 0.122 | 0.014 | 0.047 | 0.133 | 0.292 | 0.39 | 0.27 | 0.95 | 0.90 | - | 0.46 | 0.43 | - |
| L | 0.427 | 0.393 | 0.410 | 0.448 | 0.459 | 0.78 | 0.61 | 0.31 | 0.21 | 0.24 | 0.78 | 0.70 | - |
| R | 0.305 | 0.111 | 0.293 | 0.404 | 0.410 | 0.77 | 0.62 | 0.79 | 0.43 | 0.17 | 0.46 | 0.44 | 1.14 |
| C+L | 0.513 | 0.409 | 0.510 | 0.550 | 0.582 | 0.73 | 0.66 | 0.32 | 0.24 | 0.27 | 0.74 | 0.66 | - |
| C+R | 0.372 | 0.178 | 0.350 | 0.445 | 0.515 | 0.60 | 0.67 | 0.68 | 0.48 | 0.18 | 0.53 | 0.50 | 1.19 |
| L+R | 0.454 | 0.368 | 0.437 | 0.502 | 0.508 | 0.74 | 0.74 | 0.44 | 0.27 | 0.24 | 0.68 | 0.61 | 1.21 |
| C+L+R | 0.581 | 0.463 | 0.578 | 0.629 | 0.652 | 0.71 | 0.77 | 0.42 | 0.30 | 0.26 | 0.68 | 0.61 | 1.21 |

| Sensors | AP car | AP pedestrian | AP cyclist |
|---|---|---|---|
| C | 0.130 | 0.093 | 0.142 |
| L | 0.624 | 0.421 | 0.237 |
| R | 0.475 | 0.171 | 0.268 |
| C+L | 0.645 | 0.457 | 0.436 |
| C+R | 0.494 | 0.229 | 0.393 |
| L+R | 0.696 | 0.405 | 0.259 |
| C+L+R | 0.724 | 0.493 | 0.524 |

| Sensors | HOTA | DetA | AssA | MOTA | MOTP (m) | IDF1 | ID sw. | Frag. | Vel. err (m/s) | Vel. err new tracks | FDE@1s (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C | 0.152 | 0.105 | 0.223 | 0.008 | 0.93 | 0.284 | 930 | 1944 | 4.38 | 7.78 | 4.79 |
| L | 0.479 | 0.411 | 0.562 | 0.431 | 0.32 | 0.591 | 725 | 759 | 1.22 | 3.50 | 1.57 |
| R | 0.382 | 0.325 | 0.477 | 0.463 | 0.72 | 0.604 | 1169 | 2286 | 0.81 | 1.33 | 1.38 |
| C+L | 0.525 | 0.465 | 0.597 | 0.478 | 0.29 | 0.629 | 957 | 1231 | 1.39 | 4.42 | 1.71 |
| C+R | 0.439 | 0.383 | 0.530 | 0.438 | 0.59 | 0.612 | 1710 | 2466 | 1.06 | 2.31 | 1.57 |
| L+R | 0.532 | 0.476 | 0.605 | 0.543 | 0.42 | 0.680 | 1114 | 1641 | 0.66 | 1.48 | 1.03 |
| C+L+R | 0.558 | 0.508 | 0.626 | 0.565 | 0.38 | 0.682 | 1231 | 1781 | 0.74 | 1.78 | 1.11 |

| Subset | GT boxes | Recall C | Recall L | Recall R | Recall C+L | Recall C+R | Recall L+R | Recall C+L+R |
|---|---|---|---|---|---|---|---|---|
| all | 33241 | 0.28 | 0.63 | 0.64 | 0.68 | 0.70 | 0.78 | 0.79 |
| moving (>1 m/s) | 20786 | 0.31 | 0.64 | 0.69 | 0.69 | 0.73 | 0.80 | 0.82 |
| long range (>50 m) | 12862 | 0.09 | 0.29 | 0.53 | 0.38 | 0.54 | 0.60 | 0.63 |
| low visibility (night/fog) | 14409 | 0.21 | 0.57 | 0.64 | 0.58 | 0.66 | 0.75 | 0.74 |
| partial occlusion (30-95%) | 9808 | 0.14 | 0.36 | 0.45 | 0.37 | 0.49 | 0.54 | 0.55 |
| high relative velocity (>10 m/s) | 17130 | 0.27 | 0.60 | 0.60 | 0.66 | 0.67 | 0.75 | 0.78 |

| Sensors | Sensor stages (ms) | Fusion (ms) | Tracking (ms) | End-to-end (ms) | FPS |
|---|---|---|---|---|---|
| C | 25.5 | 0.26 | 1.08 | 26.9 | 37 |
| L | 15.4 | 0.39 | 1.85 | 17.7 | 57 |
| R | 5.0 | 0.46 | 2.30 | 7.8 | 128 |
| C+L | 41.0 | 1.65 | 2.57 | 45.2 | 22 |
| C+R | 30.5 | 1.34 | 3.44 | 35.3 | 28 |
| L+R | 20.5 | 2.12 | 4.18 | 26.8 | 37 |
| C+L+R | 46.0 | 3.48 | 4.64 | 54.1 | 18 |

Timing: mean per-frame CPU time on 2 cores, sequential, Python. The camera stage is homography lifting plus BEV feature rendering only; no CNN.

## Known weaknesses / next steps
- **ID switches and fragmentation are high** (≈1.1k switches over 33k GT boxes for C+L+R). The likely causes are greedy single-hypothesis association in dense parked-car rows and the 3-frame deletion age. Next steps: a two-stage association (high- then low-score detections, as in ByteTrack) and class-aware gating.
- **Camera depth.** Fusing ground-plane depth with a size-prior depth (z = f·H/h_px) would shrink camera covariance at range. A learned depth (LSS/BEVDet-style) is the proper fix.
- **Phase 4 (neural BEV detector, intermediate fusion) is not done.** The 12-channel F_BEV tensor it would consume is produced by `bev.fused_tensor`. A CenterPoint-style head needs a GPU.
- **Phase 6 (TensorRT, Jetson Orin) is not done.** Profiling here is CPU-only.
- **ROS 2 nodes are written but untested** (no ROS 2 in the build environment).
- **Sync statistics:** 1 % of radar messages are dropped by design, and the pipeline then fuses the remaining sensors. The per-run pairing counter had a bug (it reset each scene); this is fixed in code and will be correct on the next run.
