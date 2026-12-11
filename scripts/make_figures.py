#!/usr/bin/env python3
"""Figures + markdown tables from results/metrics.json and results/examples.pkl."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bevfusion import load_config  # noqa: E402
from bevfusion.geometry import box_corners_bev, box_corners_3d, project, intrinsics, T_base_optical, extrinsic_T  # noqa
from bevfusion.fusion import late_fusion  # noqa: E402
from bevfusion.bev import BEVGrid  # noqa: E402

S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
ORDER = ["C", "L", "R", "C+L", "C+R", "L+R", "C+L+R"]


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def ablation(res, out):
    metrics = [("detection", "mAP", "mAP (higher better)"), ("tracking", "HOTA", "HOTA (higher better)"),
               ("tracking", "IDF1", "IDF1 (higher better)"), ("tracking", "velocity_error", "Track velocity error, m/s (lower better)")]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (grp, k, title) in zip(axs, metrics):
        v = [res["combos"][c][grp][k] for c in ORDER]
        cols = [S[0] if c != "C+L+R" else "#1757ac" for c in ORDER]
        b = ax.bar(ORDER, v, color=cols, width=0.62)
        for r, x in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{x:.2f}", ha="center", va="bottom",
                    fontsize=8.5, color=TXT)
        ax.set_title(title, loc="left", color=TXT)
        _grid(ax)
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("Sensor ablation (C = camera, L = LiDAR, R = radar) - held-out synthetic test split",
                 x=0.01, ha="left", color=TXT2, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_ablation.png")
    plt.close(fig)


def radar_experiment(res, out):
    a, b = res["combos"]["C+L"], res["combos"]["C+L+R"]
    subs = list(a["subsets"].keys())
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    x = np.arange(len(subs))
    ra = [a["subsets"][s]["recall"] for s in subs]
    rb = [b["subsets"][s]["recall"] for s in subs]
    ax.bar(x - 0.2, ra, 0.38, color=S[0], label="Camera + LiDAR")
    ax.bar(x + 0.2, rb, 0.38, color=S[1], label="Camera + LiDAR + Radar")
    for i in range(len(subs)):
        ax.text(x[i] - 0.2, ra[i], f"{ra[i]:.2f}", ha="center", va="bottom", fontsize=8, color=TXT)
        ax.text(x[i] + 0.2, rb[i], f"{rb[i]:.2f}", ha="center", va="bottom", fontsize=8, color=TXT)
    ax.set_xticks(x, [s.replace(" (", "\n(") for s in subs], fontsize=8.5)
    ax.set_title("Detection recall by condition (2 m, class-agnostic)", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_ylim(0, 1.05)
    _grid(ax)
    ax = axs[1]
    keys = [("velocity_error", "all tracks"), ("velocity_error_new_tracks", "new tracks\n(age <= 3)"),
            ("velocity_error_moving", "moving objects"), ("prediction_FDE_1s", "1 s prediction\nFDE (m)")]
    x = np.arange(len(keys))
    va = [a["tracking"][k] for k, _ in keys]
    vb = [b["tracking"][k] for k, _ in keys]
    ax.bar(x - 0.2, va, 0.38, color=S[0], label="Camera + LiDAR")
    ax.bar(x + 0.2, vb, 0.38, color=S[1], label="Camera + LiDAR + Radar")
    for i in range(len(keys)):
        ax.text(x[i] - 0.2, va[i], f"{va[i]:.2f}", ha="center", va="bottom", fontsize=8, color=TXT)
        ax.text(x[i] + 0.2, vb[i], f"{vb[i]:.2f}", ha="center", va="bottom", fontsize=8, color=TXT)
    ax.set_xticks(x, [l for _, l in keys], fontsize=8.5)
    ax.set_title("Motion estimation error (m/s; FDE in m) - lower is better", loc="left")
    ax.legend(frameon=False, fontsize=9)
    _grid(ax)
    fig.tight_layout()
    fig.savefig(out / "fig_radar_experiment.png")
    plt.close(fig)


def vel_vs_age(res, out):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, c in enumerate(["L", "C+L", "L+R", "C+L+R"]):
        d = res["combos"][c]["tracking"]["velocity_error_by_age"]
        ages = sorted(int(k) for k in d)
        v = [d[str(a)] if str(a) in d else d[a] for a in ages]
        ax.plot(ages, v, color=S[i], lw=2, marker="o", ms=4.5, label=c)
    ax.set_xlabel("Track age (frames at 10 Hz)")
    ax.set_ylabel("Velocity error (m/s)")
    ax.set_title("Tracker velocity error vs. track age", loc="left")
    ax.legend(frameon=False)
    _grid(ax, "both")
    fig.tight_layout()
    fig.savefig(out / "fig_velocity_vs_age.png")
    plt.close(fig)


def bev_example(ex, cfg, out, key):
    e = ex[key]
    F = e["F_bev"]
    g = BEVGrid(cfg["bev"])
    extent = [g.y_max, g.y_min, g.x_min, g.x_max]   # y to the left, x up (driver's view)
    fused = late_fusion(e["dets"], ("camera", "lidar", "radar"), cfg)
    fig, axs = plt.subplots(1, 4, figsize=(17, 6.2))
    titles = ["Camera BEV (semantic, ground-plane)", "LiDAR BEV (non-ground points)", "Radar BEV (ego-compensated v_r)",
              "Late fusion C+L+R vs. ground truth"]
    cam = F[0:3].max(0)
    axs[0].imshow(cam, origin="lower", extent=extent, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    Lb = e["lidar_base"]
    mk = (Lb[:, 2] > 0.3) & (Lb[:, 2] < 3) & (Lb[:, 3] > 0.05)
    sl = axs[1].scatter(Lb[mk, 1], Lb[mk, 0], c=Lb[mk, 2], cmap="Blues", vmin=-0.5, vmax=2.2, s=1.5)
    fig.colorbar(sl, ax=axs[1], fraction=0.04, pad=0.02).set_label("point height (m)", color=TXT2)
    R = e["radar_base"]
    axs[2].set_facecolor("#fafafa")
    sc = axs[2].scatter(R[:, 1], R[:, 0], c=np.clip(R[:, 3], -15, 15), cmap="RdBu_r", vmin=-15, vmax=15, s=26,
                        edgecolors="#555555", linewidths=0.4)
    cb = fig.colorbar(sc, ax=axs[2], fraction=0.04, pad=0.02)
    cb.set_label("v (m/s, + = receding)", color=TXT2)
    L = e["lidar_base"] if "lidar_base" in e else None
    if L is not None:
        m = (L[:, 2] > 0.3) & (L[:, 2] < 3)
        axs[3].scatter(L[m, 1], L[m, 0], s=0.3, c="#c8c8c8")
    for gt in e["gt"]:
        C = box_corners_bev(gt["x"], gt["y"], gt["l"], gt["w"], gt["yaw"])
        for ax in axs:
            ax.add_patch(Polygon(C[:, ::-1], closed=True, fill=False, ec="#333333" if ax is axs[3] else "#e2a400",
                                 lw=1.0))
    srcol = {1: S[3], 2: S[2], 3: S[0]}
    for d in fused:
        if d["score"] < cfg["tracker"]["score_threshold"]:
            continue
        C = box_corners_bev(d["x"], d["y"], d["l"], d["w"], d["yaw"])
        axs[3].add_patch(Polygon(C[:, ::-1], closed=True, fill=False, ec=srcol[len(d["sources"])], lw=1.8))
        if d["vel"] is not None:
            axs[3].arrow(d["y"], d["x"], d["vel"][1] * 0.6, d["vel"][0] * 0.6, color=S[1], width=0.12,
                         head_width=0.9, length_includes_head=True)
    for ax, t in zip(axs, titles):
        ax.set_xlim(g.y_max, g.y_min)
        ax.set_ylim(g.x_min, g.x_max)
        ax.set_aspect("equal")
        ax.set_title(t, loc="left", fontsize=10)
        ax.set_xlabel("y (m, left +)")
        ax.plot([0], [0], marker="^", color=TXT, ms=8)
    axs[0].set_ylabel("x (m, forward)")
    from matplotlib.lines import Line2D
    axs[3].legend(handles=[Line2D([], [], color="#333333", lw=1, label="ground truth"),
                           Line2D([], [], color=S[0], lw=2, label="3 sensors agree"),
                           Line2D([], [], color=S[2], lw=2, label="2 sensors"),
                           Line2D([], [], color=S[3], lw=2, label="1 sensor"),
                           Line2D([], [], color=S[1], lw=2, label="radar velocity (0.6 s)")],
                  loc="lower left", fontsize=8, frameon=True, framealpha=0.9)
    fig.suptitle(f"Scene {key[0]}, frame {key[1]} ({e['condition']}); yellow outlines on panels 1-3 = ground truth",
                 x=0.01, ha="left", color=TXT2)
    fig.tight_layout()
    fig.savefig(out / "fig_bev_example.png")
    plt.close(fig)


def camera_view(ex, cfg, out, key):
    e = ex[key]
    c = cfg["sensors"]["camera"]
    K = intrinsics(c)
    T = T_base_optical(extrinsic_T(c["extrinsic"]))
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set_facecolor("#f4f4f4")
    ax.axhspan(c["cy"], c["height"], color="#e3e3e3")
    L = e["lidar_base"]
    uv, z = project(K, T, L[:, :3])
    m = (z > 1) & (uv[:, 0] >= 0) & (uv[:, 0] < c["width"]) & (uv[:, 1] >= 0) & (uv[:, 1] < c["height"])
    sc = ax.scatter(uv[m, 0], uv[m, 1], c=np.clip(z[m], 0, 60), cmap="viridis_r", s=1.2)
    fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01).set_label("LiDAR depth (m)", color=TXT2)
    for d in e["camera"]["dets"]:
        u1, v1, u2, v2 = d["box"]
        ax.add_patch(plt.Rectangle((u1, v1), u2 - u1, v2 - v1, fill=False, ec=S[1] if d["gt_id"] >= 0 else S[7],
                                   lw=1.6))
        if u2 - u1 > 70:
            ax.text(u1, v1 - 4, f"{d['cls']} {d['score']:.2f}", color=TXT, fontsize=7)
    ax.set_xlim(0, c["width"])
    ax.set_ylim(c["height"], 0)
    ax.set_title("Calibration check: LiDAR points projected into the camera with p = K[R|t]P; "
                 "simulated YOLO boxes (orange = true object, red = false alarm)", loc="left", fontsize=9.5)
    ax.set_xlabel("u (px)")
    ax.set_ylabel("v (px)")
    fig.tight_layout()
    fig.savefig(out / "fig_camera_lidar_projection.png")
    plt.close(fig)


def tables(res, out):
    f = lambda v, n=3: "-" if v is None else f"{v:.{n}f}"
    L = ["| Sensors | mAP | AP@0.5m | AP@1m | AP@2m | AP@4m | Precision | Recall | Center err (m) | Range err (m) | "
         "Orient. err (rad) | BEV IoU | 3D IoU | Det. vel. err (m/s) |",
         "|" + "---|" * 14]
    for c in ORDER:
        d = res["combos"][c]["detection"]
        t = d["AP_by_threshold"]
        L.append(f"| {c} | {f(d['mAP'])} | {f(t['0.5'])} | {f(t['1.0'])} | {f(t['2.0'])} | {f(t['4.0'])} | "
                 f"{f(d['precision'], 2)} | {f(d['recall'], 2)} | {f(d['center_error'], 2)} | {f(d['range_error'], 2)} | "
                 f"{f(d['orientation_error'], 2)} | {f(d['bev_iou'], 2)} | {f(d['iou_3d'], 2)} | {f(d['velocity_error'], 2)} |")
    L += ["", "| Sensors | AP car | AP pedestrian | AP cyclist |", "|---|---|---|---|"]
    for c in ORDER:
        a = res["combos"][c]["detection"]["AP_per_class"]
        L.append(f"| {c} | {f(a['car'])} | {f(a['pedestrian'])} | {f(a['cyclist'])} |")
    L += ["", "| Sensors | HOTA | DetA | AssA | MOTA | MOTP (m) | IDF1 | ID sw. | Frag. | Vel. err (m/s) | "
          "Vel. err new tracks | FDE@1s (m) |", "|" + "---|" * 12]
    for c in ORDER:
        t = res["combos"][c]["tracking"]
        L.append(f"| {c} | {f(t['HOTA'])} | {f(t['DetA'])} | {f(t['AssA'])} | {f(t['MOTA'])} | {f(t['MOTP'], 2)} | "
                 f"{f(t['IDF1'])} | {t['id_switches']} | {t['fragmentations']} | {f(t['velocity_error'], 2)} | "
                 f"{f(t['velocity_error_new_tracks'], 2)} | {f(t['prediction_FDE_1s'], 2)} |")
    subs = list(res["combos"]["C+L"]["subsets"])
    L += ["", "| Subset | GT boxes | " + " | ".join(f"Recall {c}" for c in ORDER) + " |", "|" + "---|" * (len(ORDER) + 2)]
    for s in subs:
        n = res["combos"]["C"]["subsets"][s]["n_gt"]
        L.append(f"| {s} | {n} | " + " | ".join(f(res['combos'][c]['subsets'][s]['recall'], 2) for c in ORDER) + " |")
    L += ["", "| Sensors | Sensor stages (ms) | Fusion (ms) | Tracking (ms) | End-to-end (ms) | FPS |", "|---|---|---|---|---|---|"]
    st = res["sensor_timing_ms"]
    name = {"C": "camera", "L": "lidar", "R": "radar"}
    for c in ORDER:
        t = res["combos"][c]["timing"]
        s = sum(st[name[k]] for k in c.split("+"))
        L.append(f"| {c} | {s:.1f} | {t['fusion_ms']:.2f} | {t['tracking_ms']:.2f} | {t['end_to_end_ms']:.1f} | {t['fps']:.0f} |")
    (out / "tables.md").write_text("\n".join(L) + "\n")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    cfg = load_config()
    res = json.load(open(out / "metrics.json"))
    ablation(res, out)
    radar_experiment(res, out)
    vel_vs_age(res, out)
    tables(res, out)
    ex = pickle.load(open(out / "examples.pkl", "rb"))
    key = next((k for k in sorted(ex) if ex[k]["condition"] == "clear"), sorted(ex)[0])
    bev_example(ex, cfg, out, key)
    camera_view(ex, cfg, out, key)
    print("figures written to", out)


if __name__ == "__main__":
    main()
