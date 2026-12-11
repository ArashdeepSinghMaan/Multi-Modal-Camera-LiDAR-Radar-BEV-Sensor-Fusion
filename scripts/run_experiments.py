#!/usr/bin/env python3
"""End-to-end experiment: simulate -> sync -> per-sensor BEV + detection -> late fusion for all
7 sensor combinations -> tracking -> detection / tracking / BEV / motion metrics -> results/."""
import argparse
import json
import pickle
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bevfusion import load_config  # noqa: E402
from bevfusion.simulator import generate_dataset, in_eval_region  # noqa: E402
from bevfusion.pipeline import TemporalSynchronizer, SensorProcessor  # noqa: E402
from bevfusion.fusion import late_fusion  # noqa: E402
from bevfusion.tracker import MultiObjectTracker, to_odom, to_base, Track  # noqa: E402
from bevfusion import metrics as M  # noqa: E402

COMBOS = [c for k in (1, 2, 3) for c in combinations(("camera", "lidar", "radar"), k)]
NAME = {"camera": "C", "lidar": "L", "radar": "R"}


def combo_name(c):
    return "+".join(NAME[s] for s in c)


def stage1(cfg, out_dir, n_scenes, frames, seed=None):
    """Run sensors + per-sensor detection once; cache results."""
    cache = out_dir / "stage1.pkl"
    sp = SensorProcessor(cfg)
    frames_out, examples = [], {}
    t0 = time.time()
    sync = TemporalSynchronizer(cfg["sync"]["tolerance_s"])
    for fr in generate_dataset(cfg, n_scenes, frames, seed):
        if fr["frame"] == 0:
            sync.buf = {k: [] for k in sync.buf}          # new scene: clear buffers, keep stats
        sync.push("camera", fr["camera"])
        sync.push("radar", fr["radar"])
        m = sync.match(fr["lidar"]["t"])
        key = (fr["scene"], fr["frame"])
        keep = fr["frame"] == 30 and fr["scene"] < 6
        o = sp.process(fr["lidar"], m["radar"], m["camera"], [fr["ego"]["vx"], fr["ego"]["vy"]], keep)
        if keep:
            examples[key] = dict(o, gt=fr["gt"], condition=fr["condition"],
                                 lidar_points=fr["lidar"]["points"], camera=fr["camera"], ego=fr["ego"])
        frames_out.append(dict(scene=fr["scene"], frame=fr["frame"], t=fr["t"], condition=fr["condition"],
                               ego=fr["ego"], gt=fr["gt"], dets=o["dets"]))
        if fr["frame"] == 0:
            print(f"  scene {fr['scene']:3d} ({fr['condition']})  elapsed {time.time() - t0:6.1f}s", flush=True)
    timing = {k: float(np.mean(v) * 1000) for k, v in sp.timing.items()}
    sync_stats = {k: dict(paired=v[0], missing=v[1]) for k, v in sync.stats.items()}
    with open(cache, "wb") as f:
        pickle.dump(dict(frames=frames_out, timing=timing, sync=sync_stats), f)
    with open(out_dir / "examples.pkl", "wb") as f:
        pickle.dump(examples, f)
    return frames_out, timing, sync_stats


def region(objs, ev):
    return [o for o in objs if in_eval_region(o["x"], o["y"], ev)]


def run_combo(frames, combo, cfg):
    ev = cfg["evaluation"]
    det_frames, seqs, fuse_t, track_t = [], [], [], []
    track_vel = []          # (age, vel err, gt speed)
    fde = []
    tracker = MultiObjectTracker(cfg)
    Track._next = 0
    scenes = {}
    for f in frames:
        scenes.setdefault(f["scene"], []).append(f)
    for sid, sf in scenes.items():
        tracker.reset()
        seq, preds_future, gt_odom = [], [], []
        for f in sf:
            t0 = time.perf_counter()
            fused = late_fusion(f["dets"], combo, cfg)
            t1 = time.perf_counter()
            tr = tracker.step([to_odom(d, f["ego"]) for d in fused], f["t"])
            fut = tracker.predict_future(1.0)
            t2 = time.perf_counter()
            fuse_t.append(t1 - t0)
            track_t.append(t2 - t1)
            gt_eval = [g for g in f["gt"] if g["eval"]]
            det_frames.append(dict(gt=gt_eval, preds=region(fused, ev)))
            tracks_b = region([to_base(t, f["ego"]) for t in tr], ev)
            seq.append(dict(gt=gt_eval, tracks=tracks_b))
            preds_future.append(fut)
            gt_odom.append({g["id"]: np.array([g["x"] + f["ego"]["x"], g["y"] + f["ego"]["y"]]) for g in f["gt"]})
        clear, matches = M.clear_mot(seq, ev["tp_threshold"])
        for k, (fr, mm) in enumerate(zip(seq, matches)):
            for i, j in mm:
                g, t = fr["gt"][i], fr["tracks"][j]
                track_vel.append((t["age"], np.hypot(t["vel"][0] - g["vx"], t["vel"][1] - g["vy"]), g["speed"]))
                if k + 10 < len(seq) and g["id"] in gt_odom[k + 10] and t["track_id"] in preds_future[k]:
                    fde.append(np.linalg.norm(preds_future[k][t["track_id"]] - gt_odom[k + 10][g["id"]]))
        seqs.append((seq, clear))
    # aggregate tracking metrics over scenes (sum counts; HOTA/IDF1 over concatenated ids)
    all_seq = [f for s, _ in seqs for f in s]
    tot = {k: sum(c[k] for _, c in seqs) for k in ("TP", "FP", "FN", "id_switches", "fragmentations")}
    n_gt = tot["TP"] + tot["FN"]
    motp = sum(c["MOTP"] * c["TP"] for _, c in seqs) / max(tot["TP"], 1)
    trk = dict(MOTA=1 - (tot["FN"] + tot["FP"] + tot["id_switches"]) / max(n_gt, 1), MOTP=motp,
               IDF1=float(np.mean([M.idf1(s, ev["tp_threshold"]) for s, _ in seqs])), **tot)
    trk.update(M.hota(all_seq))
    tv = np.array(track_vel) if track_vel else np.zeros((0, 3))
    trk["velocity_error"] = float(tv[:, 1].mean()) if len(tv) else None
    trk["velocity_error_new_tracks"] = float(tv[tv[:, 0] <= 3, 1].mean()) if (tv[:, 0] <= 3).any() else None
    trk["velocity_error_moving"] = float(tv[tv[:, 2] > 1, 1].mean()) if (tv[:, 2] > 1).any() else None
    trk["velocity_error_by_age"] = {int(a): float(tv[tv[:, 0] == a, 1].mean())
                                    for a in range(1, 16) if (tv[:, 0] == a).sum() > 20}
    trk["prediction_FDE_1s"] = float(np.mean(fde)) if fde else None
    det = M.detection_metrics(det_frames, cfg)
    sub = M.subset_metrics(det_frames, cfg)
    timing = dict(fusion_ms=float(np.mean(fuse_t) * 1000), tracking_ms=float(np.mean(track_t) * 1000))
    return dict(detection=det, tracking=trk, subsets=sub, timing=timing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--scenes", type=int, default=None)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="override simulation seed (dev split)")
    ap.add_argument("--reuse", action="store_true", help="reuse cached stage-1 detections")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.reuse and (out / "stage1.pkl").exists():
        s1 = pickle.load(open(out / "stage1.pkl", "rb"))
        frames, timing, sync_stats = s1["frames"], s1["timing"], s1["sync"]
    else:
        print("Stage 1: simulate sensors + per-sensor BEV detection")
        frames, timing, sync_stats = stage1(cfg, out, a.scenes, a.frames, a.seed)
    n_gt = sum(len([g for g in f["gt"] if g["eval"]]) for f in frames)
    results = dict(dataset=dict(scenes=len({f["scene"] for f in frames}), frames=len(frames), eval_gt_boxes=n_gt,
                                conditions={c: len({f["scene"] for f in frames if f["condition"] == c})
                                            for c in ("clear", "night", "fog")}),
                   sensor_timing_ms=timing, sync=sync_stats, combos={})
    for c in COMBOS:
        t0 = time.time()
        r = run_combo(frames, c, cfg)
        lat = sum(timing[s] for s in c) + r["timing"]["fusion_ms"] + r["timing"]["tracking_ms"]
        r["timing"]["end_to_end_ms"] = lat
        r["timing"]["fps"] = 1000 / lat
        results["combos"][combo_name(c)] = r
        d, t = r["detection"], r["tracking"]
        print(f"{combo_name(c):6s} mAP {d['mAP']:.3f}  P {d['precision']:.2f} R {d['recall']:.2f}  "
              f"HOTA {t['HOTA']:.3f} MOTA {t['MOTA']:.3f} IDF1 {t['IDF1']:.3f}  "
              f"vel(trk) {t['velocity_error']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    with open(out / "metrics.json", "w") as f:
        json.dump(results, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("wrote", out / "metrics.json")


if __name__ == "__main__":
    main()
