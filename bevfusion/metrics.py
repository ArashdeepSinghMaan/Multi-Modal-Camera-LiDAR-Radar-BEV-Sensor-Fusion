"""Detection (nuScenes-style centre-distance AP + TP errors) and tracking
(CLEAR-MOT, IDF1, HOTA) metrics, all computed in BEV."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .geometry import bev_iou, iou_3d, wrap_angle


def _greedy_frame(preds, gts, thr, same_class=True):
    """Score-ordered greedy centre-distance matching within one frame.
    Returns list of (pred_idx, gt_idx or -1) in score order."""
    order = np.argsort([-p["score"] for p in preds])
    taken = np.zeros(len(gts), bool)
    G = np.array([[g["x"], g["y"]] for g in gts]).reshape(-1, 2)
    out = []
    for i in order:
        p = preds[i]
        if len(G):
            d = np.hypot(G[:, 0] - p["x"], G[:, 1] - p["y"])
            ok = (~taken) & (d <= thr)
            if same_class:
                ok &= np.array([g["cls"] == p["cls"] for g in gts])
            if ok.any():
                j = int(np.where(ok)[0][np.argmin(d[ok])])
                taken[j] = True
                out.append((i, j))
                continue
        out.append((i, -1))
    return out


def average_precision(frames, cls, thr):
    scores, tps, n_gt = [], [], 0
    for f in frames:
        P = [p for p in f["preds"] if p["cls"] == cls]
        G = [g for g in f["gt"] if g["cls"] == cls]
        n_gt += len(G)
        for i, j in _greedy_frame(P, G, thr):
            scores.append(P[i]["score"])
            tps.append(j >= 0)
    if n_gt == 0:
        return np.nan
    if not scores:
        return 0.0
    o = np.argsort(-np.array(scores))
    tp = np.array(tps)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1)
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        m = prec[rec >= r]
        ap += m.max() if len(m) else 0.0
    return ap / 101


def detection_metrics(frames, cfg):
    ev = cfg["evaluation"]
    classes = cfg["classes"]
    res = {}
    ap = {c: [average_precision(frames, c, t) for t in ev["match_thresholds"]] for c in classes}
    res["AP_per_class"] = {c: float(np.nanmean(v)) for c, v in ap.items()}
    res["mAP"] = float(np.nanmean(list(res["AP_per_class"].values())))
    res["AP_by_threshold"] = {str(t): float(np.nanmean([ap[c][k] for c in classes]))
                              for k, t in enumerate(ev["match_thresholds"])}
    # operating-point precision / recall and TP errors (class-specific, 2 m)
    tp_n = fp_n = gt_n = 0
    errs = {k: [] for k in ("center", "range", "velocity", "orientation", "bev_iou", "iou_3d")}
    for f in frames:
        P = [p for p in f["preds"] if p["score"] >= ev["op_score"]]
        gt_n += len(f["gt"])
        for i, j in _greedy_frame(P, f["gt"], ev["tp_threshold"]):
            if j < 0:
                fp_n += 1
                continue
            tp_n += 1
            p, g = P[i], f["gt"][j]
            errs["center"].append(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
            errs["range"].append(abs(np.hypot(p["x"], p["y"]) - g["range"]))
            if p.get("vel") is not None:
                errs["velocity"].append(np.hypot(p["vel"][0] - g["vx"], p["vel"][1] - g["vy"]))
            if p.get("yaw_valid"):
                d = abs(wrap_angle(p["yaw"] - g["yaw"]))
                errs["orientation"].append(min(d, np.pi - d))
            errs["bev_iou"].append(bev_iou((p["x"], p["y"], p["l"], p["w"], p["yaw"]),
                                           (g["x"], g["y"], g["l"], g["w"], g["yaw"])))
            errs["iou_3d"].append(iou_3d((p["x"], p["y"], p["z"], p["l"], p["w"], p["h"], p["yaw"]),
                                         (g["x"], g["y"], g["z"], g["l"], g["w"], g["h"], g["yaw"])))
    res["precision"] = tp_n / max(tp_n + fp_n, 1)
    res["recall"] = tp_n / max(gt_n, 1)
    for k, v in errs.items():
        res[f"{k}_error" if k in ("center", "range", "velocity", "orientation") else k] = \
            float(np.mean(v)) if v else None
    res["velocity_coverage"] = len(errs["velocity"]) / max(tp_n, 1)
    return res


SUBSETS = {
    "all": lambda g: True,
    "moving (>1 m/s)": lambda g: g["speed"] > 1.0,
    "long range (>50 m)": lambda g: g["range"] > 50,
    "low visibility (night/fog)": lambda g: g["condition"] != "clear",
    "partial occlusion (30-95%)": lambda g: 0.3 <= g["occlusion"] <= 0.95,
    "high relative velocity (>10 m/s)": lambda g: g["rel_speed"] > 10,
}


def subset_metrics(frames, cfg):
    """Class-agnostic recall / centre error / velocity error per GT subset (2 m, op score)."""
    ev = cfg["evaluation"]
    acc = {k: dict(n=0, tp=0, ce=[], ve=[]) for k in SUBSETS}
    for f in frames:
        P = [p for p in f["preds"] if p["score"] >= ev["op_score"]]
        m = {j: i for i, j in _greedy_frame(P, f["gt"], ev["tp_threshold"], same_class=False) if j >= 0}
        for j, g in enumerate(f["gt"]):
            for k, fn in SUBSETS.items():
                if not fn(g):
                    continue
                a = acc[k]
                a["n"] += 1
                if j in m:
                    p = P[m[j]]
                    a["tp"] += 1
                    a["ce"].append(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                    if p.get("vel") is not None:
                        a["ve"].append(np.hypot(p["vel"][0] - g["vx"], p["vel"][1] - g["vy"]))
    return {k: dict(n_gt=a["n"], recall=a["tp"] / max(a["n"], 1),
                    center_error=float(np.mean(a["ce"])) if a["ce"] else None,
                    velocity_error=float(np.mean(a["ve"])) if a["ve"] else None)
            for k, a in acc.items()}


# ------------------------------------------------------------------ tracking
def clear_mot(seq, thr):
    """seq: list of frames with 'gt' (id key 'id') and 'tracks' (key 'track_id').
    Returns metrics and per-frame matches [(gt_idx, trk_idx)]."""
    prev = {}
    tp = fp = fn = idsw = 0
    dist_sum = 0.0
    last_match = {}
    tracked_state = {}
    frag = 0
    matches_all = []
    for f in seq:
        G, T = f["gt"], f["tracks"]
        if G and T:
            D = np.hypot(np.array([g["x"] for g in G])[:, None] - np.array([t["x"] for t in T])[None],
                         np.array([g["y"] for g in G])[:, None] - np.array([t["y"] for t in T])[None])
        else:
            D = np.zeros((len(G), len(T)))
        matches = []
        used_g, used_t = set(), set()
        tid_idx = {t["track_id"]: j for j, t in enumerate(T)}
        for i, g in enumerate(G):                         # keep previous associations
            tid = prev.get(g["id"])
            if tid in tid_idx and D[i, tid_idx[tid]] <= thr and tid_idx[tid] not in used_t:
                matches.append((i, tid_idx[tid]))
                used_g.add(i)
                used_t.add(tid_idx[tid])
        rg = [i for i in range(len(G)) if i not in used_g]
        rt = [j for j in range(len(T)) if j not in used_t]
        if rg and rt:
            C = D[np.ix_(rg, rt)].copy()
            C[C > thr] = 1e6
            a, b = linear_sum_assignment(C)
            for x, y in zip(a, b):
                if C[x, y] < 1e5:
                    matches.append((rg[x], rt[y]))
        cur = {}
        for i, j in matches:
            gid, tid = G[i]["id"], T[j]["track_id"]
            if gid in last_match and last_match[gid] != tid:
                idsw += 1
            last_match[gid] = tid
            cur[gid] = tid
            dist_sum += D[i, j]
        mg = {i for i, _ in matches}
        for i, g in enumerate(G):
            st = i in mg
            if tracked_state.get(g["id"]) is False and st and g["id"] in last_match:
                frag += 1
            if g["id"] in tracked_state or st:
                tracked_state[g["id"]] = st
        prev = cur
        tp += len(matches)
        fn += len(G) - len(matches)
        fp += len(T) - len(matches)
        matches_all.append(matches)
    n_gt = tp + fn
    return dict(MOTA=1 - (fn + fp + idsw) / max(n_gt, 1), MOTP=dist_sum / max(tp, 1),
                id_switches=idsw, fragmentations=frag, TP=tp, FP=fp, FN=fn), matches_all


def idf1(seq, thr):
    gids = sorted({g["id"] for f in seq for g in f["gt"]})
    tids = sorted({t["track_id"] for f in seq for t in f["tracks"]})
    if not gids or not tids:
        return 0.0
    gi = {g: k for k, g in enumerate(gids)}
    ti = {t: k for k, t in enumerate(tids)}
    M = np.zeros((len(gids), len(tids)))
    n_g = n_t = 0
    for f in seq:
        n_g += len(f["gt"])
        n_t += len(f["tracks"])
        for g in f["gt"]:
            for t in f["tracks"]:
                if np.hypot(g["x"] - t["x"], g["y"] - t["y"]) <= thr:
                    M[gi[g["id"]], ti[t["track_id"]]] += 1
    a, b = linear_sum_assignment(-M)
    idtp = M[a, b].sum()
    return 2 * idtp / max(n_g + n_t, 1)


def hota(seq, dist0=2.0):
    """HOTA (Luiten et al. 2021) with BEV-distance similarity s = max(0, 1 - d / dist0)."""
    alphas = np.arange(0.05, 0.96, 0.05)
    gids = sorted({g["id"] for f in seq for g in f["gt"]})
    tids = sorted({t["track_id"] for f in seq for t in f["tracks"]})
    gi = {g: k for k, g in enumerate(gids)}
    ti = {t: k for k, t in enumerate(tids)}
    NG, NT = len(gids), len(tids)
    if NG == 0:
        return dict(HOTA=0.0, DetA=0.0, AssA=0.0, LocA=0.0)
    pot = np.zeros((NG, NT))
    gcount, tcount = np.zeros(NG), np.zeros(NT)
    sims = []
    for f in seq:
        g_idx = np.array([gi[g["id"]] for g in f["gt"]], int)
        t_idx = np.array([ti[t["track_id"]] for t in f["tracks"]], int)
        if len(g_idx) and len(t_idx):
            D = np.hypot(np.array([g["x"] for g in f["gt"]])[:, None] - np.array([t["x"] for t in f["tracks"]])[None],
                         np.array([g["y"] for g in f["gt"]])[:, None] - np.array([t["y"] for t in f["tracks"]])[None])
            S = np.clip(1 - D / dist0, 0, 1)
            den = S.sum(0, keepdims=True) + S.sum(1, keepdims=True) - S
            pot[np.ix_(g_idx, t_idx)] += np.where(den > 0, S / np.maximum(den, 1e-9), 0)
        else:
            S = np.zeros((len(g_idx), len(t_idx)))
        gcount[g_idx] += 1
        tcount[t_idx] += 1
        sims.append((g_idx, t_idx, S))
    gas = pot / np.maximum(gcount[:, None] + tcount[None] - pot, 1e-9)
    A = len(alphas)
    TP, FN, FP, loc = np.zeros(A), np.zeros(A), np.zeros(A), np.zeros(A)
    mc = np.zeros((A, NG, NT))
    for g_idx, t_idx, S in sims:
        if len(g_idx) == 0 or len(t_idx) == 0:
            FN += len(g_idx)
            FP += len(t_idx)
            continue
        score = gas[np.ix_(g_idx, t_idx)] * S
        a, b = linear_sum_assignment(-score)
        for k, al in enumerate(alphas):
            ok = S[a, b] >= al - 1e-10
            aa, bb = a[ok], b[ok]
            n = ok.sum()
            TP[k] += n
            FN[k] += len(g_idx) - n
            FP[k] += len(t_idx) - n
            loc[k] += S[aa, bb].sum()
            mc[k, g_idx[aa], t_idx[bb]] += 1
    det_a = TP / np.maximum(TP + FN + FP, 1)
    ass_a = np.zeros(A)
    for k in range(A):
        m = mc[k]
        aa = m / np.maximum(gcount[:, None] + tcount[None] - m, 1)
        ass_a[k] = (m * aa).sum() / max(TP[k], 1)
    h = np.sqrt(det_a * ass_a)
    return dict(HOTA=float(h.mean()), DetA=float(det_a.mean()), AssA=float(ass_a.mean()),
                LocA=float((loc / np.maximum(TP, 1)).mean()))
