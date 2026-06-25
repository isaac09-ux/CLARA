#!/usr/bin/env python3
"""
temporal_touch_head.py — SCAFFOLD de event-spotting temporal de toques.

Por qué: la detección de toques actual (`touch_machine.detect_touches`) es un
heurístico de picos de aceleración y mide ~24% de precisión (GT etiquetado, ver
cabecera de `ball_tracker.py`). El fix documentado es event-spotting temporal
(T-DEED / E2E-Spot): un modelo que mira la SECUENCIA (no un pico aislado) y
aprende la firma temporal de un contacto. Este archivo es el ANDAMIO de eso,
montado sobre lo que CLARA ya emite (no toca el video):

  - build_features(scouting_data): secuencia por-frame [presente, x, y, vx, vy,
    |v|, |a|, dist_jugadora_más_cercana] desde ball_track + track_samples. REAL,
    corre sobre el scouting_data.json cacheado.
  - TemporalTouchHead: TCN 1D compacto (dilated conv) → logit de toque por frame.
  - train(): loop DISCIPLINADO (warmup+cosine, grad-clip, val por época,
    best-checkpoint por F1) — la receta de ch5/appendix-D, no "entrena y reza".
  - evaluate_vs_baseline(): A/B contra detect_touches usando el GT de touch_gt.

ESTADO: andamio verificado (forward/backward corren). Para ENTRENARLO de verdad
faltan dos cosas, honestamente: (1) labels de toque por-frame fiables (hoy solo
hay el GT etiquetado-por-modelo de touch_gt; sirve para A/B, es flojo para train);
(2) idealmente GPU. Cuando haya labels humanas de un par de clips, esto se entrena
y se compara contra el heurístico con el mismo arnés (touch_gt).

Smoke test:  python src/temporal_touch_head.py out/clara_v3/scouting_data.json
"""
import sys
import json
import numpy as np

# Orden de las features por frame (documentado para que el A/B sea reproducible).
FEATURES = ["present", "x_n", "y_n", "vx", "vy", "speed", "accel", "near_player_m"]
N_FEAT = len(FEATURES)


# ─── 1. Features desde lo que CLARA ya emite ────────────────────────────
def build_features(data, frame_wh=None):
    """scouting_data (dict) → (frames:np.int, X:np.float[T, N_FEAT]).

    Reusa ball_track (img_x/img_y + present por is_interpolated) y track_samples
    (court_x/court_y por jugadora) — los MISMOS insumos que touch_machine, sin
    re-procesar video. Normaliza x,y por el tamaño de frame para que el modelo no
    dependa de la resolución.
    """
    bt = sorted(data.get("ball_track") or [], key=lambda d: d["frame"])
    if len(bt) < 3:
        return np.zeros(0, int), np.zeros((0, N_FEAT), np.float32)
    f0, f1 = bt[0]["frame"], bt[-1]["frame"]
    T = f1 - f0 + 1
    W, H = frame_wh or _infer_wh(bt)

    present = np.zeros(T); x = np.full(T, np.nan); y = np.full(T, np.nan)
    for d in bt:
        i = d["frame"] - f0
        x[i], y[i] = d["img_x"], d["img_y"]
        present[i] = 0.0 if d.get("is_interpolated") else 1.0
    # rellenar NaN por interpolación lineal simple para derivar velocidad
    x = _ffill_interp(x); y = _ffill_interp(y)
    vx = np.gradient(x); vy = np.gradient(y)
    speed = np.hypot(vx, vy)
    accel = np.hypot(np.gradient(vx), np.gradient(vy))

    near = _nearest_player_dist(data, np.arange(f0, f1 + 1), x, y, W, H)

    X = np.stack([present, x / W, y / H, vx / W, vy / H,
                  speed / W, accel / W, near], axis=1).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return np.arange(f0, f1 + 1), X


def _infer_wh(bt):
    mx = max(d["img_x"] for d in bt); my = max(d["img_y"] for d in bt)
    return (1280.0, 720.0) if mx <= 1280 and my <= 720 else (max(mx, 1.0), max(my, 1.0))


def _ffill_interp(a):
    idx = np.arange(len(a)); good = ~np.isnan(a)
    if good.sum() < 2:
        return np.nan_to_num(a)
    return np.interp(idx, idx[good], a[good])


def _nearest_player_dist(data, frames, bx, by, W, H):
    """Distancia (px-normalizada) del balón a la jugadora más cercana por frame.
    Usa track_samples si trae img/bbox; si solo hay court coords, cae a 1.0 (lejano)
    — el andamio no depende de esto para correr."""
    out = np.ones(len(frames), np.float32)
    samples = data.get("track_samples") or data.get("tracks") or []
    by_frame = {}
    seq = samples if isinstance(samples, list) else []
    for t in seq:
        for s in (t.get("samples") or []):
            fr = s.get("frame")
            xy = None
            if "img_x" in s:
                xy = (s["img_x"], s["img_y"])
            elif "bbox" in s and s["bbox"]:
                x1, y1, x2, y2 = s["bbox"]
                xy = ((x1 + x2) / 2, y2)
            if fr is not None and xy is not None:
                by_frame.setdefault(fr, []).append(xy)
    for i, f in enumerate(frames):
        pts = by_frame.get(int(f))
        if not pts:
            continue
        d = min(((px - bx[i]) / W) ** 2 + ((py - by[i]) / H) ** 2 for px, py in pts)
        out[i] = float(np.sqrt(d))
    return out


# ─── 2. Labels por-frame desde el GT de touch_gt ────────────────────────
def labels_from_touch_gt(labels_csv, frames):
    """labels.csv viejo (frame,is_touch) → vector binario. (formato del labeler de
    montajes; se conserva por compat)."""
    import csv
    pos = set()
    for r in csv.DictReader(open(labels_csv, encoding="utf-8")):
        if (r.get("is_touch") or "").strip() == "1":
            pos.add(int(r["frame"]))
    return np.array([1.0 if int(f) in pos else 0.0 for f in frames], np.float32)


def labels_from_touch_gt_json(json_path, video_name, frames, tol=1):
    """touch_gt.json del labeler MANUAL (frame-a-frame) → vector binario alineado a
    `frames`. Marca 1 en cada frame a <= tol de un toque GT (el contacto dura unos
    frames; un solo frame positivo es demasiado escaso para entrenar). video_name =
    la clave en el json (nombre del archivo de video)."""
    import os
    data = json.load(open(json_path, encoding="utf-8"))
    blk = (data.get(video_name) or data.get(os.path.basename(str(video_name))) or {})
    gt = [int(t["frame"]) for t in blk.get("touches", [])]
    wins = set()
    for f in gt:
        for d in range(-tol, tol + 1):
            wins.add(f + d)
    return np.array([1.0 if int(fr) in wins else 0.0 for fr in frames], np.float32)


def detect_touches_frames(data, fps):
    """Frames donde dispara detect_touches (el heurístico ACTUAL) — el baseline a
    batir. Reusa touch_machine, sin re-procesar video."""
    import touch_machine as tm
    ball = tm.reconstruct_ball(data.get("ball_track") or [],
                               tm.MAX_GAP_INTERP_FRAMES, tm.SMOOTH_WINDOW)
    if ball is None:
        return []
    return [t["frame"] for t in tm.detect_touches(ball, fps)[0]]


def run_ab(clips, touch_gt_path, epochs=80, val_frac=0.3, tol=2,
           val_clip_names=None, log_path="runs/touch_ab.jsonl"):
    """A/B HONESTO con split POR CLIP COMPLETO + precision/recall (no solo F1).

    clips: lista de (scouting_path, video_name). Cada clip es su PROPIA secuencia
    (no se concatenan: pegar el final de un clip con el inicio de otro mete
    adyacencia falsa en la conv). El GT vive en touch_gt_path (touch_gt.json,
    indexado por video_name) y puede contener varios clips.

    Validación = clips COMPLETOS apartados (no un corte temporal DENTRO de un clip,
    que filtra contexto train→val y da números optimistas). Con val_clip_names
    eliges cuáles; si no, se apartan los últimos ceil(val_frac*n). Con UN solo clip
    se cae al split temporal legacy e imprime una ADVERTENCIA de fuga. Reporta
    precision Y recall (agregando conteos sobre val) y loguea el resultado a JSONL.
    """
    import math
    if isinstance(clips, str):
        raise TypeError(
            "run_ab ahora toma una LISTA de (scouting_path, video_name). "
            "CLI: ab <touch_gt.json> <scouting> <video> [<scouting> <video> ...]")

    per_clip = []
    for scouting_path, video_name in clips:
        data = json.load(open(scouting_path, encoding="utf-8"))
        fps = data.get("fps") or 30.0
        frames, X = build_features(data)
        if len(frames) == 0:
            print(f"⚠ {video_name}: ball_track insuficiente — clip omitido"); continue
        y = labels_from_touch_gt_json(touch_gt_path, video_name, frames, tol=1)
        dt = set(detect_touches_frames(data, fps))   # frames absolutos del heurístico
        per_clip.append({"name": video_name, "frames": frames, "X": X, "y": y, "dt": dt})
    if not per_clip:
        print("⚠ ningún clip utilizable"); return None
    n_gt_total = int(sum(int(c["y"].sum()) for c in per_clip))
    if n_gt_total == 0:
        print("⚠ 0 toques GT en los clips dados — ¿nombres/claves correctas?"); return None

    names = [c["name"] for c in per_clip]
    if len(per_clip) == 1:
        leaky = True
        c = per_clip[0]; n = len(c["frames"]); cut = int(n * (1 - val_frac))
        train_seqs = [(c["X"][:cut], c["y"][:cut])]
        val_seqs = [{"name": c["name"], "X": c["X"][cut:], "y": c["y"][cut:],
                     "frames": c["frames"][cut:], "dt": c["dt"]}]
        print("⚠ 1 solo clip → split TEMPORAL (fuga train→val). Para un A/B honesto "
              "pasa ≥2 clips: se aparta el clip COMPLETO.")
    else:
        leaky = False
        val_set = set(val_clip_names) if val_clip_names else set(
            names[-max(1, math.ceil(val_frac * len(names))):])
        train_seqs = [(c["X"], c["y"]) for c in per_clip if c["name"] not in val_set]
        val_seqs = [c for c in per_clip if c["name"] in val_set]
        if not train_seqs:
            print("⚠ todos los clips quedaron en val — baja val_frac o pasa más clips")
            return None
        print(f"  split por clip → train={[n for n in names if n not in val_set]} "
              f"| val={sorted(val_set)}")

    model, _ = train_multi(train_seqs, [(v["X"], v["y"]) for v in val_seqs], epochs=epochs)

    import torch
    tot_dt = [0, 0, 0, 0]; tot_hd = [0, 0, 0, 0]; val_gt = 0
    for v in val_seqs:
        val_gt += int(v["y"].sum())
        base = _aligned_prob(v["frames"], v["dt"])
        with torch.no_grad():
            hp = torch.sigmoid(model(torch.tensor(v["X"][None])))[0].numpy()
        for acc, prob in ((tot_dt, base), (tot_hd, hp)):
            c = _prf_counts(prob, v["y"], tol=tol)
            for i in range(4):
                acc[i] += c[i]
    pd_, rd_, fd_ = _prf_from_counts(*tot_dt)
    ph_, rh_, fh_ = _prf_from_counts(*tot_hd)

    split = "temporal-LEAKY" if leaky else "clip-held-out"
    print(f"\n=== A/B ({split}, tol±{tol}f) — GT total={n_gt_total}, GT en val={val_gt} ===")
    print(f"  detect_touches:   P={pd_:.3f}  R={rd_:.3f}  F1={fd_:.3f}")
    print(f"  cabezal temporal: P={ph_:.3f}  R={rh_:.3f}  F1={fh_:.3f}")
    verdict = ("el CABEZAL gana" if fh_ > fd_ + 0.02 else
               "EMPATE/insuficiente (necesitas más clips etiquetados)"
               if abs(fh_ - fd_) <= 0.02 else
               "detect_touches gana (cabezal sub-entrenado / pocos labels)")
    print(f"  → {verdict}")
    if leaky:
        print("  (split con fuga: trata estos números como PISO optimista, no como verdad)")

    record = {
        "ts": _now_iso(), "git": _git_sha(), "split": split,
        "clips": names, "val_clips": sorted(v["name"] for v in val_seqs),
        "touch_gt": str(touch_gt_path), "epochs": epochs, "val_frac": val_frac,
        "tol": tol, "n_gt_total": n_gt_total, "n_gt_val": val_gt,
        "detect_touches": {"precision": round(pd_, 3), "recall": round(rd_, 3),
                           "f1": round(fd_, 3)},
        "head": {"precision": round(ph_, 3), "recall": round(rh_, 3),
                 "f1": round(fh_, 3)},
        "verdict": verdict,
    }
    append_run_log(record, log_path)
    return record


# ─── 3. Modelo: TCN 1D compacto ─────────────────────────────────────────
def _build_model(n_feat=N_FEAT, ch=48):
    import torch.nn as nn

    class TemporalTouchHead(nn.Module):
        """TCN dilatado estilo WaveNet (Bai-Kolter-Koltun, arXiv:1803.01271): campo
        receptivo amplio sin recurrencia. La conv es CENTRADA/acausal (same-padding,
        ve pasado Y futuro) — correcto para event-spotting OFFLINE (clasificas cada
        frame con toda la secuencia, no pronosticas). Logit de toque por frame."""
        def __init__(self):
            super().__init__()
            def block(cin, cout, d):
                return nn.Sequential(
                    nn.Conv1d(cin, cout, 5, padding=2 * d, dilation=d),
                    nn.BatchNorm1d(cout), nn.GELU())
            self.net = nn.Sequential(
                block(n_feat, ch, 1), block(ch, ch, 2), block(ch, ch, 4),
                block(ch, ch, 8))
            self.head = nn.Conv1d(ch, 1, 1)

        def forward(self, x):           # x: (B, T, F)
            h = self.net(x.transpose(1, 2))
            return self.head(h).squeeze(1)   # (B, T) logits
    return TemporalTouchHead()


# ─── 4. Train disciplinado (warmup+cosine, grad-clip, best-ckpt) ────────
def train(X, y, epochs=60, lr=3e-3, warmup=5, val_frac=0.2, ckpt="touch_head.pt"):
    """Loop con la receta de ch5/appendix-D. Devuelve (model, best_f1).

    NOTA: con el GT actual (etiquetado por modelo, escaso y desbalanceado) esto
    es un andamio — usa pos_weight para el desbalance y selecciona por F1 de val.
    """
    import torch
    n = len(X); cut = int(n * (1 - val_frac))
    Xt = torch.tensor(X[None, :cut]); yt = torch.tensor(y[None, :cut])
    Xv = torch.tensor(X[None, cut:]); yv = torch.tensor(y[None, cut:])
    model = _build_model()
    pos = max(1.0, (y[:cut] == 0).sum() / max(1.0, (y[:cut] == 1).sum()))
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Scheduler + clip + best-ckpt canibalizados de appendix-D/ch5 (src/train_utils).
    # Arregla 3 cosas del loop anterior: cosine ya NO decae a 0 (piso min_lr), el
    # grad-clip es SOLO tras warmup, y no hay `import math` por época.
    from train_utils import WarmupCosine, clip_grads, BestCheckpoint
    sched = WarmupCosine(total_steps=epochs, peak_lr=lr,
                         warmup_ratio=warmup / max(1, epochs), min_lr=lr * 0.05)
    best = BestCheckpoint()
    for e in range(epochs):
        sched.apply(opt, e)
        model.train(); opt.zero_grad()
        loss = lossf(model(Xt), yt)
        loss.backward()
        clip_grads(model, e, sched.warmup, 1.0)   # clip SOLO tras warmup
        opt.step()
        model.eval()
        with torch.no_grad():
            f1 = _f1(torch.sigmoid(model(Xv))[0].numpy(), yv[0].numpy())
        best.update(f1, model)
    best.restore(model)
    if best.state is not None:
        torch.save(best.state, ckpt)
    return model, (best.best if best.best > -float("inf") else 0.0)


def train_multi(train_seqs, val_seqs, epochs=80, lr=3e-3, warmup=5,
                ckpt="touch_head.pt"):
    """Entrena el TCN sobre VARIAS secuencias (una por clip) — NO las concatena
    (pegar el final de un clip con el inicio de otro mete adyacencia falsa en la
    conv). best-checkpoint por F1 AGREGADO sobre val_seqs. train_seqs/val_seqs son
    listas de (X, y). Devuelve (model, best_f1)."""
    import torch
    from train_utils import WarmupCosine, clip_grads, BestCheckpoint
    model = _build_model()
    ypos = np.concatenate([y for _, y in train_seqs]) if train_seqs else np.zeros(1)
    pos = max(1.0, (ypos == 0).sum() / max(1.0, (ypos == 1).sum()))
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = WarmupCosine(total_steps=epochs, peak_lr=lr,
                         warmup_ratio=warmup / max(1, epochs), min_lr=lr * 0.05)
    tr = [(torch.tensor(X[None]), torch.tensor(y[None])) for X, y in train_seqs]
    best = BestCheckpoint()
    for e in range(epochs):
        sched.apply(opt, e)
        model.train(); opt.zero_grad()
        for Xt, yt in tr:                       # acumula grad sobre los clips de train
            (lossf(model(Xt), yt) / max(1, len(tr))).backward()
        clip_grads(model, e, sched.warmup, 1.0)  # clip SOLO tras warmup
        opt.step()
        model.eval()
        agg = [0, 0, 0, 0]
        with torch.no_grad():
            for Xv, yv in val_seqs:
                prob = torch.sigmoid(model(torch.tensor(Xv[None])))[0].numpy()
                c = _prf_counts(prob, yv)
                for i in range(4):
                    agg[i] += c[i]
        best.update(_prf_from_counts(*agg)[2], model)
    best.restore(model)
    if best.state is not None:
        torch.save(best.state, ckpt)
    return model, (best.best if best.best > -float("inf") else 0.0)


def _prf_counts(prob, y, thr=0.5, tol=2):
    """Conteos crudos para AGREGAR P/R sobre varios clips de validación:
    (tp_pred, n_pred, tp_gt, n_gt) con tolerancia ±tol frames. Bases SEPARADAS —
    un GT puede casar con varias predicciones y al revés."""
    pred = np.where(prob >= thr)[0]; gt = np.where(y >= 0.5)[0]
    if not len(gt) or not len(pred):
        return 0, len(pred), 0, len(gt)
    tp_gt = sum(any(abs(p - g) <= tol for p in pred) for g in gt)      # para recall
    tp_pred = sum(any(abs(g - p) <= tol for g in gt) for p in pred)    # para precision
    return int(tp_pred), int(len(pred)), int(tp_gt), int(len(gt))


def _prf_from_counts(tp_pred, n_pred, tp_gt, n_gt):
    """(precision, recall, f1) desde conteos agregados."""
    prec = tp_pred / n_pred if n_pred else 0.0
    rec = tp_gt / n_gt if n_gt else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def _prf(prob, y, thr=0.5, tol=2):
    """(precision, recall, f1) de eventos con tolerancia ±tol frames."""
    return _prf_from_counts(*_prf_counts(prob, y, thr=thr, tol=tol))


def _f1(prob, y, thr=0.5, tol=2):
    """F1 escalar (lo usa el best-checkpoint del train); P y R por separado en _prf."""
    return _prf(prob, y, thr=thr, tol=tol)[2]


def _aligned_prob(frames, hit_frames):
    """Vector binario alineado a `frames` (índices absolutos): 1 donde el frame
    cae en hit_frames (p.ej. los frames que dispara detect_touches)."""
    hits = set(int(f) for f in hit_frames)
    return np.array([1.0 if int(f) in hits else 0.0 for f in frames], np.float32)


# ─── Logging del A/B (JSONL plano, reproducibilidad — sin MLflow) ───────
def _now_iso():
    try:
        from datetime import datetime
        return datetime.now().isoformat(timespec="seconds")
    except Exception:
        return None


def _git_sha():
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def append_run_log(record, path="runs/touch_ab.jsonl"):
    """Apendea una línea JSON con el resultado del A/B. Crea runs/ si falta; es
    DEFENSIVA (nunca tumba el A/B por un fallo de I/O)."""
    import os
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"⚠ no pude escribir el run-log ({path}): {e}")


# ─── 5. Smoke test ──────────────────────────────────────────────────────
def _smoke(scouting_path):
    data = json.load(open(scouting_path, encoding="utf-8"))
    frames, X = build_features(data)
    print(f"features: {X.shape[0]} frames × {X.shape[1]} feats {FEATURES}")
    if X.shape[0] < 10:
        print("⚠ pocos frames de balón para el smoke test"); return
    try:
        import torch
    except ImportError:
        print("torch no instalado — andamio de features OK, modelo no probado"); return
    model = _build_model()
    xb = torch.tensor(X[None])
    out = model(xb)
    print(f"forward OK: input {tuple(xb.shape)} → logits {tuple(out.shape)}")
    # backward de juguete (sin labels reales) para verificar que entrena
    y = torch.zeros_like(out); y[0, ::50] = 1.0
    loss = torch.nn.BCEWithLogitsLoss()(out, y); loss.backward()
    print(f"backward OK: loss={loss.item():.3f}, params con grad="
          f"{sum(p.grad is not None for p in model.parameters())}")
    print("✓ andamio runnable. Para entrenar de verdad: labels por-frame "
          "(labels_from_touch_gt) + train().")


if __name__ == "__main__":
    try:  # ✓/→ revientan en consolas Windows cp1252 sin esto
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    # A/B (split por clip completo, reporta P/R/F1):
    #   python src/temporal_touch_head.py ab <touch_gt.json> \
    #       <scouting1.json> <video1> [<scouting2.json> <video2> ...]
    if len(sys.argv) >= 4 and sys.argv[1] == "ab":
        touch_gt = sys.argv[2]
        rest = sys.argv[3:]
        if len(rest) < 2 or len(rest) % 2 != 0:
            print("uso: ab <touch_gt.json> <scouting.json> <video_name> "
                  "[<scouting.json> <video_name> ...]")
            sys.exit(2)
        clips = [(rest[i], rest[i + 1]) for i in range(0, len(rest), 2)]
        run_ab(clips, touch_gt)
    else:  # smoke: features + forward/backward
        path = sys.argv[1] if len(sys.argv) > 1 else "out/clara_v3/scouting_data.json"
        _smoke(path)
