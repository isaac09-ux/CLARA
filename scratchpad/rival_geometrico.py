# -*- coding: utf-8 -*-
"""
rival_geometrico.py — el número a vencer (plan Alba §3.2): ¿cuánto
clasifica la PURA FÍSICA de trayectoria sin mirar un solo pixel?

Muestras: ventanas play del consolidado con acción, matcheadas al toque
visual del enriched más cercano (|Δt| ≤ 0.3s, mismas reglas que
touch_eval). Features de ball_track alrededor del frame del toque.
Clases (colapso a 5, ronda Opus): set / serve / attack / block /
pase-def (reception+dig+defense).

Eval: GroupKFold por OUT (sesión) — cero leakage, block usa sus ~95
completos. Salida: matriz de confusión + P/R por clase + importancias.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
CONSOLIDADAS = RAIZ / "dataset_gemma" / "etiquetas_consolidadas.jsonl"
MANIFIESTO = RAIZ / "scratchpad" / "manifiesto_ventanas.jsonl"
TOL_S = 0.3
COL5 = {"reception": "pase-def", "dig": "pase-def", "defense": "pase-def",
        "set": "set", "serve": "serve", "attack": "attack",
        "block": "block"}


def features_toque(pos, fps, f_toque):
    """Física alrededor del contacto: ±0.5s de ball_track (img + court)."""
    w = int(0.5 * fps)
    antes = [pos[f] for f in range(f_toque - w, f_toque) if f in pos]
    despues = [pos[f] for f in range(f_toque + 1, f_toque + w + 1)
               if f in pos]
    en = pos.get(f_toque) or (antes[-1] if antes else None)
    if len(antes) < 3 or len(despues) < 3 or en is None:
        return None

    def vel(seg):
        d = np.diff(np.array([(p[0], p[1]) for p in seg], float), axis=0)
        v = np.linalg.norm(d, axis=1) * fps
        return v.mean(), d.mean(axis=0) * fps

    v_in, dir_in = vel(antes[-min(6, len(antes)):])
    v_out, dir_out = vel(despues[:min(6, len(despues))])
    cos_giro = float(np.dot(dir_in, dir_out) /
                     ((np.linalg.norm(dir_in) * np.linalg.norm(dir_out))
                      or 1e-9))
    # verticales en imagen: y crece hacia abajo => vy<0 sube
    vy_in = (antes[-1][1] - antes[0][1]) / (len(antes) / fps)
    vy_out = (despues[-1][1] - despues[0][1]) / (len(despues) / fps)
    alto_rel = en[1] - min(p[1] for p in antes + despues)
    cx, cy = en[2], en[3]
    # v0.5: posiciones PLEGADAS por simetría (cada sesión orienta la
    # cancha distinto): distancia a la red y a la línea de fondo más
    # cercana — invariantes al lado. Red en mitad del eje largo (9m).
    if cx is not None and cy is not None:
        ejes = sorted([abs(float(cx)), abs(float(cy))])  # corto, largo
        d_red = abs(ejes[1] - 9.0)
        d_fondo = min(abs(ejes[1]), abs(18.0 - ejes[1]))
        d_banda = min(abs(ejes[0]), abs(9.0 - ejes[0]))
    else:
        d_red = d_fondo = d_banda = -9.0
    return [v_in, v_out, v_out - v_in,
            v_out / (v_in + 1e-9), cos_giro,
            vy_in, vy_out, vy_out - vy_in, alto_rel,
            d_red, d_fondo, d_banda]


NOMBRES = ["v_in", "v_out", "dv", "ratio_v", "cos_giro",
           "vy_in", "vy_out", "dvy", "alto_rel",
           "d_red", "d_fondo", "d_banda"]


def main():
    man = {}
    for x in MANIFIESTO.read_text(encoding="utf-8").splitlines():
        if x.strip():
            f = json.loads(x)
            man[f["id"].replace(":", "_")] = f
    labels = [json.loads(x) for x in
              CONSOLIDADAS.read_text(encoding="utf-8").splitlines()
              if x.strip()]
    play = [l for l in labels
            if l.get("contact") and l.get("contact_type") == "play"
            and l.get("action") in COL5
            and l.get("visibility") != "poor"]

    por_out = defaultdict(list)
    for l in play:
        m = man.get(l["id"])
        if m and m.get("out"):
            por_out[m["out"]].append((l, m))

    X, y, grupos = [], [], []
    sin_match = sin_feat = 0
    for out, filas in sorted(por_out.items()):
        enr_p = RAIZ / "out" / out / "scouting_data_enriched.json"
        sc_p = RAIZ / "out" / out / "scouting_data.json"
        if not enr_p.exists() or not sc_p.exists():
            continue
        enr = json.loads(enr_p.read_text(encoding="utf-8"))
        sc = json.loads(sc_p.read_text(encoding="utf-8"))
        fps_e = enr.get("fps") or 30.0
        toques = sorted((t["frame"] / fps_e, t["frame"])
                        for t in (enr.get("touches") or [])
                        if t.get("source") in (None, "visual"))
        pos = {}
        for p in (sc.get("ball_track") or []):
            if p.get("img_x") is not None:
                pos[int(p["frame"])] = (float(p["img_x"]),
                                        float(p["img_y"]),
                                        p.get("court_x"), p.get("court_y"))
        for l, m in filas:
            lt = m["frame"] / (m.get("fps") or 30.0)
            cerca = [(abs(lt - t), fr) for t, fr in toques
                     if abs(lt - t) <= TOL_S]
            if not cerca:
                sin_match += 1
                continue
            feat = features_toque(pos, fps_e, min(cerca)[1])
            if feat is None:
                sin_feat += 1
                continue
            X.append(feat)
            y.append(COL5[l["action"]])
            grupos.append(out)

    X = np.array(X)
    print(f"muestras: {len(X)} (sin_match {sin_match} · "
          f"sin_features {sin_feat}) · sesiones: {len(set(grupos))}")
    from collections import Counter
    print("clases:", dict(Counter(y).most_common()))

    import lightgbm as lgb
    from sklearn.metrics import (classification_report, confusion_matrix)
    from sklearn.model_selection import GroupKFold

    clases = sorted(set(y))
    y_idx = np.array([clases.index(c) for c in y])
    gkf = GroupKFold(n_splits=5)
    y_pred = np.full(len(y_idx), -1)
    for tr, te in gkf.split(X, y_idx, groups=grupos):
        mod = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.06, num_leaves=31,
            class_weight="balanced", verbose=-1)
        mod.fit(X[tr], y_idx[tr])
        y_pred[te] = mod.predict(X[te])

    print("\n=== RIVAL GEOMÉTRICO (GroupKFold 5 por sesión) ===")
    print(classification_report(y_idx, y_pred, target_names=clases,
                                digits=2, zero_division=0))
    print("matriz de confusión (filas=verdad, cols=pred):")
    cm = confusion_matrix(y_idx, y_pred)
    print(f"{'':10s}" + "".join(f"{c:>9s}" for c in clases))
    for i, c in enumerate(clases):
        print(f"{c:10s}" + "".join(f"{v:>9d}" for v in cm[i]))

    mod_full = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.06,
                                  num_leaves=31, class_weight="balanced",
                                  verbose=-1).fit(X, y_idx)
    imp = sorted(zip(NOMBRES, mod_full.feature_importances_),
                 key=lambda kv: -kv[1])
    print("\nimportancias:", ", ".join(f"{n}={v}" for n, v in imp))
    salida = RAIZ / "scratchpad" / "calibracion_touch" / \
        "rival_geometrico.json"
    salida.write_text(json.dumps({
        "n": len(X), "clases": clases,
        "reporte": classification_report(
            y_idx, y_pred, target_names=clases, output_dict=True,
            zero_division=0),
        "matriz": cm.tolist(),
        "importancias": {n: int(v) for n, v in imp},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {salida}")


if __name__ == "__main__":
    main()
