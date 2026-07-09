"""Prototipo 2 (canibalización sportsreid/OSNet): ¿la #21 de Kyoto-p1 es la
misma persona que la #21 de Kyoto-p2?

Protocolo con CONTROL (no solo la hipótesis):
  - Crops de la #21 en p1 (093011_v2) y p2 (115746) desde raw_tracks + video.
  - Embeddings OSNet_x1_0 (checkpoint SoccerNet, 2.2M params, CPU).
  - Métrica: similitud coseno media INTRA (#21p1 vs #21p2) contra la
    DISTRIBUCIÓN de similitudes #21p1 vs OTROS dorsales de p2 (control).
  - Veredicto: la hipótesis "misma persona" se sostiene si intra > control
    con margen claro; si no, se declara no concluyente. Sin fe.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

N_CROPS = 12          # por track/partido (muestreados uniformes)
MIN_H = 80            # crop mínimo utilizable


def cargar_osnet():
    from torchreid.reid import models
    m = models.build_model("osnet_x1_0", num_classes=1, pretrained=False)
    ckpt = torch.load(r"scratchpad/canibal/osnet_x1_0_soccernet.pth",
                      map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    sd = {k.replace("module.", ""): v for k, v in sd.items()
          if not k.replace("module.", "").startswith("classifier.")}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def embed(m, crops):
    """crops BGR → embeddings L2-normalizados (T. estándar re-id 256x128)."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    lote = []
    for c in crops:
        img = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (128, 256)).astype(np.float32) / 255.0
        lote.append(((img - mean) / std).transpose(2, 0, 1))
    with torch.no_grad():
        f = m(torch.from_numpy(np.stack(lote)))
    f = f.numpy()
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)


def crops_de_jersey(scout_dir, video, jersey, n=N_CROPS):
    d = json.loads((Path(scout_dir) / "scouting_data_enriched.json").read_text())
    raw = json.loads((Path(scout_dir) / "raw_tracks.json").read_text())
    tids = [t["id"] for t in d["tracks"]
            if (t.get("identity") or {}).get("number") == jersey]
    muestras = []
    for tid in tids:
        for s in raw.get(str(tid), []):
            bb = s.get("bbox")
            if bb and (bb[3] - bb[1]) >= MIN_H:
                muestras.append((s["frame"], bb))
    if not muestras:
        return []
    idx = np.linspace(0, len(muestras) - 1, min(n, len(muestras))).astype(int)
    quiero = [muestras[i] for i in idx]
    cap = cv2.VideoCapture(video)
    crops = []
    for frame, bb in quiero:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        if not ok:
            continue
        x1, y1, x2, y2 = [int(v) for v in bb]
        c = img[max(0, y1):y2, max(0, x1):x2]
        if c.size:
            crops.append(c)
    cap.release()
    return crops


def main():
    m = cargar_osnet()
    p1 = ("out/scout_093011_v2", r"data\videos\20260705_093011_sdr.mp4")
    p2 = ("out/scout_115746", r"data\videos\20260705_115746_sdr.mp4")

    e21_p1 = embed(m, crops_de_jersey(*p1, 21))
    e21_p2 = embed(m, crops_de_jersey(*p2, 21))
    print(f"crops #21: p1={len(e21_p1)} p2={len(e21_p2)}")

    intra = float(np.mean(e21_p1 @ e21_p2.T))
    print(f"similitud #21p1 vs #21p2 (hipotesis misma persona): {intra:.3f}")

    # control: #21 de p1 contra CADA otro dorsal de p2
    d2 = json.loads(Path("out/scout_115746/scouting_data_enriched.json").read_text())
    otros = sorted({(t.get("identity") or {}).get("number")
                    for t in d2["tracks"]
                    if (t.get("identity") or {}).get("number") not in (None, 21)})
    controles = {}
    for j in otros:
        cj = crops_de_jersey(*p2, j, n=8)
        if len(cj) >= 3:
            controles[j] = float(np.mean(e21_p1 @ embed(m, cj).T))
    print("controles (#21p1 vs otras de p2):",
          {k: round(v, 3) for k, v in sorted(controles.items())})
    if controles:
        mx = max(controles.values())
        print(f"VEREDICTO: intra={intra:.3f} vs mejor control={mx:.3f} "
              f"-> {'MISMA PERSONA (se sostiene)' if intra > mx + 0.05 else 'NO CONCLUYENTE'}")


if __name__ == "__main__":
    main()
