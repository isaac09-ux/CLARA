# -*- coding: utf-8 -*-
"""paquete_examen.py — arma el paquete de entrega del examen de visión v4.3.

Pedido (2026-08-11): verdad.csv, dictamenes.jsonl y los 20 fotogramas nativos
SUELTOS de tres casos (el ambiguo, el trampa y un JUEGO de control).

Regla de la casa: nada se inventa y nada se normaliza en silencio. Lo que no
consta en disco sale como campo vacío + nota, no como valor plausible.

Fuentes:
  verdad      scratchpad/candidatos_bateria/verdad_v43_firmada.json  (5 s, 08-11)
  firma prev  scratchpad/candidatos_bateria/veredictos_isaac_2026-08-10.json (3 s)
  lotes       scratchpad/candidatos_bateria/firmas_v43/lote{1,2,3}.json
  procedencia scratchpad/bateria_v43_pool.json  (video, frame, fps, vista, tier)
  dictámenes  out/scout_20260712_p1/careo_frames_*_v43.json
  corridas    scratchpad/v43_*.log  (para contar reintentos entre corridas)
  fotogramas  out/bateria_nueva/frames_v43/<case_id>/f01..f20.jpg
"""
import csv
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
CB = RAIZ / "scratchpad/candidatos_bateria"
DEST = RAIZ / "scratchpad/paquete_examen"
FRAMES = RAIZ / "out/bateria_nueva/frames_v43"

# Los tres casos pedidos. El de control se eligió por dato, no a ojo: es el
# único JUEGO donde los cuatro jueces buenos coinciden en el contacto Y en el
# MISMO fotograma (5), sobre la vista de cancha única.
CASOS = {
    "ambiguo": "n_scout_113312_v2_t38",
    "trampa": "n_scout_20260722_tb_s1e_neg3",
    "control_juego": "n_scout_115746_neg25",
}

# Identidad de cada juez. `endpoint_procedencia` distingue lo que consta en un
# lanzador guardado de lo que se infiere del ID del modelo.
JUECES = {
    "gemini-35-flash-lite": {
        "juez": "gemini-3.5-flash-lite",
        "papel": "titular en producción",
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/openai",
        "endpoint_procedencia": "scratchpad/jueces_v43.ps1",
        "log": "scratchpad/v43_gemini.log",
    },
    "qwen38-max": {
        "juez": "qwen3.8-max",
        "papel": "retador",
        "endpoint": ("https://token-plan.ap-southeast-1.maas.aliyuncs.com"
                     "/compatible-mode/v1"),
        "endpoint_procedencia": "scratchpad/jueces_v43.ps1",
        "log": "scratchpad/v43_qwen38.log",
    },
    "gemini-robotics-er-2-preview": {
        "juez": "gemini-robotics-ER-2",
        "papel": "candidato",
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/openai",
        "endpoint_procedencia": "INFERIDO del ID del modelo — no se conservó "
                                "el lanzador de esta corrida",
        "log": "scratchpad/v43_er2.log",
    },
    "gemini-robotics-er-16-preview": {
        "juez": "gemini-robotics-ER-1.6",
        "papel": "candidato",
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/openai",
        "endpoint_procedencia": "INFERIDO del ID del modelo — no se conservó "
                                "el lanzador de esta corrida",
        "log": "scratchpad/v43_er16.log",
    },
    "muse-glimmer-30b": {
        "juez": "meta/muse-glimmer-30b",
        "papel": "candidato a juez local (pesos abiertos)",
        "endpoint": "https://openrouter.ai/api/v1",
        "endpoint_procedencia": "scratchpad/glimmer_v43.ps1 "
                                "(provider.data_collection=deny)",
        "log": "scratchpad/v43_glimmer.log",
    },
}

# Parámetros de la tubería, idénticos para los cinco (jueces_v43.ps1 /
# glimmer_v43.ps1 / careo_grok_frames.py).
VERSION = {
    "tag": "v43",
    "prompt": "v4",
    "ventana_s": 5.0,
    "n_frames": 20,
    "fps_tira": 4.0,
    "escala_filtro": "min(iw,1920)",
    "resolucion_entregada": "1920x1080",
    "jpeg_q": 2,
    "temperature": 0.2,
    "max_tokens": 6000,
    "harness": "scratchpad/careo_grok_frames.py",
}

# Campos que el harness añade al JSON del modelo; se separan para que
# `dictamen` quede con lo que devolvió el modelo y nada más.
INSTRUMENTACION = {"ms", "cost", "prompt_tokens", "CIEGO"}

_LINEA = re.compile(r"^\s*\[(\d+)/(\d+)\]\s+(\S+)\s+\((\w+)\):\s*(.*)$")


def mtime(p):
    return time.strftime("%Y-%m-%dT%H:%M:%S",
                         time.localtime(Path(p).stat().st_mtime))


def corridas_del_log(ruta):
    """Devuelve [{'casos': {wid: 'ok'|'error...'}}] una entrada por corrida.

    El harness NO registra los reintentos internos (hasta 3 por llamada, sin
    rastro). Lo que sí queda es cuántas veces una ventana se volvió a lanzar
    en corridas posteriores: eso es lo que se cuenta aquí.
    """
    corridas = []
    for ln in Path(ruta).read_text(encoding="utf-8", errors="replace").splitlines():
        if "por juzgar" in ln:
            corridas.append({})
            continue
        m = _LINEA.match(ln)
        if m and corridas:
            wid, cola = m.group(3), m.group(5).strip()
            malo = ("HTTP" in cola or "error" in cola.lower()
                    or cola.startswith("None None None"))
            corridas[-1][wid] = cola if malo else "ok"
    return corridas


def main():
    DEST.mkdir(parents=True, exist_ok=True)

    verdad_doc = json.loads((CB / "verdad_v43_firmada.json").read_text("utf-8"))
    verdad = verdad_doc["veredictos"]
    previa = json.loads(
        (CB / "veredictos_isaac_2026-08-10.json").read_text("utf-8"))
    pool = {w["window_id"]: w for w in json.loads(
        (RAIZ / "scratchpad/bateria_v43_pool.json").read_text("utf-8"))["windows"]}

    # ---- lote y fecha de firma por caso -------------------------------------
    lote_de, fecha_de = {}, {}
    for n in (1, 2, 3):
        p = CB / f"firmas_v43/lote{n}.json"
        for wid in json.loads(p.read_text("utf-8"))["veredictos"]:
            lote_de[wid] = n
            fecha_de[wid] = mtime(p)

    # ---- verdad.csv ---------------------------------------------------------
    cols = ["case_id", "clase", "decidible", "frame", "video", "fps", "t0_s",
            "frame_en_tira_aprox", "vista", "tier", "fecha_firma", "lote",
            "reclasificaciones"]
    filas, reclas = [], 0
    for wid, clase in sorted(verdad.items()):
        o = pool[wid]["origen"]
        t0 = max(0.0, o["frame"] / o["fps"] - VERSION["ventana_s"] / 2)
        en_tira = round((o["frame"] / o["fps"] - t0) * VERSION["fps_tira"]) + 1
        antes = previa["veredictos"].get(wid)
        hist = ""
        if antes and antes != clase:
            hist = (f"{previa['fecha'][:10]} ventana 3s: {antes} -> "
                    f"{verdad_doc['fecha']} ventana 5s: {clase}")
            reclas += 1
        elif antes is None:
            hist = "sin firma previa"
        filas.append({
            "case_id": wid, "clase": clase,
            "decidible": "si" if clase in ("JUEGO", "CHATARRA") else "no",
            "frame": o["frame"], "video": o["video"], "fps": o["fps"],
            "t0_s": f"{t0:.3f}", "frame_en_tira_aprox": min(en_tira, 20),
            "vista": o["vista"], "tier": o["tier"],
            "fecha_firma": fecha_de.get(wid, ""), "lote": lote_de.get(wid, ""),
            "reclasificaciones": hist,
        })
    with (DEST / "verdad.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(filas)

    # ---- dictamenes.jsonl ---------------------------------------------------
    extras, n_lineas, por_juez = set(), 0, {}
    with (DEST / "dictamenes.jsonl").open("w", encoding="utf-8") as f:
        for slug, meta in JUECES.items():
            ruta = RAIZ / f"out/scout_20260712_p1/careo_frames_{slug}_v43.json"
            casos = json.loads(ruta.read_text("utf-8"))["casos"]
            corridas = corridas_del_log(RAIZ / meta["log"])
            ok = 0
            for wid in sorted(verdad):
                d = casos.get(wid)
                if d is None:
                    continue
                dictamen = {k: v for k, v in d.items()
                            if k not in INSTRUMENTACION and k != "error"}
                extras |= set(dictamen) - {
                    "contact", "frame_del_toque", "rally_vivo", "contact_type",
                    "action", "visibility", "description"}
                # corridas anteriores en las que esta ventana falló
                previos = [c[wid] for c in corridas[:-1]
                           if c.get(wid, "ok") != "ok"] if len(corridas) > 1 else []
                estado = "error" if "error" in d else "ok"
                ok += estado == "ok"
                f.write(json.dumps({
                    "case_id": wid,
                    "juez": meta["juez"],
                    "modelo_id": slug,
                    "papel": meta["papel"],
                    "endpoint": meta["endpoint"],
                    "endpoint_procedencia": meta["endpoint_procedencia"],
                    "version": VERSION,
                    "corrida_fecha": mtime(ruta),
                    "estado": estado,
                    "error": d.get("error"),
                    "dictamen": dictamen if estado == "ok" else None,
                    "prompt_tokens": d.get("prompt_tokens"),
                    "latencia_ms": d.get("ms"),
                    "cost_usd": d.get("cost"),
                    "modalidad_ciego": bool(d.get("CIEGO")),
                    "reintentos": {
                        "intra_llamada": None,
                        "corridas_fallidas_previas": len(previos),
                        "motivos_previos": previos,
                        "_nota": ("intra_llamada no se registró: el harness "
                                  "reintenta hasta 3 veces ante 429/5xx/red "
                                  "sin dejar rastro por ventana"),
                    },
                }, ensure_ascii=False) + "\n")
                n_lineas += 1
            por_juez[meta["juez"]] = (ok, len(casos))

    # ---- fotogramas sueltos -------------------------------------------------
    fdir = DEST / "frames"
    if fdir.exists():
        shutil.rmtree(fdir)
    fdir.mkdir()
    sueltos = []
    for papel, wid in CASOS.items():
        for src in sorted((FRAMES / wid).glob("f*.jpg")):
            # nombre autoexplicativo: sueltos en una subida no conservan carpeta
            dst = fdir / f"{papel}__{wid}__{src.name}"
            shutil.copy2(src, dst)
            sueltos.append(dst)
    dim = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", str(sueltos[0])],
        capture_output=True, text=True).stdout.strip()

    print(f"verdad.csv        {len(filas)} casos · {reclas} reclasificados")
    print(f"dictamenes.jsonl  {n_lineas} lineas ({len(JUECES)} jueces)")
    for j, (ok, tot) in por_juez.items():
        print(f"                  {j}: {ok}/{tot} ok")
    print(f"frames/           {len(sueltos)} sueltos · {dim} · "
          f"{sum(p.stat().st_size for p in sueltos)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
