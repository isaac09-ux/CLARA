"""Tests del bloque `run` (régimen de percepción, Isaac 2026-07-12).

El par determinista/divergente ES la definición viva de "régimen": mismo
todo → mismo run_id; cambiar SOLO inference_resolution → run_id distinto.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_provenance import (RegistroRun, RunProvenanceError,  # noqa: E402
                            sha256_archivo)


def _archivos(tmp_path):
    v = tmp_path / "video_sdr.mp4"
    v.write_bytes(b"frames de mentira pero con sha real")
    c = tmp_path / "cal.json"
    c.write_text('{"homography_matrix": "x"}')
    k = tmp_path / "pesos.pt"
    k.write_bytes(b"checkpoint de mentira")
    return v, c, k


def _registro(tmp_path, imgsz=960, visual_qc=None):
    v, c, k = _archivos(tmp_path)
    r = RegistroRun()
    r.fuente(v)
    r.resolucion(imgsz)
    r.modelo("deteccion", nombre="YOLO26m",
             checkpoint_sha256=sha256_archivo(k))
    r.modelo("tracking", nombre="ByteTrack (ultralytics)", version="8.4.0",
             config="bytetrack_clara.yaml")
    r.modelo("ball", nombre="VballNet", checkpoint_sha256=sha256_archivo(k))
    r.modelo("pose", habilitado=False)
    r.modelo("ocr", nombre="cascade(parseq+glm)",
             parseq={"hub": "baudm/parseq", "ckpt_sha256": "aa" * 8},
             glm={"modelo": "zai-org/GLM-OCR", "revision": "bb" * 20})
    r.calibracion(c, gate_score={"reprojection_error_px": 3.2},
                  visual_qc=visual_qc)
    return r


def test_mismo_regimen_mismo_run_id(tmp_path):
    """Correr dos veces sin cambiar NADA → mismo run_id."""
    a = _registro(tmp_path).bloque()
    b = _registro(tmp_path).bloque()
    assert a["run_id"] == b["run_id"]
    assert len(a["run_id"]) == 16


def test_cambiar_solo_inference_resolution_cambia_run_id(tmp_path):
    """El 640 vs 960 que nadie registró y cambió n_dorsales 8→6: ES un
    régimen distinto."""
    a = _registro(tmp_path, imgsz=640).bloque()
    b = _registro(tmp_path, imgsz=960).bloque()
    assert a["run_id"] != b["run_id"]
    assert a["inference_resolution"] == 640
    assert b["inference_resolution"] == 960


def test_regla_dura_campo_faltante_revienta(tmp_path):
    """Cualquier campo indeterminable → RunProvenanceError con la lista de
    QUÉ faltó. Nada de NULL silencioso."""
    v, c, k = _archivos(tmp_path)
    r = RegistroRun()
    r.fuente(v)
    r.resolucion(960)
    r.modelo("deteccion", nombre="YOLO26m",
             checkpoint_sha256=sha256_archivo(k))
    # faltan tracking, ball, pose, ocr y calibración
    with pytest.raises(RunProvenanceError) as e:
        r.bloque()
    msg = str(e.value)
    for falta in ("tracking", "ball", "pose", "ocr", "calibracion"):
        assert falta in msg


def test_checkpoint_sin_identidad_no_se_acepta(tmp_path):
    r = RegistroRun()
    with pytest.raises(RunProvenanceError, match="identidad"):
        r.modelo("deteccion", nombre="YOLO26m")          # sin sha/version
    with pytest.raises(RunProvenanceError, match="identidad"):
        r.modelo("ball", nombre="VballNet", checkpoint_sha256=None)


def test_visual_qc_null_es_nadie_miro_y_jamas_true(tmp_path):
    """Sin flag, visual_qc viaja null (nadie miró) — NO default a true. Un
    valor fuera de true|false|null revienta."""
    b = _registro(tmp_path, visual_qc=None).bloque()
    assert b["calibracion"]["visual_qc"] is None
    ok = _registro(tmp_path, visual_qc=True).bloque()
    assert ok["calibracion"]["visual_qc"] is True
    assert ok["run_id"] != b["run_id"]        # QC hecho ≠ nadie miró
    v, c, _ = _archivos(tmp_path)
    with pytest.raises(RunProvenanceError, match="visual_qc"):
        RegistroRun().calibracion(c, gate_score={}, visual_qc="si")


def test_video_fantasma_revienta(tmp_path):
    with pytest.raises(RunProvenanceError, match="no existe"):
        RegistroRun().fuente(tmp_path / "no_existe.mp4")


def test_commit_dirty_marcado():
    """El commit trae sufijo -dirty cuando el árbol está sucio (formato
    'abc123' o 'abc123-dirty' — nunca vacío, nunca None)."""
    from run_provenance import commit_git
    c = commit_git()
    assert c and (c.endswith("-dirty") or len(c) >= 7)


def test_commit_git_fallback_clara_git_sha_en_contenedor(monkeypatch):
    """Sin binario git / sin .git en contenedor, CLARA_GIT_SHA cubre proveniencia."""
    import run_provenance as rp
    monkeypatch.setattr(rp.subprocess, "run",
                        lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("no git")))
    monkeypatch.setenv("CLARA_GIT_SHA", "deadbeef")
    assert rp.commit_git() == "deadbeef"


def test_commit_git_falla_sin_git_ni_env(monkeypatch):
    """Sin git y sin CLARA_GIT_SHA sigue fallando duro con RunProvenanceError."""
    import run_provenance as rp
    monkeypatch.setattr(rp.subprocess, "run",
                        lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("no git")))
    monkeypatch.delenv("CLARA_GIT_SHA", raising=False)
    with pytest.raises(RunProvenanceError):
        rp.commit_git()


def test_calibracion_deshabilitada_scouting(tmp_path):
    """Sin cal.json (modo scouting), calibracion(habilitado=False) produce un
    régimen completo y un run_id distinto al de una corrida calibrada."""
    v, c, k = _archivos(tmp_path)
    cal_run = _registro(tmp_path).bloque()

    r = RegistroRun()
    r.fuente(v)
    r.resolucion(960)
    r.modelo("deteccion", nombre="YOLO26m",
             checkpoint_sha256=sha256_archivo(k))
    r.modelo("tracking", nombre="ByteTrack (ultralytics)", version="8.4.0",
             config="bytetrack_clara.yaml")
    r.modelo("ball", nombre="VballNet", checkpoint_sha256=sha256_archivo(k))
    r.modelo("pose", habilitado=False)
    r.modelo("ocr", nombre="cascade(parseq+glm)",
             parseq={"hub": "baudm/parseq", "ckpt_sha256": "aa" * 8},
             glm={"modelo": "zai-org/GLM-OCR", "revision": "bb" * 20})
    r.calibracion(habilitado=False)
    uncal_run = r.bloque()

    assert uncal_run["calibracion"] == {"habilitado": False, "visual_qc": None}
    assert uncal_run["modelos"]["calibracion"] == {"habilitado": False}
    assert uncal_run["run_id"] != cal_run["run_id"]

    with pytest.raises(RunProvenanceError, match="artefacto"):
        RegistroRun().calibracion(None, gate_score={}, visual_qc=None)


def test_contact_events_rechaza_scouting_sin_run(tmp_path):
    """La otra mitad de la regla dura: contact_events se niega a aceptar un
    scouting sin bloque run."""
    import json
    import contact_events
    s = tmp_path / "scouting_data.json"
    s.write_text(json.dumps({
        "fps": 30.0, "ball_track": [],
        "tracks": [{"id": 1, "samples_detail": []}]}))
    with pytest.raises(SystemExit, match="run"):
        contact_events.require_run_provenance(str(s))
