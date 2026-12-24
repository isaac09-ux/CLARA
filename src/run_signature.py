"""run_signature.py — firma reproducible de una corrida de CLARA.

Captura QUÉ produjo un scouting_data.json: commit de git (+ si el árbol estaba
sucio), los modelos usados (ruta + hash + tamaño), los parámetros que mandan, y
las versiones de las libs que deciden el resultado. Sirve para dos cosas que el
pipeline hoy no registra:

  - **Reproducibilidad:** poder decir "este JSON salió del commit X con el modelo
    Y@umbral Z" meses después.
  - **Train-serve skew:** verificar que el ONNX que SIRVES es el que entrenaste
    (mismo hash), y cazar drift de recall entre corridas/gyms comparando firmas.

Todo es DEFENSIVO: ninguna función lanza. Una firma parcial (campos en None) es
mejor que tumbar un run de horas por un git/import que falló.
"""
import os
import hashlib
import subprocess

_HERE = os.path.dirname(os.path.abspath(__file__))


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def _git(*args):
    return _safe(lambda: (subprocess.run(
        ["git", *args], capture_output=True, text=True,
        cwd=_HERE, timeout=5).stdout or "").strip() or None)


def _file_sig(path):
    if not path:
        return None

    def f():
        p = str(path)
        if not os.path.exists(p):
            return {"path": p, "exists": False}
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return {"path": os.path.basename(p), "exists": True,
                "sha256_16": h.hexdigest()[:16], "bytes": os.path.getsize(p)}
    return _safe(f, {"path": str(path), "error": True})


def _lib_versions():
    out = {}
    for mod in ("onnxruntime", "numpy", "cv2", "torch", "ultralytics", "scipy"):
        out[mod] = _safe(lambda m=mod: getattr(__import__(m), "__version__", None))
    return out


def build_run_signature(models=None, params=None, timestamp=None):
    """Devuelve un dict-firma listo para clavar en scouting_data.json. Nunca lanza.

    models: {nombre: ruta_al_modelo}  (None se omiten)
    params: {clave: valor}            (umbral, stride, detector, …)
    timestamp: str ISO opcional (lo inyecta el llamador; si None, lo calcula).
    """
    if timestamp is None:
        timestamp = _safe(
            lambda: __import__("datetime").datetime.now().isoformat(timespec="seconds"))
    model_sigs = {}
    for name, path in (models or {}).items():
        sig = _file_sig(path)
        if sig is not None:
            model_sigs[name] = sig
    return {
        "timestamp": timestamp,
        "git_commit": _git("rev-parse", "--short", "HEAD") or os.environ.get("CLARA_GIT_SHA"),
        "git_dirty": _safe(lambda: bool(_git("status", "--porcelain"))),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "models": model_sigs,
        "params": dict(params or {}),
        "lib_versions": _lib_versions(),
        "python": _safe(lambda: __import__("platform").python_version()),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(build_run_signature(
        models={"self": __file__},
        params={"demo": True}), indent=2))
