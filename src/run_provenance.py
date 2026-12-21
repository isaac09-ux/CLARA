"""run_provenance.py — bloque `run`: bajo qué RÉGIMEN se produjo un enriched.

Orden de Isaac (2026-07-12): cada enriched.json declara todo lo necesario para
reproducir esa salida — identidad de la fuente (sha del VIDEO leído), del
código (commit git, sucio marcado), de la percepción (cada modelo con
checkpoint identificable + inference_resolution) y de la calibración
(artefacto, score del gate, visual_qc SIN default a true). `run_id` es el hash
determinista de todo: mismo régimen → mismo id.

REGLA DURA: si CUALQUIER campo no se puede determinar, se LANZA
RunProvenanceError y CLARA no escribe el enriched (exit non-zero). Nada de
NULL silencioso, nada de "desconocido", nada de default. Un enriched sin run
completo no debe existir. (Contraste deliberado con run_signature.py, que es
defensivo y nunca lanza: aquélla es telemetría best-effort; esto es contrato.)

Cero backfill: los enriched viejos no se tocan — se van a re-derivar.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))

# Versión del formato del enriched que este bloque acompaña. Se bumpea a mano
# cuando el esquema del enriched cambie de forma incompatible.
SCHEMA_VERSION_ENRICHED = "1.0"

# Etapas del pipeline que DEBEN declararse siempre. Una etapa que no corrió se
# registra explícitamente {"habilitado": False} — eso es un dato determinado
# (y un régimen distinto), no un faltante.
ETAPAS_REQUERIDAS = ("deteccion", "tracking", "ball", "pose", "ocr",
                     "calibracion")


class RunProvenanceError(RuntimeError):
    """Un campo del régimen no se pudo determinar. El mensaje SIEMPRE dice
    cuál(es) — es lo que el operador necesita para arreglar, no un stacktrace."""


def sha256_archivo(path):
    """sha256 hex completo de un archivo. Lanza RunProvenanceError si no existe
    (un régimen no puede apuntar a un archivo fantasma)."""
    p = Path(path)
    if not p.is_file():
        raise RunProvenanceError(
            f"[run] no puedo hashear {path!s}: no existe o no es archivo")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def commit_git():
    """Commit corto de CLARA; árbol sucio → 'abc1234-dirty'. Sin git/repo →
    respaldo por variable de entorno CLARA_GIT_SHA (contenedores sin .git);
    si tampoco existe → RunProvenanceError."""
    import os
    err = None
    sha = ""
    porcelain = ""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True,
            text=True, cwd=_HERE, timeout=10).stdout.strip()
        if sha:
            porcelain = subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True,
                text=True, cwd=_HERE, timeout=10).stdout.strip()
    except Exception as e:
        err = e
    if sha:
        return f"{sha}-dirty" if porcelain else sha
    env_sha = (os.environ.get("CLARA_GIT_SHA") or "").strip()
    if env_sha:
        return env_sha
    if err is not None:
        raise RunProvenanceError(
            f"[run] no puedo determinar el commit de CLARA (git falló: {err})")
    raise RunProvenanceError(
        "[run] no puedo determinar el commit de CLARA (¿no es repo git?)")


def sha256_state_dict(model):
    """Identidad ESTABLE de un checkpoint torch ya cargado: sha256 de los
    bytes de sus tensores (ordenados por nombre). Identifica los PESOS
    reales en memoria — inmune a renombres de archivo y cachés."""
    try:
        sd = model.state_dict()
        h = hashlib.sha256()
        for k in sorted(sd):
            h.update(k.encode())
            t = sd[k]
            if hasattr(t, "detach"):
                h.update(t.detach().cpu().contiguous().numpy().tobytes())
            else:
                h.update(str(t).encode())
        return h.hexdigest()[:16]
    except Exception as e:
        raise RunProvenanceError(
            f"[run] no puedo derivar identidad estable del checkpoint "
            f"({type(model).__name__}): {e}")


class RegistroRun:
    """Acumula el régimen mientras el pipeline carga; `bloque()` valida y
    emite. Cualquier hueco → RunProvenanceError con la lista exacta."""

    def __init__(self):
        self._fuente = None
        self._modelos = {}
        self._resolucion = None
        self._calibracion = None

    def fuente(self, video_leido, video_original=None, *,
               source_sha256=None, original_sha256=None):
        """El archivo que CLARA realmente LEYÓ (proxy SDR incluido). Si hubo
        original aparte (HDR), se registran ambos."""
        if source_sha256 is not None:
            if not Path(video_leido).is_file():
                raise RunProvenanceError(
                    f"[run] no puedo hashear {video_leido!s}: no existe o no es archivo")
            sha_leido = str(source_sha256)
        else:
            sha_leido = sha256_archivo(video_leido)
        f = {"source_video_path": str(video_leido),
             "source_video_sha256": sha_leido}
        if video_original is not None:
            if original_sha256 is not None:
                if not Path(video_original).is_file():
                    raise RunProvenanceError(
                        f"[run] no puedo hashear {video_original!s}: no existe o no es archivo")
                sha_orig = str(original_sha256)
            else:
                sha_orig = sha256_archivo(video_original)
            f["original_video_path"] = str(video_original)
            f["original_video_sha256"] = sha_orig
        self._fuente = f

    def modelo(self, etapa, nombre=None, habilitado=True, **identidad):
        """Declara una etapa. Deshabilitada: {'habilitado': False}. Habilitada:
        exige nombre + al menos un campo de identidad estable (checkpoint
        sha/version/revision) con valor no-None."""
        if not habilitado:
            self._modelos[etapa] = {"habilitado": False}
            return
        limpio = {k: v for k, v in identidad.items() if v is not None}
        if not nombre or not limpio:
            raise RunProvenanceError(
                f"[run] etapa '{etapa}' sin identidad estable "
                f"(nombre={nombre!r}, identidad={identidad!r}) — un checkpoint "
                "sin identidad NO se acepta")
        self._modelos[etapa] = {"habilitado": True, "nombre": nombre, **limpio}

    def resolucion(self, inference_resolution):
        if not inference_resolution:
            raise RunProvenanceError(
                "[run] inference_resolution indeterminada — es EL régimen "
                "(640 vs 960 cambió n_dorsales 8→6)")
        self._resolucion = int(inference_resolution)

    def calibracion(self, artefacto=None, gate_score=None, visual_qc=None,
                    habilitado=True):
        """artefacto = el cal.json realmente usado (se hashea); gate_score =
        métricas del gate geométrico; visual_qc SOLO true|false|None y None
        significa 'nadie miró' — JAMÁS se defaultea a true.
        habilitado=False registra explícitamente una corrida sin calibración
        (p.ej. modo scouting sin cal.json), produciendo un régimen distinto."""
        if not habilitado:
            self._calibracion = {"habilitado": False, "visual_qc": None}
            self.modelo("calibracion", habilitado=False)
            return
        if artefacto is None:
            raise RunProvenanceError(
                "[run] artefacto de calibración ausente (habilitado=True)")
        if visual_qc not in (True, False, None):
            raise RunProvenanceError(
                f"[run] visual_qc inválido: {visual_qc!r} (true|false|null)")
        if gate_score is None:
            raise RunProvenanceError(
                "[run] score del gate de calibración indeterminado")
        self._calibracion = {
            "artefacto": str(artefacto),
            "artefacto_sha256": sha256_archivo(artefacto),
            "gate_score": gate_score,
            "visual_qc": visual_qc,
        }
        # La calibración también es una etapa del pipeline (percepción).
        self.modelo("calibracion", nombre="homografia",
                    artefacto_sha256=self._calibracion["artefacto_sha256"])

    def bloque(self):
        """Valida TODO y devuelve el bloque `run` con su run_id determinista.
        Faltantes → RunProvenanceError con la lista completa (no de a uno)."""
        faltan = []
        if self._fuente is None:
            faltan.append("fuente (source_video_path/sha256)")
        if self._resolucion is None:
            faltan.append("inference_resolution")
        if self._calibracion is None:
            faltan.append("calibracion (artefacto/gate/visual_qc)")
        for etapa in ETAPAS_REQUERIDAS:
            if etapa not in self._modelos:
                faltan.append(f"modelo '{etapa}'")
        if faltan:
            raise RunProvenanceError(
                "[run] régimen INCOMPLETO, me niego a escribir el enriched. "
                "Faltó determinar: " + "; ".join(faltan))
        bloque = {
            "schema_version": SCHEMA_VERSION_ENRICHED,
            **self._fuente,
            "clara_commit": commit_git(),
            "modelos": {e: self._modelos[e] for e in sorted(self._modelos)},
            "inference_resolution": self._resolucion,
            "calibracion": self._calibracion,
        }
        canon = json.dumps(bloque, sort_keys=True, ensure_ascii=False,
                           default=str)
        bloque["run_id"] = hashlib.sha256(canon.encode()).hexdigest()[:16]
        return bloque
