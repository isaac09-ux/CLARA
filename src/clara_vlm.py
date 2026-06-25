"""
CLARA-VLM  ·  Capa de percepcion semantica de LUCIA
====================================================
Rama complementaria a la rama CV de CLARA (YOLO + ByteTrack + homografia).

Mientras la rama CV mide con precision (coordenadas en metros, trayectoria
del balon, heatmaps), esta rama usa Gemini para LEER el juego: tendencias,
patrones, debilidades. Scouting amplio de un clip de partido rival.

Salida: JSON estructurado, pensado para que LUCIA lo fusione con el JSON
metrico que ya produce CLARA-CV.

Uso:
    python clara_vlm.py clip_rival.mp4 --equipo "Aguilas Sub-14" --out scouting.json

Requisitos:
    pip install google-genai
    set GEMINI_API_KEY=tu_api_key      (Windows CMD)
    $env:GEMINI_API_KEY="tu_api_key"   (PowerShell)

La API key se saca gratis en https://aistudio.google.com
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime, timezone

try:
    from google import genai
    from google.genai import types
except ImportError:
    sys.exit("Falta el SDK. Corre:  pip install google-genai")


# --------------------------------------------------------------------------
# Configuracion
# --------------------------------------------------------------------------

# Modelo. Si cambia el nombre, verificalo en AI Studio. Override sin tocar
# código: variable de entorno GEMINI_MODEL (o el flag --model, que gana).
# Para razonamiento tactico conviene el Pro sobre el Flash.
# VERIFICADO contra la API (2026-06): 'gemini-3-pro' a secas NO existe; el ID
# real es 'gemini-3-pro-preview' (y requiere billing — sin billing usa un
# Flash: gemini-2.5-flash funcionó bien con --fps 5 --media-res high).
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3-pro-preview")

# Temperatura baja = lecturas mas consistentes y aterrizadas, menos invento.
TEMPERATURE = 0.2

# Estados del archivo en Files API mientras Google lo procesa.
STATE_PROCESSING = "PROCESSING"
STATE_FAILED = "FAILED"


# --------------------------------------------------------------------------
# Prompt de scouting (espectro amplio)
# --------------------------------------------------------------------------

PROMPT = """Eres un scout profesional de voleibol con ojo tactico de alto nivel.
Vas a analizar este clip de un partido de un equipo RIVAL. Tu trabajo es
detectar todo lo que sirva para enfrentarlos: tendencias, patrones y
debilidades explotables.

REGLAS CRITICAS:
- Reporta SOLO lo que se observa en el video. No inventes.
- Si algo no se alcanza a ver en este clip, escribe "no observable".
- Cada bloque lleva un campo "confianza" con valor "alta", "media" o "baja"
  segun cuanta evidencia viste. Un solo clip casi nunca da confianza alta.
- Identifica jugadoras por su numero de dorsal cuando sea legible.
- Se concreto y accionable, no genérico.

Responde UNICAMENTE con un objeto JSON valido, sin texto adicional, sin
markdown, con esta estructura exacta:

{
  "resumen_general": "lectura global: estilo de juego, nivel aparente, ritmo, mentalidad/energia visible",
  "saque": {
    "tipos_observados": ["flotado", "potencia con salto", "etc"],
    "tendencias": "a que zonas sacan, cruzado vs paralelo, agresividad, nivel de riesgo",
    "jugadoras_clave": [{"dorsal": "7", "observacion": "...", "confianza": "media"}],
    "zonas_objetivo": "que zonas de recepcion buscan atacar con el saque",
    "confianza": "media"
  },
  "recepcion": {
    "formacion": "como se paran a recibir",
    "calidad_general": "buena/irregular/debil y por que",
    "eslabon_debil": "que jugadora o que zona recibe peor",
    "confianza": "media"
  },
  "armado": {
    "tendencias_distribucion": "como reparte el balon la armadora",
    "posicion_preferida": "a que posicion pone mas (punta/zaguera/central/zaga)",
    "bajo_presion": "que hace cuando la recepcion es mala",
    "tempo": "rapido / lento / variado",
    "telegrafia": "anticipa o cantonea hacia donde va a poner?",
    "confianza": "media"
  },
  "ataque": {
    "rematadoras_principales": [{"dorsal": "...", "observacion": "...", "confianza": "media"}],
    "zonas_preferidas": "desde donde atacan mas",
    "tipos_golpe": "diagonal, linea, finta, bloqueo-out",
    "opcion_primaria": "a quien buscan en momento clave",
    "confianza": "media"
  },
  "bloqueo": {
    "timing": "llegan tarde/a tiempo, saltan bien?",
    "formacion": "individual / doble / triple, como se organizan",
    "huecos": "donde quedan espacios explotables",
    "confianza": "media"
  },
  "defensa_campo": {
    "cobertura": "como defienden detras del bloqueo",
    "zonas_vulnerables": "donde cae mas el balon sin defensa",
    "confianza": "media"
  },
  "rotaciones": {
    "mas_fuerte": "en que rotacion se ven mas solidas",
    "mas_debil": "en que rotacion sufren",
    "observaciones": "patrones por rotacion",
    "confianza": "baja"
  },
  "jugadoras_a_neutralizar": [
    {"dorsal": "...", "razon": "por que es peligrosa", "como": "como anularla"}
  ],
  "jugadoras_a_atacar": [
    {"dorsal": "...", "razon": "por que es el eslabon debil a explotar"}
  ],
  "recomendaciones_tacticas": [
    "acciones concretas para enfrentar a este equipo"
  ],
  "limitaciones": "que NO se pudo evaluar en este clip y advertencias de confianza"
}"""


# --------------------------------------------------------------------------
# Logica
# --------------------------------------------------------------------------

# Files API: límite duro por archivo. Pre-chequear evita subir gigas para
# fallar al final (un partido completo en 4K se pasa fácil).
MAX_FILE_GB = 2.0
# Tope de espera del procesamiento del lado de Google (un loop infinito si
# Files API se atora en PROCESSING era el modo de fallo anterior).
MAX_WAIT_S = 15 * 60


def subir_y_esperar(client, ruta_video):
    """Sube el clip a Files API y espera a que quede ACTIVE."""
    gb = ruta_video.stat().st_size / 1e9
    if gb > MAX_FILE_GB:
        raise SystemExit(
            f"[clara_vlm] ✗ {ruta_video.name} pesa {gb:.1f} GB y Files API "
            f"acepta máx {MAX_FILE_GB:.0f} GB por archivo. Recorta el clip "
            "(ffmpeg -ss ... -t ...) o usa --desde/--hasta sobre un archivo "
            "más chico.")
    print(f"[1/3] Subiendo {ruta_video.name} ({gb*1000:.0f} MB)...")
    archivo = client.files.upload(file=str(ruta_video))

    # El video entra en PROCESSING; hay que esperar antes de usarlo.
    t0 = time.monotonic()
    while archivo.state.name == STATE_PROCESSING:
        if time.monotonic() - t0 > MAX_WAIT_S:
            raise SystemExit(
                f"[clara_vlm] ✗ Files API lleva >{MAX_WAIT_S//60} min en "
                "PROCESSING — reintenta más tarde o convierte el video a "
                "mp4 H.264.")
        print("      procesando en el servidor...")
        time.sleep(2)
        try:
            archivo = client.files.get(name=archivo.name)
        except Exception as e:   # transitorio de red: reintentar el poll
            print(f"      (poll falló: {e}; reintento)")

    if archivo.state.name == STATE_FAILED:
        raise RuntimeError("Gemini no pudo procesar el video (estado FAILED).")

    print("      listo (ACTIVE).")
    return archivo


def construir_contents(archivo, prompt, fps=None, desde=None, hasta=None):
    """Arma el `contents` para generate_content.

    Sin opciones de video devuelve [archivo, prompt] (el File directo: el SDK
    lo convierte en file_data). Con fps/desde/hasta construye el Part explícito
    con VideoMetadata — ÚNICA forma de controlar el muestreo:
      - fps: Gemini muestrea a 1 fps por default; el vóley es rápido (un
        saque/remate dura <1s) y a 1 fps la técnica se pierde. 5 fps es un
        buen punto para clips cortos (sube tokens ~5x).
      - desde/hasta: offsets en SEGUNDOS para analizar solo un tramo sin
        recortar con ffmpeg.
    El video va ANTES del texto (recomendación de Google para video único).
    """
    if fps is None and desde is None and hasta is None:
        return [archivo, prompt]
    vm = types.VideoMetadata(
        fps=fps,
        start_offset=(f"{desde}s" if desde is not None else None),
        end_offset=(f"{hasta}s" if hasta is not None else None),
    )
    parte_video = types.Part(
        file_data=types.FileData(file_uri=archivo.uri,
                                 mime_type=archivo.mime_type),
        video_metadata=vm,
    )
    return [parte_video, prompt]


def _scouting_schema():
    """Pydantic v2 que ESPEJA PROMPT (para `response_schema` de Gemini).

    Lazy + guarded: pydantic viene con google-genai, pero si por lo que sea no
    está, devolvemos None y seguimos solo con response_mime_type (igual que antes).
    Todos los campos son Optional → schema permisivo (un clip rara vez llena todo);
    la decodificación restringida sí fija la FORMA y el enum de `confianza`.
    """
    try:
        from typing import List, Optional, Literal
        from pydantic import BaseModel
    except Exception:
        return None

    Conf = Literal["alta", "media", "baja"]

    class _JugObs(BaseModel):
        dorsal: Optional[str] = None
        observacion: Optional[str] = None
        confianza: Optional[Conf] = None

    class _Saque(BaseModel):
        tipos_observados: Optional[List[str]] = None
        tendencias: Optional[str] = None
        jugadoras_clave: Optional[List[_JugObs]] = None
        zonas_objetivo: Optional[str] = None
        confianza: Optional[Conf] = None

    class _Recepcion(BaseModel):
        formacion: Optional[str] = None
        calidad_general: Optional[str] = None
        eslabon_debil: Optional[str] = None
        confianza: Optional[Conf] = None

    class _Armado(BaseModel):
        tendencias_distribucion: Optional[str] = None
        posicion_preferida: Optional[str] = None
        bajo_presion: Optional[str] = None
        tempo: Optional[str] = None
        telegrafia: Optional[str] = None
        confianza: Optional[Conf] = None

    class _Ataque(BaseModel):
        rematadoras_principales: Optional[List[_JugObs]] = None
        zonas_preferidas: Optional[str] = None
        tipos_golpe: Optional[str] = None
        opcion_primaria: Optional[str] = None
        confianza: Optional[Conf] = None

    class _Bloqueo(BaseModel):
        timing: Optional[str] = None
        formacion: Optional[str] = None
        huecos: Optional[str] = None
        confianza: Optional[Conf] = None

    class _DefensaCampo(BaseModel):
        cobertura: Optional[str] = None
        zonas_vulnerables: Optional[str] = None
        confianza: Optional[Conf] = None

    class _Rotaciones(BaseModel):
        mas_fuerte: Optional[str] = None
        mas_debil: Optional[str] = None
        observaciones: Optional[str] = None
        confianza: Optional[Conf] = None

    class _Neutralizar(BaseModel):
        dorsal: Optional[str] = None
        razon: Optional[str] = None
        como: Optional[str] = None

    class _Atacar(BaseModel):
        dorsal: Optional[str] = None
        razon: Optional[str] = None

    class _Scouting(BaseModel):
        resumen_general: Optional[str] = None
        saque: Optional[_Saque] = None
        recepcion: Optional[_Recepcion] = None
        armado: Optional[_Armado] = None
        ataque: Optional[_Ataque] = None
        bloqueo: Optional[_Bloqueo] = None
        defensa_campo: Optional[_DefensaCampo] = None
        rotaciones: Optional[_Rotaciones] = None
        jugadoras_a_neutralizar: Optional[List[_Neutralizar]] = None
        jugadoras_a_atacar: Optional[List[_Atacar]] = None
        recomendaciones_tacticas: Optional[List[str]] = None
        limitaciones: Optional[str] = None

    return _Scouting


def analizar(client, archivo, fps=None, desde=None, hasta=None, media_res=None):
    """Manda el clip + prompt y devuelve el dict de scouting.

    media_res: 'low'|'medium'|'high' — resolución con que Gemini mira cada
    frame. 'high' lee mejor dorsales y el balón a cambio de más tokens.
    """
    print(f"[2/3] Analizando con {MODEL}"
          + (f" (fps={fps})" if fps else "")
          + (f" [{desde or 0}s-{hasta or 'fin'}s]" if (desde or hasta) else "")
          + (f" (media={media_res})" if media_res else "") + " ...")
    cfg = dict(response_mime_type="application/json", temperature=TEMPERATURE)
    # response_schema (Pydantic): fija la FORMA del JSON con decodificación
    # restringida. Lazy/guarded; si pydantic falta seguimos solo con
    # response_mime_type (comportamiento previo). El fallback _raw se conserva.
    schema = _scouting_schema()
    if schema is not None:
        cfg["response_schema"] = schema
    if media_res:
        cfg["media_resolution"] = getattr(
            types.MediaResolution, f"MEDIA_RESOLUTION_{media_res.upper()}")
    respuesta = None
    for intento in range(3):
        try:
            respuesta = client.models.generate_content(
                model=MODEL,
                contents=construir_contents(archivo, PROMPT, fps, desde, hasta),
                config=types.GenerateContentConfig(**cfg),
            )
            break
        except Exception as e:
            msg = str(e)
            low = msg.lower()
            # Clasificar el error ANTES de adivinar (medido en vivo): un 503
            # de "high demand" contiene la palabra 'model' y el matcher viejo
            # lo etiquetaba como "modelo rechazado". Un 503 se REINTENTA.
            if "503" in low or "unavailable" in low or "high demand" in low:
                if intento < 2:
                    espera = 20 * (intento + 1)
                    print(f"      503 (demanda alta) — reintento en {espera}s "
                          f"({intento + 2}/3)...")
                    time.sleep(espera)
                    continue
                raise SystemExit(
                    "[clara_vlm] ✗ Gemini saturado (503) tras 3 intentos. "
                    "Reintenta en unos minutos o cambia de modelo con --model.")
            if "429" in low or "resource_exhausted" in low or "quota" in low:
                raise SystemExit(
                    f"[clara_vlm] ✗ Cuota agotada para '{MODEL}' (429): "
                    f"{msg[:200]}\n  Los modelos Pro requieren billing. "
                    "Gratis: usa un Flash (--model gemini-2.5-flash) o espera "
                    "a que la cuota se reinicie.")
            if any(s in low for s in ("not found", "404", "permission",
                                      "invalid")):
                # El modelo configurado no existe / no está habilitado para
                # esta API key (los nombres cambian).
                raise SystemExit(
                    f"[clara_vlm] ✗ Gemini rechazó el modelo '{MODEL}': "
                    f"{msg[:300]}\n  Revisa el nombre vigente en AI Studio "
                    "(https://aistudio.google.com) y pásalo con --model o la "
                    "variable GEMINI_MODEL. Para probar gratis suele servir "
                    "un modelo Flash; los Pro requieren billing.")
            raise

    texto = (respuesta.text or "").strip()
    if not texto:
        # Respuesta vacía: casi siempre safety/finish_reason — decir POR QUÉ
        # en vez de guardar un _raw vacío sin pista.
        detalle = {}
        try:
            cand = (respuesta.candidates or [None])[0]
            if cand is not None:
                detalle["finish_reason"] = str(getattr(cand, "finish_reason", None))
            detalle["prompt_feedback"] = str(getattr(respuesta, "prompt_feedback", None))
        except Exception:
            pass
        print(f"      [aviso] respuesta vacía de Gemini — {detalle}")
        return {"_raw": "", "_error": "respuesta vacia", **detalle}
    # Cinturon de seguridad por si el modelo envuelve en ```json
    if texto.startswith("```"):
        texto = texto.strip("`")
        texto = texto[texto.find("{"): texto.rfind("}") + 1]

    try:
        obj = json.loads(texto)
    except json.JSONDecodeError:
        print("      [aviso] no se pudo parsear como JSON; guardo el texto crudo.")
        return {"_raw": texto, "_error": "respuesta no fue JSON valido"}
    # response_schema fija la FORMA, pero un JSON schema-válido aún puede traer un
    # valor fuera de rango (p.ej. confianza="moderada"). Validamos el VALOR; si
    # falla NO descartamos el scouting (es el análisis del coach): lo devolvemos
    # anotado con _schema_error para que clara_drift / inspección lo detecten.
    if schema is not None and isinstance(obj, dict):
        try:
            schema.model_validate(obj)
        except Exception as e:
            obj["_schema_error"] = str(e)[:300]
    return obj


def main():
    ap = argparse.ArgumentParser(
        description="CLARA-VLM: scouting semantico de un clip rival con Gemini."
    )
    ap.add_argument("video", help="Ruta al clip de video (mp4, mov, etc.)")
    ap.add_argument("--equipo", default="rival desconocido",
                    help="Nombre del equipo rival (para etiquetar el reporte).")
    ap.add_argument("--out", default=None,
                    help="Ruta de salida del JSON. Por defecto: <video>_scouting.json")
    ap.add_argument("--model", default=None,
                    help="Sobrescribe el modelo Gemini a usar.")
    ap.add_argument("--conservar", action="store_true",
                    help="No borra el archivo del servidor al terminar.")
    ap.add_argument("--fps", type=float, default=None,
                    help="Frames por segundo que Gemini MUESTREA del video "
                         "(default de Google: 1). El vóley es rápido: 5 lee "
                         "mejor saques/remates a cambio de ~5x tokens.")
    ap.add_argument("--desde", type=float, default=None, metavar="SEG",
                    help="Analizar solo desde este segundo (sin recortar "
                         "el archivo)")
    ap.add_argument("--hasta", type=float, default=None, metavar="SEG",
                    help="Analizar solo hasta este segundo")
    ap.add_argument("--media-res", choices=["low", "medium", "high"],
                    default=None,
                    help="Resolución con la que Gemini mira cada frame. "
                         "'high' lee mejor dorsales/balón (más tokens).")
    args = ap.parse_args()

    global MODEL
    if args.model:
        MODEL = args.model

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("Falta GEMINI_API_KEY en las variables de entorno.")

    ruta_video = Path(args.video)
    if not ruta_video.exists():
        sys.exit(f"No encuentro el video: {ruta_video}")

    ruta_salida = Path(args.out) if args.out else \
        ruta_video.with_name(ruta_video.stem + "_scouting.json")

    client = genai.Client(api_key=api_key)

    archivo = subir_y_esperar(client, ruta_video)
    try:
        scouting = analizar(client, archivo, fps=args.fps,
                            desde=args.desde, hasta=args.hasta,
                            media_res=args.media_res)
    finally:
        # El archivo se autoborra en 48h, pero limpiarlo mantiene libre
        # la cuota de 20 GB por proyecto.
        if not args.conservar:
            try:
                client.files.delete(name=archivo.name)
            except Exception:
                pass

    # Envoltorio compatible con la fusion en LUCIA
    salida = {
        "source": "CLARA-VLM",
        "clip_id": ruta_video.stem,
        "metadata": {
            "equipo_rival": args.equipo,
            "video": ruta_video.name,
            "model": MODEL,
            "generado": datetime.now(timezone.utc).isoformat(),
        },
        "scouting": scouting,
    }

    print(f"[3/3] Guardando reporte en {ruta_salida.name} ...")
    with open(ruta_salida, "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=2)

    # Resumen rapido en consola
    resumen = scouting.get("resumen_general", "(sin resumen)")
    print("\n" + "=" * 60)
    print(f"RIVAL: {args.equipo}")
    print("-" * 60)
    print(resumen)
    print("=" * 60)
    print(f"\nReporte completo en: {ruta_salida}")


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    main()
