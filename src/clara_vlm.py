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
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3-pro")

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

def subir_y_esperar(client, ruta_video):
    """Sube el clip a Files API y espera a que quede ACTIVE."""
    print(f"[1/3] Subiendo {ruta_video.name} ...")
    archivo = client.files.upload(file=str(ruta_video))

    # El video entra en PROCESSING; hay que esperar antes de usarlo.
    while archivo.state.name == STATE_PROCESSING:
        print("      procesando en el servidor...")
        time.sleep(2)
        archivo = client.files.get(name=archivo.name)

    if archivo.state.name == STATE_FAILED:
        raise RuntimeError("Gemini no pudo procesar el video (estado FAILED).")

    print("      listo (ACTIVE).")
    return archivo


def analizar(client, archivo):
    """Manda el clip + prompt y devuelve el dict de scouting."""
    print(f"[2/3] Analizando con {MODEL} ...")
    try:
        respuesta = client.models.generate_content(
            model=MODEL,
            contents=[archivo, PROMPT],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=TEMPERATURE,
            ),
        )
    except Exception as e:
        msg = str(e)
        if any(s in msg.lower() for s in ("not found", "404", "permission",
                                          "model", "invalid")):
            # El modelo configurado no existe / no está habilitado para esta
            # API key (los nombres cambian; el Pro suele requerir billing).
            raise SystemExit(
                f"[clara_vlm] ✗ Gemini rechazó el modelo '{MODEL}': {msg[:300]}\n"
                "  Revisa el nombre vigente en AI Studio "
                "(https://aistudio.google.com) y pásalo con --model o la "
                "variable GEMINI_MODEL. Para probar gratis suele servir un "
                "modelo Flash; los Pro requieren billing.")
        raise

    texto = (respuesta.text or "").strip()
    # Cinturon de seguridad por si el modelo envuelve en ```json
    if texto.startswith("```"):
        texto = texto.strip("`")
        texto = texto[texto.find("{"): texto.rfind("}") + 1]

    try:
        return json.loads(texto)
    except json.JSONDecodeError:
        print("      [aviso] no se pudo parsear como JSON; guardo el texto crudo.")
        return {"_raw": texto, "_error": "respuesta no fue JSON valido"}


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
        scouting = analizar(client, archivo)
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
