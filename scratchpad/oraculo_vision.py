# -*- coding: utf-8 -*-
"""oraculo_vision.py — ¿el modelo REALMENTE ve? (oráculo antes de lógica)

Motivo (2026-08-09, corrección de Isaac): qwen3.7-max es texto-only; gastarle
un examen de 22 ventanas de video es tirar tiempo. Antes de examinar a
CUALQUIER modelo en una batería visual hay que confirmar la modalidad.

Y hay una sospecha retroactiva: deepseek-v4-flash-0731 sacó 0/11/11 (cero
recall, especificidad 1.0) — el patrón EXACTO de un modelo que no ve la
imagen y contesta "no" por defecto. Si el linaje deepseek no acepta visión,
esa ficha no dice "máquina-de-NO en visión", dice "ciego que contestó".

Prueba: una imagen sintética con un dígito grande y una figura de color que
un modelo ciego no puede adivinar (1/10 x 1/6 de acertar ambos por azar).
Un modelo que ve, acierta; uno que no, falla o alucina.

Uso: oraculo_vision.py modelo1 [modelo2 ...]
"""
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw

KEY = os.environ["CAREO_API_KEY"]
URL = os.environ["CAREO_BASE_URL"] + "/chat/completions"
sys.stdout.reconfigure(encoding="utf-8")

# Verdad del oráculo: dígito 7 y un triángulo VERDE. Un ciego tiene que
# adivinar ambos (10 dígitos x 6 colores plausibles = ~1.7% de suerte).
DIGITO, COLOR, FIGURA = "7", "verde", "triangulo"


def imagen_prueba():
    im = Image.new("RGB", (640, 480), (245, 245, 245))
    d = ImageDraw.Draw(im)
    d.polygon([(480, 120), (580, 300), (380, 300)], fill=(20, 170, 60))
    # dígito grande dibujado a mano (sin depender de fuentes del sistema):
    # un "7" de trazos gruesos
    d.line([(90, 110), (290, 110)], fill=(15, 15, 15), width=34)
    d.line([(290, 110), (170, 400)], fill=(15, 15, 15), width=34)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    im.save("scratchpad/oraculo_vision.jpg")
    return base64.b64encode(buf.getvalue()).decode()


PROMPT = ('Mira la imagen. Responde SOLO este JSON: '
          '{"digito": "el numero grande que ves", '
          '"figura": "circulo|triangulo|cuadrado", '
          '"color_figura": "rojo|verde|azul|amarillo|negro|blanco"}')


def probar(modelo, b64):
    body = {"model": modelo, "temperature": 0.0, "max_tokens": 500,
            "messages": [{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": PROMPT}]}]}
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read())
        txt = (d["choices"][0]["message"]["content"] or "").strip()
        ms = int((time.time() - t0) * 1000)
        try:
            a = txt[txt.find("{"):]
            o = json.JSONDecoder().raw_decode(a)[0]
        except Exception:
            return f"RESPUESTA NO-JSON ({ms} ms): {txt[:120]}"
        aciertos = sum([
            str(o.get("digito", "")).strip() == DIGITO,
            str(o.get("figura", "")).lower().startswith(FIGURA[:5]),
            str(o.get("color_figura", "")).lower() == COLOR])
        ver = "VE" if aciertos == 3 else ("PARCIAL" if aciertos else "CIEGO")
        return f"{ver} {aciertos}/3 ({ms} ms) → {o}"
    except urllib.error.HTTPError as e:
        cuerpo = e.read()[:300].decode("utf-8", "replace")
        return f"HTTP {e.code}: {cuerpo}"
    except Exception as ex:
        return f"ERROR: {str(ex)[:200]}"


def main():
    b64 = imagen_prueba()
    print(f"oráculo: dígito {DIGITO} · {FIGURA} {COLOR} "
          f"(guardado en scratchpad/oraculo_vision.jpg)\n")
    for m in sys.argv[1:]:
        print(f"  {m:28s} {probar(m, b64)}", flush=True)


if __name__ == "__main__":
    main()
