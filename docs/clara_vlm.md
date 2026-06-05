# CLARA-VLM · Guía de setup y uso

Rama de percepción semántica de LUCÍA. Lee video de partidos rivales con
Gemini y devuelve scouting estructurado (JSON). Corre independiente de la
rama CV de CLARA — no necesita YOLO, homografía ni la calibración.

---

## 1. Instalar el SDK

Una sola vez, dentro de tu entorno de `C:\chispas-vision`:

```
pip install google-genai
```

---

## 2. Sacar la API key

1. Entra a **aistudio.google.com** e inicia sesión con tu cuenta de Google.
2. Barra izquierda → **Get API key**.
3. **Create API key** (proyecto: Default Gemini Project está bien).
4. Copia la key completa (empieza con `AIza...`). Guárdala como contraseña.

---

## 3. Poner la key como variable de entorno

El SDK la detecta sola si se llama `GEMINI_API_KEY`.

**CMD:**
```
set GEMINI_API_KEY=AIza...tu_key
```

**PowerShell (solo esta terminal):**
```
$env:GEMINI_API_KEY="AIza...tu_key"
```

**PowerShell (PERMANENTE, recomendado — igual que OLLAMA_API_KEY):**
```
setx GEMINI_API_KEY "AIza...tu_key"
```
> Con `setx` queda a nivel Usuario y sobrevive reinicios; las terminales ya
> abiertas no la ven (abre una nueva).

---

## 4. El detalle de modelos (importante)

Desde **abril 2026 los modelos Pro están detrás de facturación.** El script
usa `gemini-3-pro-preview` por default (verificado contra la API: el ID
`gemini-3-pro` a secas NO existe), que pide billing activado.

- **Gratis para probar:** corre con un modelo **Flash** pasándolo con
  `--model`. Verificado en vivo: `--model gemini-2.5-flash --fps 5
  --media-res high` analizó un clip real de 79 s con scouting útil
  (equipos, atacante principal, dorsales). Lee menos fino que Pro pero
  arranca sin pagar.
- **Pro de verdad:** activa billing en Google Cloud. El video gasta tokens
  pero un clip de pocos minutos es barato. Es el bueno para scouting serio.

Recomendación: empieza con Flash gratis, evalúa la calidad, y si te quedas
corto activas billing para Pro.

---

## 5. Correr el análisis

Estructura básica:

```
python clara_vlm.py <video> [opciones]
```

Ejemplo gratis con Flash:

```
python clara_vlm.py clip_rival.mp4 --equipo "Aguilas Sub-14" --model NOMBRE-FLASH
```

Ejemplo con Pro (billing activo):

```
python clara_vlm.py clip_rival.mp4 --equipo "Aguilas Sub-14"
```

### Banderas

| Bandera | Para qué |
|---|---|
| `--equipo "Nombre"` | Etiqueta el rival en el reporte |
| `--out ruta.json` | Dónde guardar el JSON (default: `<video>_scouting.json`) |
| `--model nombre` | Cambia el modelo Gemini (úsalo para Flash; también vale la variable `GEMINI_MODEL`) |
| `--conservar` | NO borra el clip del servidor al terminar |
| `--fps N` | Frames/seg que Gemini MUESTREA (default de Google: 1). El vóley es rápido: `--fps 5` lee mejor saques/remates (~5x tokens) |
| `--desde S` / `--hasta S` | Analizar solo un tramo (segundos) sin recortar el archivo |
| `--media-res low\|medium\|high` | Resolución por frame; `high` lee mejor dorsales/balón (más tokens) |

---

## 6. Qué sale

Un JSON con envoltorio para fusión en LUCÍA:

```
{
  "source": "CLARA-VLM",
  "clip_id": "...",
  "metadata": { equipo, video, model, fecha },
  "scouting": {
    resumen_general, saque, recepcion, armado, ataque,
    bloqueo, defensa_campo, rotaciones,
    jugadoras_a_neutralizar, jugadoras_a_atacar,
    recomendaciones_tacticas, limitaciones
  }
}
```

Cada bloque trae un campo **`confianza`** (alta/media/baja). De un solo clip
Gemini infiere, no certifica — por eso marca su nivel de certeza y hay un
bloque `limitaciones`. No te confíes de una lectura sacada de 3 minutos.

---

## 7. Si algo falla

**"Falta GEMINI_API_KEY"**
La variable no está puesta o abriste una terminal nueva. Vuelve al paso 3.

**Error 429 / rate limit / permiso denegado en Pro**
Free tier topado, o estás pidiendo Pro sin billing. Cambia a Flash con
`--model`, o activa facturación.

**El video queda en estado FAILED**
Formato problemático. Conviértelo a mp4 (H.264) y reintenta.

**"no se pudo parsear como JSON"**
El script guarda la respuesta cruda en `_raw`. Pásamela y ajustamos el prompt.

**Se llena la cuota (20 GB por proyecto)**
Los archivos se autoborran en 48 h. El script ya los borra al terminar salvo
que uses `--conservar`. No abuses de esa bandera.

---

## 8. Ajustes de muestreo (YA disponibles)

- **Muestreo de fps:** Gemini muestrea a 1 fps por default; con `--fps 5` ve
  la técnica de saques/remates (un contacto dura <1s). Implementado vía
  `VideoMetadata`.
- **Resolución de media:** `--media-res high` para leer mejor dorsales y
  balón, a cambio de más tokens.
- **Tramos:** `--desde 30 --hasta 90` analiza solo ese rango sin recortar el
  archivo con ffmpeg.

Receta sugerida para un clip corto de scouting serio:
```
python src/clara_vlm.py clip.mp4 --equipo "Rival" --fps 5 --media-res high
```

---

## 9. El mapa completo

| Pieza | Estado | Qué hace |
|---|---|---|
| CLARA-CV | Maduro (v0.8.1), trabado en auto-calibración | Mide preciso: metros, trayectoria, heatmaps |
| CLARA-VLM | Listo para correr | Lee el juego: tendencias, patrones, debilidades |
| LUCÍA | Por construir | Fusiona ambos por `clip_id` y arma el reporte |

**Próximos pasos:**
1. Correr CLARA-VLM en un clip rival real → revisar el JSON.
2. Afinar el prompt con esa salida real.
3. Pasar el esquema JSON de `clara.py` para diseñar la fusión en LUCÍA.
