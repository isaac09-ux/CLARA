# Hallazgo de Isaac (2026-08-09): qwen3.8-max YA NO ES PREVIEW.
# El catalogo del Token Plan lista `qwen3.8-max` (GA, created 2026-08-03) y
# ya NO lista `qwen3.8-max-preview` (sigue respondiendo = alias no
# documentado). Consecuencias:
#   1. El salto 17 -> 21 del 08-09 NO fue "el preview muto": fue el
#      LANZAMIENTO GA del 08-03. Causa fechada, no blanco movil.
#   2. Un GA SI es blanco fijo -> el candado "nada de coronas a un preview"
#      se levanta, pero la fila valida es la del id CANONICO, no la del alias.
#   3. Los 4 examenes en vuelo usan el alias -> quedan como A/B gratis:
#      si alias == GA, sus vectores por ventana deben coincidir.
# El catalogo destapaba ademas qwen3.7-max y deepseek-v4-pro como "nunca
# examinados" -> DESCARTADOS los dos: son TEXTO-ONLY (correccion de Isaac,
# confirmada con scratchpad/oraculo_vision.py). qwen3.7-max devuelve HTTP
# 400 "Unexpected item type in content"; deepseek acepta las partes y las
# TIRA EN SILENCIO (prompt_tokens=59). Ningun modelo entra a bateria
# visual sin pasar el oraculo (3/3) primero.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$reg = Get-ItemProperty "HKCU:\Environment"
$TP = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"

function Lanzar($modelo, $tag, $framesDir, $log) {
    $env:CAREO_BASE_URL = $TP
    $env:CAREO_API_KEY = $reg.QWEN_API_KEY
    $env:CAREO_V3 = "1"; $env:CAREO_N_FRAMES = "12"; $env:CAREO_SCALE = "960"
    $env:CAREO_FRAMES_DIR = $framesDir; $env:CAREO_TAG = $tag
    $env:CAREO_TIMEOUT = "300"; $env:PYTHONIOENCODING = "utf-8"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList `
        "/c start `"`" /b /belownormal `"$py`" scratchpad\careo_grok_frames.py `"$modelo`" >> `"$raiz\scratchpad\$log`" 2>&1"
    Start-Sleep -Seconds 12
}

# El id canonico: repeticion + desfase (las filas que valen para el trono)
Lanzar "qwen3.8-max" "v3hd"  "frames_careo_v2"  "ga_qwen38max_rep.log"
Lanzar "qwen3.8-max" "v3hdF" "frames_careo_v2f" "ga_qwen38max_des.log"

Start-Sleep -Seconds 6
(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'careo_grok_frames' }).Count
