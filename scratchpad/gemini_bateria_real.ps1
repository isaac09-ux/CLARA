# Gemini sobre la bateria en RESOLUCION NATIVA (2026-08-09).
# Saldo: ~180 MXN (~$9.70 USD). Este lote cuesta ~$1.90.
#
# Dos filas que valen la pena:
#   1) gemini-3.5-flash-lite = EL TITULAR. Su 18/22 historico se midio con
#      material diezmado (clips de 640 upscaleados). Necesita su fila sobre
#      material real o su corona esta apoyada en la vara vieja. ~$0.31
#   2) gemini-3.6-flash = ficha NUEVA (nunca examinado). Mismo precio de
#      input que el 3.5-flash, output 17% mas barato y ~2x mas rapido; si
#      rinde, es el sucesor natural sin salir de la casa. ~$1.58
#
# Ambos pasaron el oraculo de modalidad 3/3 (ver clara-expediente-antes-de-
# examinar): nadie entra a bateria visual sin eso.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$reg = Get-ItemProperty "HKCU:\Environment"

function Lanzar($modelo, $log) {
    $env:CAREO_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
    $env:CAREO_API_KEY = $reg.GEMINI_API_KEY
    $env:CAREO_V3 = "1"; $env:CAREO_N_FRAMES = "12"; $env:CAREO_SCALE = "1920"
    $env:CAREO_FRAMES_DIR = "frames_real1920"
    $env:CAREO_FINDINGS = "scratchpad\bateria_v3_congelada.json"
    $env:CAREO_TAG = "v3real1920"
    $env:CAREO_TIMEOUT = "300"; $env:PYTHONIOENCODING = "utf-8"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList `
        "/c start `"`" /b /belownormal `"$py`" scratchpad\careo_grok_frames.py `"$modelo`" >> `"$raiz\scratchpad\$log`" 2>&1"
    Start-Sleep -Seconds 10
}

Lanzar "gemini-3.5-flash-lite" "gem_titular_real.log"
Lanzar "gemini-3.6-flash"      "gem_36flash_real.log"

Start-Sleep -Seconds 6
(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'careo_grok_frames' }).Count
