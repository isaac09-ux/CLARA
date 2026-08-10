# Panel GRATIS y DIVERSO sobre el pool (2026-08-09, peticion de Isaac:
# "cambia las de qwen a algunos de los free").
#
# Dos motivos, y el segundo es el bueno:
#   1. qwen3.8-max estaba comiendo 429 del Token Plan (49 ventanas rotas por
#      limite de tasa). Sus 101 validas se CONSERVAN; solo se deja de forzar.
#   2. El panel era Xiaomi + Alibaba + Alibaba — dos de tres de la MISMA
#      familia. Jueces parientes fallan parecido, y un desacuerdo entre
#      parientes informa menos que uno entre extranos. Con nemotron (NVIDIA)
#      y muse (Meta) el panel queda de CUATRO casas distintas.
#
# Ademas se complementan por caracter, que es lo que maximiza desacuerdo util:
#   mimo-v2.5    descubridor goloso (dice SI 46%)
#   muse-spark   portero estricto (especificidad 1.0 invariante en 3 corridas)
#   nemotron     tercera opinion de casa ajena
#   qwen3.6-flash el que ya estaba (dice SI 36%)
# Los dos nuevos pasaron el oraculo de modalidad 3/3.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$reg = Get-ItemProperty "HKCU:\Environment"

function Lanzar($modelo, $baseUrl, $key, $log) {
    $env:CAREO_BASE_URL = $baseUrl
    $env:CAREO_API_KEY = $key
    $env:CAREO_V3 = "1"; $env:CAREO_N_FRAMES = "12"; $env:CAREO_SCALE = "1920"
    $env:CAREO_FRAMES_DIR = "../bateria_nueva/frames_nativo"
    $env:CAREO_FINDINGS = "scratchpad\bateria_nueva_pool.json"
    $env:CAREO_TAG = "poolR"
    $env:CAREO_TIMEOUT = "300"; $env:PYTHONIOENCODING = "utf-8"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList `
        "/c start `"`" /b /belownormal `"$py`" scratchpad\careo_grok_frames.py `"$modelo`" >> `"$raiz\scratchpad\$log`" 2>&1"
    Start-Sleep -Seconds 12
}

Lanzar "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning" `
       "https://integrate.api.nvidia.com/v1" $reg.NVIDIA_API_KEY "pool_nemotron.log"
Lanzar "muse-spark-1.2" "https://api.meta.ai/v1" $reg.META_API_KEY "pool_muse.log"

Start-Sleep -Seconds 6
(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'careo_grok_frames' }).Count
