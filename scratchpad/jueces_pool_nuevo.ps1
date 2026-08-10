# Jueces sobre el POOL NUEVO (150 ventanas multi-gimnasio, sin verdad).
# Objetivo: producir DESACUERDO para que preseleccion_desacuerdo.py rankee
# las 50-60 mas dificiles y Isaac firme solo esas (su ojo es el recurso caro).
#
# Eleccion del panel (docs/EXAMEN_JUECES_V4.md):
#   mimo-v2.5   descubridor elite (JUEGO 10-11/11 en 3 corridas) pero
#               especificidad de volado -> dice SI de mas
#   qwen3.8-max GA verificado por oraculo (3/3), equilibrado
#   qwen3.6-flash  rapido y $0; tercer voto para romper empates
# Un descubridor + un equilibrado + un tercero es justo el panel que MAS
# desacuerdo informativo produce: donde el goloso y el estricto chocan.
#
# Los tres pasaron modalidad. CANDADO: ningun modelo entra sin oraculo.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$reg = Get-ItemProperty "HKCU:\Environment"
$TP = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"

function Lanzar($modelo, $baseUrl, $key, $log) {
    $env:CAREO_BASE_URL = $baseUrl
    $env:CAREO_API_KEY = $key
    $env:CAREO_V3 = "1"; $env:CAREO_N_FRAMES = "12"; $env:CAREO_SCALE = "960"
    # el pool trae sus propios frames ya extraidos (fps por ventana del
    # manifiesto); el examen los encuentra y nunca pide el .mp4.
    # RESOLUCION NATIVA 1920x1080 (2026-08-09): la primera corrida fue a 960
    # y se descarto entera — tag nuevo poolR para no mezclar material en el
    # checkpoint. Nada de escalar hacia abajo tampoco.
    $env:CAREO_FRAMES_DIR = "../bateria_nueva/frames_nativo"
    $env:CAREO_FINDINGS = "scratchpad\bateria_nueva_pool.json"
    $env:CAREO_TAG = "poolR"
    $env:CAREO_TIMEOUT = "300"; $env:PYTHONIOENCODING = "utf-8"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList `
        "/c start `"`" /b /belownormal `"$py`" scratchpad\careo_grok_frames.py `"$modelo`" >> `"$raiz\scratchpad\$log`" 2>&1"
    Start-Sleep -Seconds 12
}

Lanzar "qwen3.8-max"  $TP $reg.QWEN_API_KEY      "pool_qwen38max.log"
Lanzar "qwen3.6-flash" $TP $reg.QWEN_API_KEY     "pool_qwen36.log"
Lanzar "mimo-v2.5" "https://api.xiaomimimo.com/v1" $reg.LUCIA_LLM_API_KEY "pool_mimo.log"

Start-Sleep -Seconds 6
(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'careo_grok_frames' }).Count
