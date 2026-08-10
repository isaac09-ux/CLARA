# A/B DE RESOLUCION sobre la bateria congelada (2026-08-09).
#
# Pregunta de Isaac: "¿en que resolucion le mandaste las imagenes?" ->
# los clips de clips_judge son 640x360 (src/video_judge.py:255,
# scale=640:-2 -crf 30). El "960 HD" de todo el examen es un UPSCALE.
#
# Tres brazos pareados sobre las MISMAS 22 ventanas:
#   A  frames_careo_v2     960 upscale de 640  -> YA MEDIDO (tags v3hd*)
#   B  frames_real960      960 desde el fuente -> tag v3real960
#   C  frames_real1920    1920 desde el fuente -> tag v3real1920
# A vs B aisla INFORMACION a pixeles constantes.
# B vs C aisla PIXELES a informacion constante.
#
# Instrumento: qwen3.8-max GA. Se elige porque el R5 acaba de probar que
# es ROCA (flip 4.5%, 0.0% entre repeticion y desfase): cualquier cambio
# entre brazos es atribuible al MATERIAL, no a su varianza. Medir con un
# juez inestable (qwen3.7-plus, 22.7%) no distinguiria una cosa de la otra.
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
    $env:CAREO_FINDINGS = "scratchpad\bateria_v3_congelada.json"
    $env:CAREO_TIMEOUT = "600"; $env:PYTHONIOENCODING = "utf-8"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList `
        "/c start `"`" /b /belownormal `"$py`" scratchpad\careo_grok_frames.py `"$modelo`" >> `"$raiz\scratchpad\$log`" 2>&1"
    Start-Sleep -Seconds 12
}

# 2026-08-09, orden de Isaac ("para todo y enviaselo en resolucion real"):
# el brazo B (960 real) se DESCARTA. No era upscale, pero seguia tirando la
# mitad de la informacion del fuente. Solo se corre NATIVA.
Lanzar "qwen3.8-max" "v3real1920" "frames_real1920" "ab_real1920.log"

Start-Sleep -Seconds 6
(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'careo_grok_frames' }).Count
