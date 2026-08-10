# Los dos aspirantes al trono sobre la ventana v4.3 (2026-08-10).
#
# Isaac: "prueba a qwen [y] gemini; muse y nvidia dejalos para otras tareas
# que ya tienen". Correcto: muse quedo fichado como ANTI-ALUCINACION (6% de
# falsos-si en las FUERA contra 65-71% del resto) y nemotron tiene lo suyo.
# Los que necesitan medicion limpia son los dos que se disputan el puesto:
#   qwen3.8-max  el retador: en el pool de 3s solo cubrio 15 de 27 por 429
#   gemini-3.5-flash-lite  el titular: NUNCA corrio el pool
#
# Material NUEVO: 5 s / 20 fotogramas / nativo (frames_v43), prompt v4 que
# ya no ancla al centro y pide frame_del_toque + rally_vivo. Tag v43 aparte
# para no mezclar con nada medido sobre la ventana de 3 s.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$reg = Get-ItemProperty "HKCU:\Environment"

function Lanzar($modelo, $baseUrl, $key, $log) {
    $env:CAREO_BASE_URL = $baseUrl
    $env:CAREO_API_KEY = $key
    $env:CAREO_V4 = "1"          # prompt nuevo: sin ancla al centro
    $env:CAREO_V3 = ""
    $env:CAREO_N_FRAMES = "20"; $env:CAREO_CLIP_S = "5"; $env:CAREO_SCALE = "1920"
    $env:CAREO_FRAMES_DIR = "../bateria_nueva/frames_v43"
    $env:CAREO_FINDINGS = "scratchpad\bateria_v43_pool.json"
    $env:CAREO_TAG = "v43"
    $env:CAREO_TIMEOUT = "600"; $env:PYTHONIOENCODING = "utf-8"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList `
        "/c start `"`" /b /belownormal `"$py`" scratchpad\careo_grok_frames.py `"$modelo`" >> `"$raiz\scratchpad\$log`" 2>&1"
    Start-Sleep -Seconds 12
}

Lanzar "gemini-3.5-flash-lite" `
       "https://generativelanguage.googleapis.com/v1beta/openai" `
       $reg.GEMINI_API_KEY "v43_gemini.log"
Lanzar "qwen3.8-max" `
       "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1" `
       $reg.QWEN_API_KEY "v43_qwen38.log"

Start-Sleep -Seconds 6
(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'careo_grok_frames' }).Count
