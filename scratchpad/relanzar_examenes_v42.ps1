# Re-consulta fresca de examenes (reforma v4.2, 2026-08-09, "ya de una vez").
# Re-runs con tag v3hd2 = medir DERIVA del proveedor desde julio (mismas 22,
# mismo orden — repeticion, no barajado). nemotron va a v3hd: fila NUEVA.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$reg = Get-ItemProperty "HKCU:\Environment"

function Lanzar($modelo, $baseUrl, $key, $tag, $log) {
    $env:CAREO_BASE_URL = $baseUrl
    $env:CAREO_API_KEY = $key
    $env:CAREO_V3 = "1"; $env:CAREO_N_FRAMES = "12"; $env:CAREO_SCALE = "960"
    $env:CAREO_FRAMES_DIR = "frames_careo_v2"; $env:CAREO_TAG = $tag
    $env:CAREO_TIMEOUT = "300"; $env:PYTHONIOENCODING = "utf-8"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList `
        "/c start `"`" /b /belownormal `"$py`" scratchpad\careo_grok_frames.py `"$modelo`" >> `"$raiz\scratchpad\$log`" 2>&1"
    Start-Sleep -Seconds 4
}

$TP = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
Lanzar "qwen3.8-max-preview" $TP $reg.QWEN_API_KEY "v3hd2" "rex_qwen38.log"
Lanzar "qwen3.6-flash"       $TP $reg.QWEN_API_KEY "v3hd2" "rex_qwen36.log"
Lanzar "mimo-v2.5" "https://api.xiaomimimo.com/v1" $reg.LUCIA_LLM_API_KEY "v3hd2" "rex_mimo.log"
Lanzar "muse-spark-1.2" "https://api.meta.ai/v1" $reg.META_API_KEY "v3hd2" "rex_muse.log"
Lanzar "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning" "https://integrate.api.nvidia.com/v1" $reg.NVIDIA_API_KEY "v3hd" "rex_nemotron.log"

Start-Sleep -Seconds 6
(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'careo_grok_frames' }).Count
