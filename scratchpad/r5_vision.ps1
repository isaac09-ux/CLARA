# R5 de VISION para los dos retadores del trono (2026-08-09).
#
# Aclaracion metodologica: en el examen por frames cada ventana es una
# llamada de API independiente -> "barajar el orden de las ventanas" es un
# no-op (el R5-texto de julio si cambiaba el input: el orden dentro del
# reporte). Aqui el R5 son DOS pruebas distintas:
#   (a) REPETICION  (mismos frames v2)  -> varianza de muestreo del modelo
#   (b) DESFASE     (frames v2f)        -> robustez a QUE 12 fotogramas le
#       tocaron; un 21/22 que no sobrevive el desfase era suerte de tuberia
# Ambas $0 (Token Plan de Aliyun, cuota fija).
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

# (a) repeticion: qwen3.8-max ya tiene v3hd (jul) + v3hd2 (hoy) -> v3hd3 cierra
#     el trio del MISMO dia; qwen3.7-plus solo tenia v3hd -> v3hd2.
Lanzar "qwen3.8-max-preview" "v3hd3" "frames_careo_v2"  "r5_qwen38_rep.log"
Lanzar "qwen3.7-plus"        "v3hd2" "frames_careo_v2"  "r5_qwen37_rep.log"
# (b) desfase de muestreo
Lanzar "qwen3.8-max-preview" "v3hdF" "frames_careo_v2f" "r5_qwen38_des.log"
Lanzar "qwen3.7-plus"        "v3hdF" "frames_careo_v2f" "r5_qwen37_des.log"

Start-Sleep -Seconds 6
(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'careo_grok_frames' }).Count
