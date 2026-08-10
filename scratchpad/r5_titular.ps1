# R5 DEL TITULAR (2026-08-09) — la prueba que nunca le hicimos.
#
# Disparador: en material NATIVO el titular cayo 18/22 -> 15/22 con 5
# ventanas cambiadas. 5/22 = 22.7% de flip, EXACTAMENTE la magnitud con la
# que acabamos de reprobar a qwen3.7-plus. Dos lecturas posibles:
#   (a) la resolucion nativa le hace dano de verdad (efecto real), o
#   (b) el titular siempre fue ruidoso y su 18/22 historico fue un buen dia
# Nunca le medimos R5 en vision: la corona descansa en UNA corrida.
#
# Diseno: repeticion en AMBOS materiales. Si el flip es alto dentro del
# mismo material, es (b) y el 18/22 nunca fue una medicion. Si el flip es
# bajo dentro de cada material pero alto entre materiales, es (a).
# Costo: 3 corridas x 22 ventanas ~ $0.93 USD (~17 MXN).
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$reg = Get-ItemProperty "HKCU:\Environment"

function Lanzar($modelo, $tag, $framesDir, $log) {
    $env:CAREO_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
    $env:CAREO_API_KEY = $reg.GEMINI_API_KEY
    $env:CAREO_V3 = "1"; $env:CAREO_N_FRAMES = "12"; $env:CAREO_SCALE = "1920"
    $env:CAREO_FRAMES_DIR = $framesDir; $env:CAREO_TAG = $tag
    $env:CAREO_FINDINGS = "scratchpad\bateria_v3_congelada.json"
    $env:CAREO_TIMEOUT = "300"; $env:PYTHONIOENCODING = "utf-8"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList `
        "/c start `"`" /b /belownormal `"$py`" scratchpad\careo_grok_frames.py `"$modelo`" >> `"$raiz\scratchpad\$log`" 2>&1"
    Start-Sleep -Seconds 8
}

# repeticion sobre NATIVO (x2 mas -> trio en el mismo material)
Lanzar "gemini-3.5-flash-lite" "v3real1920b" "frames_real1920" "r5tit_nat_b.log"
Lanzar "gemini-3.5-flash-lite" "v3real1920c" "frames_real1920" "r5tit_nat_c.log"
# repeticion sobre el material VIEJO (donde saco su 18/22)
Lanzar "gemini-3.5-flash-lite" "v3hdb"       "frames_careo_v2" "r5tit_viejo_b.log"

Start-Sleep -Seconds 6
(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'careo_grok_frames' }).Count
