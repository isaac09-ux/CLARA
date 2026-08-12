# Muse Glimmer 30B contra la bateria v4.3 firmada (2026-08-11).
#
# Es el PRIMER modelo de PESOS ABIERTOS que entra al examen con la vara
# buena (60 ventanas de 5s/nativo firmadas por Isaac). Importa porque si
# resulta juez, es el candidato al juez LOCAL y privado — el pendiente que
# arrastramos desde antes de Leon por la doctrina de menores.
#
# Candados aplicados:
#  - oraculo de modalidad: VE 3/3 en 1.8s via DeepInfra.
#  - data_collection=deny en cada peticion: son caras de menores y el
#    endpoint de OpenRouter no expone la politica del proveedor.
# Costo estimado: ~$1.25 USD por las 60 ventanas.
#
# Ojo con la expectativa: su tabla de benchmarks gana en AGENTIC y pierde
# 3 de 4 en multimodal contra qwen3.6-27B, y esos cuatro benchmarks son
# graficas/pantallas/documentos — estatico y de alto contraste, lo opuesto
# a objetos chicos en movimiento. Aqui se mide lo que nos importa.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$reg = Get-ItemProperty "HKCU:\Environment"
$env:CAREO_BASE_URL = "https://openrouter.ai/api/v1"
$env:CAREO_API_KEY = $reg.OPENROUTER_API_KEY
$env:CAREO_V4 = "1"; $env:CAREO_V3 = ""
$env:CAREO_N_FRAMES = "20"; $env:CAREO_CLIP_S = "5"; $env:CAREO_SCALE = "1920"
$env:CAREO_FRAMES_DIR = "../bateria_nueva/frames_v43"
$env:CAREO_FINDINGS = "scratchpad\bateria_v43_pool.json"
$env:CAREO_TAG = "v43"; $env:CAREO_TIMEOUT = "600"
$env:CAREO_RITMO_S = "1"        # ritmo del carril, no atropellar a DeepInfra
$env:CAREO_EXTRA_BODY = '{"provider":{"data_collection":"deny"}}'
$env:PYTHONIOENCODING = "utf-8"
Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList `
    "/c start `"`" /b /belownormal `"$raiz\.venv\Scripts\python.exe`" scratchpad\careo_grok_frames.py `"meta/muse-glimmer-30b`" >> `"$raiz\scratchpad\v43_glimmer.log`" 2>&1"
Start-Sleep -Seconds 15
Get-Content "$raiz\scratchpad\v43_glimmer.log" -Tail 2
