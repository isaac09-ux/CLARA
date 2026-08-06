# Etiquetado de las 866 ventanas rescatadas con qwen (Gemini sin credito).
# 2026-08-03: de 2 obreros a N (Isaac: "manda toda la carga a qwen en la
# nube"). Con 2 la ETA era 16.8 h; la latencia por ventana (~65s) no baja,
# pero N corren en paralelo. Cada obrero escribe SU archivo y lee los de
# todos (glob) para no duplicar. Todos BelowNormal: la lap sigue usable.
param([int]$obreros = 6)
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$env:AULA_MODELO = "qwen3.8-max-preview"
$env:AULA_BASE = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
$env:AULA_KEYNAME = "QWEN_API_KEY,DASHSCOPE_API_KEY"
$env:AULA_FRAMES = "$raiz\dataset_gemma\frames_cosecha"
$env:AULA_MAXTOK = "300"
foreach ($part in 0..($obreros - 1)) {
    $env:AULA_NPART = "$obreros"; $env:AULA_PART = "$part"
    $env:AULA_SALIDA = "etiquetas_cosecha_qwen_$part.jsonl"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\etiquetar_cosecha_$part.log`" 2>&1"
    Start-Sleep -Seconds 3
}
Write-Output "$obreros obreros qwen lanzados sobre frames_cosecha"
