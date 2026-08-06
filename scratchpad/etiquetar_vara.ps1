# Segundo lector (qwen3.8-max) sobre 400 ventanas que gemini YA etiqueto,
# para fabricar consenso y agrandar la vara del careo de bases de 93 a
# ~300. Cuota fija de Aliyun: cuesta tiempo de maquina, no dinero.
# AULA_GRUPO acota el dedup al propio grupo: sin eso el aula veria las
# etiquetas de gemini y se saltaria justo lo que debe rehacer.
param([int]$obreros = 6)
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$env:AULA_MODELO = "qwen3.8-max-preview"
$env:AULA_BASE = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
$env:AULA_KEYNAME = "QWEN_API_KEY,DASHSCOPE_API_KEY"
$env:AULA_FRAMES = "$raiz\dataset_gemma\frames_vara"
$env:AULA_MAXTOK = "300"
$env:AULA_GRUPO = "etiquetas_vara_*"
foreach ($part in 0..($obreros - 1)) {
    $env:AULA_NPART = "$obreros"; $env:AULA_PART = "$part"
    $env:AULA_SALIDA = "etiquetas_vara_qwen_$part.jsonl"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\etiquetar_vara_$part.log`" 2>&1"
    Start-Sleep -Seconds 3
}
Write-Output "$obreros obreros qwen lanzados sobre frames_vara"
