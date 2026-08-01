# Cierre v3 (06:55): Gemini sin credito (prepayment depleted) — qwen
# releva el remanente de %4==1 en dos octavos paralelos. Mismo maestro
# que el aula Q original = consistencia de rater.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$env:AULA_MODELO = "qwen3.8-max-preview"
$env:AULA_BASE = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
$env:AULA_KEYNAME = "QWEN_API_KEY,DASHSCOPE_API_KEY"
$env:AULA_SALIDA = "etiquetas_qwen_paralelo.jsonl"
foreach ($part in @(1, 5)) {
    $env:AULA_NPART = "8"; $env:AULA_PART = "$part"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\aula_qcierre$part.log`" 2>&1"
    Start-Sleep -Seconds 3
}
Write-Output "cierre v3: qwen en octavos 1 y 5"
