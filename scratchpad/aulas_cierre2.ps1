# Cierre v2: el remanente vive en %4==1 (945, ex-qwen) y %4==3 (179,
# ex-mimo). Octavos 1 y 5 parten el bloque grande; cuarto 3 sigue igual.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$env:AULA_MODELO = "gemini-3.5-flash-lite"
$env:AULA_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
$env:AULA_KEYNAME = "GEMINI_API_KEY"
$env:AULA_SALIDA = "etiquetas_maestro_b.jsonl"
foreach ($cfg in @(@(8, 1), @(8, 5), @(4, 3))) {
    $env:AULA_NPART = "$($cfg[0])"; $env:AULA_PART = "$($cfg[1])"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\aula_cierre_$($cfg[0])_$($cfg[1]).log`" 2>&1"
    Start-Sleep -Seconds 3
}
Write-Output "cierre v2: 3 aulas (octavos 1 y 5 + cuarto 3)"
