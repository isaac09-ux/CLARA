# Cierre de ola 2026-07-31 ~05:00: Q y M vaciaron lento; 4 aulas Gemini
# barren el remanente (particiones 4/0..3 sobre lo no-etiquetado).
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
foreach ($part in 0..3) {
    $env:AULA_MODELO = "gemini-3.5-flash-lite"
    $env:AULA_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
    $env:AULA_KEYNAME = "GEMINI_API_KEY"
    $env:AULA_SALIDA = "etiquetas_maestro_b.jsonl"
    $env:AULA_NPART = "4"; $env:AULA_PART = "$part"
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\aula_cierre$part.log`" 2>&1"
    Start-Sleep -Seconds 3
}
Write-Output "4 aulas de cierre lanzadas"
