# Aula M sola (mimo, octavo, presupuesto de razonador 2500 tokens)
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$env:AULA_MODELO = "mimo-v2.5"
$env:AULA_BASE = "https://api.xiaomimimo.com/v1"
$env:AULA_KEYNAME = "LUCIA_LLM_API_KEY"
$env:AULA_SALIDA = "etiquetas_mimo_paralelo.jsonl"
$env:AULA_NPART = "8"; $env:AULA_PART = "3"
$env:AULA_MAXTOK = "2500"
Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\aula_mimo.log`" 2>&1"
