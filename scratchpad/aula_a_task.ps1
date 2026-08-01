# Aula A standalone (gemini, particion 0/4) - la original murio muda a las
# 19:59 como hija de la cadena; renace independiente con log propio.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$env:AULA_MODELO = "gemini-3.5-flash-lite"
$env:AULA_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
$env:AULA_KEYNAME = "GEMINI_API_KEY"
$env:AULA_SALIDA = "etiquetas_maestro.jsonl"
$env:AULA_NPART = "4"; $env:AULA_PART = "0"
Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\aula_a.log`" 2>&1"
