# CONTINGENCIA (no lanzar salvo que M muera por saldo): aula D absorbe la
# particion 3/8 de MiMo con Gemini. El saldo consola (~$1.4) puede no
# aguantar el octavo completo con max_tokens 2500 de razonador.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"
$env:AULA_MODELO = "gemini-3.5-flash-lite"
$env:AULA_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
$env:AULA_KEYNAME = "GEMINI_API_KEY"
$env:AULA_SALIDA = "etiquetas_maestro_b.jsonl"
$env:AULA_NPART = "8"; $env:AULA_PART = "3"
Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\aula_d.log`" 2>&1"
