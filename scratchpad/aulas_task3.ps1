# Fábrica v4 FINAL: B y Q a cuartos; M al octavo (saldo consola $1.47,
# el plan Lite NO se toca para lotes — cláusula interactive-only); C
# (gemini) absorbe el octavo restante. A (part 0/4) va en la cadena.
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz
$py = "$raiz\.venv\Scripts\python.exe"

$env:AULA_MODELO = "gemini-3.5-flash-lite"
$env:AULA_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
$env:AULA_KEYNAME = "GEMINI_API_KEY"
$env:AULA_SALIDA = "etiquetas_maestro_b.jsonl"
$env:AULA_NPART = "4"; $env:AULA_PART = "2"
Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\aula_b.log`" 2>&1"

Start-Sleep -Seconds 5
$env:AULA_MODELO = "qwen3.8-max-preview"
$env:AULA_BASE = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
$env:AULA_KEYNAME = "QWEN_API_KEY,DASHSCOPE_API_KEY"
$env:AULA_SALIDA = "etiquetas_qwen_paralelo.jsonl"
$env:AULA_NPART = "4"; $env:AULA_PART = "1"
Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\aula_qwen.log`" 2>&1"

Start-Sleep -Seconds 5
$env:AULA_MODELO = "mimo-v2.5"
$env:AULA_BASE = "https://api.xiaomimimo.com/v1"
$env:AULA_KEYNAME = "LUCIA_LLM_API_KEY"
$env:AULA_SALIDA = "etiquetas_mimo_paralelo.jsonl"
$env:AULA_NPART = "8"; $env:AULA_PART = "3"
$env:AULA_MAXTOK = "2500"   # razonador: 300 lo asfixiaba (399 parse-err)
Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\aula_mimo.log`" 2>&1"
$env:AULA_MAXTOK = "300"

Start-Sleep -Seconds 5
$env:AULA_MODELO = "gemini-3.5-flash-lite"
$env:AULA_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
$env:AULA_KEYNAME = "GEMINI_API_KEY"
$env:AULA_SALIDA = "etiquetas_maestro_b.jsonl"
$env:AULA_NPART = "8"; $env:AULA_PART = "7"
Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c start `"`" /b /belownormal `"$py`" scratchpad\maestro_etiquetas.py >> `"$raiz\scratchpad\aula_c.log`" 2>&1"
