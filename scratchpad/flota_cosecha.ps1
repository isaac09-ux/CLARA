# Flota de cosecha (Isaac 2026-07-30): mata la cosecha de la cadena (eso
# dispara al aula A, linea 6 de ola_etiquetado_task.ps1) y lanza 5 slots
# paralelos, uno por grupo de videos. Puro CPU/disco. ASCII-only (PS 5.1).
$raiz = "C:\Users\isaac\CLARA"
Set-Location $raiz

Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match "cosecha_frames" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Write-Output "cosecha de cadena detenida, aula A entra sola"

foreach ($n in 1..5) {
    Start-Process -WindowStyle Hidden -FilePath cmd -ArgumentList "/c `"$raiz\scratchpad\slot$n.cmd`""
    Start-Sleep -Seconds 2
}
Write-Output "5 slots lanzados"
