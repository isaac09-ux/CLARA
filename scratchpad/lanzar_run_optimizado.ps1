# Lanzador de run CLARA con TODAS las palancas de OPTIMIZACIONES.md aplicadas
# (#7 vballnet-stride 2, #8 track-court 30Hz ya en código, #9 OMP 8,
#  VballNet FP16 para la iGPU DML, PARSeq grande si el benchmark lo aprueba).
# Uso:  .\scratchpad\lanzar_run_optimizado.ps1 <video_sdr> <out_dir> [--track-court]
param(
  [Parameter(Mandatory=$true)][string]$Video,
  [Parameter(Mandatory=$true)][string]$Out,
  [switch]$TrackCourt
)
$env:OMP_NUM_THREADS = "8"          # palanca #9
$env:MKL_NUM_THREADS = "8"
$env:CLARA_CPU_THREADS = "8"
$argumentos = @('src/clara.py', $Video,
  '--calibration', "$Out/cal_lineas.json",
  '--out', $Out,
  '--sides-in-frame','1','--court-size','half','--net-side','right',
  '--identify','--id-stride','12','--audio',
  '--ball-detector','vballnet',
  '--vballnet-model','VballNetV1_seq9_grayscale_148_h288_w512_fp16.onnx',  # FP16 iGPU
  '--vballnet-stride','2',          # palanca #7
  '--imgsz','640')
if ($TrackCourt) { $argumentos += '--track-court' }   # #8 ya vive en el código
New-Item -ItemType Directory -Force $Out | Out-Null
$p = Start-Process -FilePath "C:\Users\isaac\CLARA\.venv\Scripts\python.exe" `
  -ArgumentList $argumentos -WorkingDirectory "C:\Users\isaac\CLARA" `
  -RedirectStandardOutput "$Out/run.log" -RedirectStandardError "$Out/run.err" `
  -PassThru -WindowStyle Hidden
"run optimizado lanzado: PID $($p.Id) -> $Out"
