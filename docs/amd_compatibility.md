# Compatibilidad AMD — auditoría por recurso

**Alcance de esta verificación.** Esto es una auditoría **estática** (lectura del
código de cada recurso + cómo elige dispositivo) cruzada con la **documentación y
notas de versión de AMD/upstream**. **No** es una validación empírica corriendo
CLARA sobre hardware AMD (RX 9070 / 780M / Ryzen) — esa pasada en hardware queda
pendiente y está marcada abajo. Lo que sí se garantiza: el ruteo de dispositivo
(`device_utils`) está cubierto por 66 tests y los comandos de instalación salen
de los docs oficiales de AMD.

## Matriz por recurso

| Recurso (motor) | RDNA4 discreta (RX 9070, gfx1201) | iGPU (780M / Vega) | CPU AMD (Ryzen/EPYC) | Estado |
|---|---|---|---|---|
| **YOLO26** (ultralytics, torch) | ✅ ROCm → `cuda` (HIP) | CPU (DirectML no lo toma ultralytics) | CPU (+zentorch opc.) | Verificado por docs |
| **ViT / SigLIP / DINOv2** (transformers, torch) | ✅ ROCm `cuda` | CPU | CPU (+zentorch opc.) | Verificado por docs |
| **GLM-OCR / PARSeq** (transformers / torch.hub) | ✅ ROCm `cuda` (fp16) | ✅ DirectML vía `torch-directml` (OCR) | CPU (fp32; INT8 opc. torchao) | Verificado por docs |
| **SAM3** (transformers, torch) | ✅ ROCm `cuda` | CPU | CPU | ⚠ ver caveat DTensor |
| **VballNet** (ONNX Runtime) | ✅ DML (Win) / ROCm EP (Linux) / CPU | ✅ DirectML | CPU | Verificado por docs |
| **RTMPose** (rtmlib/ONNX) | CPU (rtmlib no alcanza GPU AMD) | CPU | CPU | Arreglado el "cuda falso" |
| **torchao INT8** (OCR en CPU, opt-in) | n/a | n/a | ✅ soportado en AMD | Off por defecto |
| **Detección de dispositivo** (`device_utils`) | ✅ | ✅ | ✅ | 66 tests |

Leyenda: ✅ = corre acelerado/soportado; CPU = corre, pero en CPU (no en esa GPU).

## Hechos verificados (con fuente)

- **numpy < 2 ya está fijado.** Los wheels de PyTorch **y** ONNX Runtime ROCm
  exigen `numpy < 2` (downgrade a 1.26.x). `requirements.txt` ya pinea
  `numpy>=1.26,<2` (por sam3), así que **no hay conflicto** con el stack ROCm.
- **ultralytics soporta ROCm**: con torch-ROCm, `torch.cuda.is_available()` es
  `True` (HIP), y YOLO corre en la GPU. En **Windows** ROCm va por detrás de
  Linux — para cargas serias, Linux es más maduro.
- **SAM3 corre en ROCm** (transformers + PyTorch). Los "kernels CUDA" que se ven
  por ahí son de SAM3-**TensorRT** (ruta NVIDIA aparte), no del modelo base.
  CLARA ya sanea el `device="cuda"` hardcodeado (`patch_sam3.py`).
- **torchao** tiene soporte AMD (Radeon 7000/9000 + Ryzen AI APUs, Win/Linux);
  en CLARA es opt-in y solo INT8 en CPU (off por defecto), así que el riesgo es
  mínimo.

## Arreglos hechos en esta auditoría

- **RTMPose (rtmlib) ya no anuncia un `cuda` falso bajo ROCm.** rtmlib mapea
  `device='cuda'` a `CUDAExecutionProvider`, que no existe en ROCm (Linux expone
  `ROCMExecutionProvider`; Windows, DML). Antes devolvía `('cuda', ...)` y ORT
  caía a CPU **en silencio**. Ahora `rtmlib_device_backend()` detecta ROCm
  (`torch.version.hip`) y devuelve `('cpu', 'onnxruntime')` — honesto. VballNet
  sí usa la GPU AMD porque va por `make_ort_session` (DML/ROCm EP), no por rtmlib.

## Caveats / pendiente de validar en hardware

- **Pasada empírica en AMD real** (RX 9070, 780M, Ryzen): pendiente. Esta
  auditoría es estática + por documentación.
- **SAM3 + ROCm:** algunas rutas de carga de `transformers` usan DTensor, que
  ROCm aún no soporta del todo; puede requerir un workaround (editar
  `core_model_loading.py`) según versión. El modelo base es compatible.
- **Windows ROCm** es más nuevo que Linux; si algo del torch path falla en
  Windows, Linux es el camino sólido.
- **zentorch** está afinado para EPYC/LLM; el beneficio en modelos de visión
  (YOLO/ViT) puede ser modesto. `maybe_zentorch_compile()` es best-effort y no
  rompe si no aplica.
- **court_detector.py** (VLM opcional de cancha) usa `device_map="auto"` y un
  chequeo `torch.cuda` directo en vez de `device_utils`: corre en ROCm (`cuda`) o
  CPU, pero no pasa por el reparto unificado.

## Instalación AMD (referencia)

Ver `requirements.txt` (sección "Aceleración AMD-first") y el doctor:

```bash
python src/clara.py --device-check     # o:  python src/device_utils.py
```

imprime, por hardware detectado, el `pip install` exacto (ROCm para RDNA4,
DirectML para iGPU 780M/Vega, `zentorch` para CPU AMD).
