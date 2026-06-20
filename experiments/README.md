# experiments/ — código NO de producción

Código reubicado aquí porque **ningún entry point de producción lo importa**.
Se conserva (reversible vía git) para prototipado/referencia, fuera del paquete
`src/` para que no confunda ni contamine la suite de tests.

## Contenido

- **`court/`** — pipeline PARALELO de cancha (`analyzer.py`, `run_clara.py`,
  `court_calibration.py`, `court_geometry.py`, `test_core.py`). Su propio
  `run_clara.py` ya se autodocumentaba como "DUPLICA el pipeline principal…, no
  flujo de producción". Usa una convención de coordenadas DISTINTA a la de
  producción (render FIVB: lado A en y=0, zonas enteras 1-6) — ver
  `src/court_constants.py`, que es la SoT de producción y NO debe mezclarse con
  esta (reintroduciría el bug y=0-vs-y=court_h).
- **`locate_anything_court.py`** — backend de auto-cal (LocateAnything + SAM3 +
  Hough) que `clara.py` nunca cablea (el selector usa keypoints/seg/motion/sam/
  consensus). Abandonado según la memoria del proyecto (ganó SAM3/consenso).
- **`geometric_court_validator.py`** — duplicado (no idéntico) de
  `src/geometric_validator.py`; el wired-in es `geometric_validator.py`
  (lo importa `court_detector.py`).
- **`tests/`** — tests de lo de arriba (court_analyzer, court_calibration,
  geometric_court_validator, court_geometry render). No los recoge `pytest tests/`.

## Para correrlos manualmente

Necesitan `src/` en el PYTHONPATH (imports planos) y, para `court/`, el paquete
local. No son parte del CI ni del flujo `python src/clara.py …`.
