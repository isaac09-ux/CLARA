# Plan Alba v1 — fine-tune, careo de bases y empleos reales
**2026-07-31, madrugada. Insumos: ola de etiquetado (7.5k ventanas × 3
maestros), 5 investigaciones de Isaac (docs/GEMMA4_VISION_NOTAS.md),
Fase B de touch_machine (mapa/barrido/descomposición), acuerdo
inter-maestro medido, exámenes de bases de la misma noche.
Deadline que manda: Estatal 2ª Fuerza AGO 29-30.**

## 1. Los DOS empleos de Alba (hallazgo central de la noche)

La Fase B volteó el guion: el detector NO pierde toques por balón
ausente (57/57 huecos = pico dormido, 0 = balón perdido) y los
umbrales no mueven nada (barrido plano). La herida real es PRECISIÓN
0.32: ~70% de los disparos no son juego.

- **Empleo A — FILTRO play/junk/none (producción inmediata).** La
  tarea EXACTA que la ola le enseñó: ventana de 12 frames → ¿es toque
  de juego? Verdad sólida (consenso gem-qwen 92%). Impacto directo:
  limpiar el 70% de falsos de cada partido de LUCIA. **Este es el
  empleo del Estatal.**
- **Empleo B — clasificador de ACCIÓN (bloqueado hasta subir el
  techo).** El acuerdo inter-maestro en acción es 28-50% (la ventana
  ±1.5s puede contener 2 toques: la acción quedó sub-determinada por
  diseño). NO se entrena contra barro: primero consenso 2-de-3 (o
  re-etiquetado burst-céntrico de la Parte 2) y colapso a 5 clases
  (reception/dig = contexto del rally, se asigna downstream).

## 2. Careo de bases (2 candidatas + 1 upgrade)

| | Gemma 4 12B QAT | Qwen3-VL-8B | (upgrade: Gemma 4 26B-A4B) |
|---|---|---|---|
| Pesos | abiertos + QAT oficial | abiertos | abiertos + QAT |
| Corre en lap | ~7-8 GB ✓ | ~5-6 GB ✓ | ~14 GB (PC fuerte) |
| Receta fine-tune | Unsloth madura (bug #5039 no aplica: vision congelado) | documentada; trampas patch 32×32 y max_pixels-techo | ganó 12v9 al 31b en nuestra vara |
| Multi-imagen | ✓ (budget 280-1120) | ✓ (MRoPE temporal, DeepStack) | ✓ |
| Señal previa | familia del maestro campeón | familia del co-campeón qwen3.8 | mejor MoE medido |

Decisión por EXAMEN, no por fe: ambas pasan el mismo baseline (abajo)
y la que gane el careo se lleva el nombre Alba.

Secuela fichada (era PC-fuerte): el careo se repite en grande con las
MoE medianas — Gemma 4 26B-A4B (12/22 medida) vs Qwen3-VL-30B-A3B
(30B/3B activos, pesos abiertos, ~16-18 GB en Q4). Rivales directos,
ninguna cabe en la lap actual.

## 3. Baselines ANTES de entrenar (orden de ejecución)

1. **Triage de disco** (out/ = 48.9 GB) → libera espacio para pesos.
2. **Rival geométrico** (LightGBM, features de trayectoria de los
   enriched — DESBLOQUEADO: censo 0% fantasmas): se entrena en
   minutos; es EL número a vencer; probablemente se queda block+serve.
3. **Sanity 12B QAT + Qwen3-VL-8B local** (~300 ventanas, matriz de
   confusión, 3 clases gruesas) — LM Studio/llama.cpp con flags de la
   Parte 1 (mmproj BF16, UD-Q4_K_XL, image-min=max-tokens).
4. **Sondas de techo API** (¿la tarea es VLM-shaped?): flash-lite
   `media_resolution` por parte [BLOQUEADA hasta recarga Gemini] y
   qwen3.7-plus fps declarativo [verificar con usage.image_tokens].
   ~$2-4 total.

## 4. Dataset (reglas duras)

- Verdad y: consenso gemini+qwen (92%); MiMo = señalador de recall,
  no fijador de verdad. defense→dig (13, auditadas). poor excluidas.
  NEG-borde excluidas (fuga ±1.5s vs margen 2s).
- **Split: GroupKFold por SESIÓN** (83% de play vive en las 5 sesiones
  del 07-05); held-out p1+p2+Hormigas+Tokio = prueba de generalización
  DE UN SOLO USO al final.
- Re-cosecha a 1056×576 (3× pixeles al mismo costo, etiquetas
  transfieren) cuando haya disco/arca — packs 640 sirven para v1.
- Ids/manifiesto/hashes versionados (trazabilidad estilo batería).

## 5. Receta de entrenamiento (Colab, ~$0-10)

- Base `-qat-q4_0-unquantized` → QLoRA Unsloth: **vision tower
  CONGELADO**, LoRA solo language, r=16 α=16 dropout=0 ("no le enseñas
  a ver, le enseñas la taxonomía"). Loss 13-15 inicial = normal.
- Salida JSON amarrada por formato (temp 1.0 oficial; structured
  output, no estrangular sampling).
- Export: UD-Q4_K_XL (el Q4_0 naive pierde 15 pts) + mmproj BF16.
- Barridos de eval: ~2,500 play → sesión corta (vLLM w4a16 en Colab);
  no sobre-ingeniar.

## 6. Gates y NO-list

- NO entrenar Empleo B sin techo de acuerdo ≥~80% (consenso/bursts).
- NO detector de balón nuevo por recall (gate cerrado 57/57); solo
  re-evaluar si entran videos de cel/León al corpus.
- Eval SIEMPRE: GroupKFold + batería congelada de 22 + examen estilo
  v4 (R5 de consistencia incluido) ANTES de tocar producción.
- El default de producción no cambia sin la regla de 3 condiciones.

## 7. Cronograma hacia el Estatal (AGO 29-30)

- **Esta semana**: triage disco → rival geométrico → sanity locals →
  sondas de techo (al recargar Gemini).
- **Fin de semana**: Colab fine-tune Empleo A (filtro) con las ~7.5k.
- **Semana 2 (AGO 3-9)**: examen v4 de Alba-filtro vs batería + R5;
  si pasa: sombra en producción (Alba opina, no manda).
- **Semana 3-4**: consenso/bursts para Empleo B si hay tiempo; si no,
  el Estatal se juega con Empleo A + receta batalla-probada actual.

## 8. Pendientes de Isaac

- Recargar créditos Gemini (juez de producción BLOQUEADO desde 06:25).
- Decidir nombre si gana Qwen3-VL ("Alba se muda con la ganadora").
- Arca 1-2 TB (agosto) → desbloquea re-cosecha 1056 + pesos Qwen3-Omni.
