# Panel contrapeso — veredicto del experimento (2026-07-31)

**Idea de Isaac (2026-07-28, estilo Fusion):** ¿un panel de refutadores
(Kimi titular + MiMo segunda firma) cambia veredictos que importan vs
Kimi solo? Regla: acuerdo ⇒ pasa; desacuerdo ⇒ R EN DISPUTA, escala.

## Los 4 contra-planes

| Plan | Datos del rival | Disputas | Detalle |
|---|---|---|---|
| Kyoto (demo) | 8 partidos | — | pre-panel (línea base del formato) |
| Sakai ABA | 2 partidos | 1/5 | R3 DÉBIL-vs-REFUTADA |
| ABA Tokio | 3 partidos | 2/5 | **R2 REFUTADA-vs-SOSTENIDA (polar)** · R5 DÉBIL-vs-SOST |
| Osaka ABA | 1 partido | 4/5 | Kimi TODO débil; MiMo comete (3 SOST + 1 REF) |

## Los tres hallazgos

1. **El panel SÍ dispara donde importa** — 7 disputas en 3 planes, y la
   única polar (Tokio R2: refutada-vs-sostenida) es exactamente el tipo
   de desacuerdo que un club NO quiere descubrir en la cancha.
2. **La tasa de disputa escala INVERSA a la riqueza de datos** (2
   partidos→1, 3→2, 1→4): con evidencia flaca, Kimi se queda humilde en
   DÉBIL y MiMo se compromete. No es ruido: es TEMPERAMENTO — y calza
   con el perfil trans-modal de MiMo medido la misma noche (rater
   atípico en visión: 66-68% de acuerdo vs 92% gem-qwen; play-rate 58%
   vs 30%). MiMo ve/afirma más, en texto y en imagen.
3. **No todas las disputas pesan igual** (refinación obvia):
   - POLAR (REFUTADA-vs-SOSTENIDA) → alarma, escala a Isaac.
   - DÉBIL-vs-X → nota al pie automática (registra el compromiso de
     MiMo sin molestar a nadie).

## Regla de producción adoptada

- Kimi-k3 sigue TITULAR (trampa 8/8×3, R7 100/100). MiMo = segunda
  firma SOLO en planes con datos ≥2 partidos (con 1 partido su
  compromiso es especulación cara).
- Disputas polares → Isaac. Disputas débiles → anexo del contra-plan.
- Costo medido: ~37s + centavos por plan. Se queda.

## Bitácora

Crudos/paneles: contraplan_{sakai_aba,aba_tokio,osaka_aba}_{crudo,panel}.json
Harness: scratchpad/panel_contrapeso.py (lee crudo del titular, MiMo
refuta el MISMO plan con el MISMO prompt, extrae veredictos por R).

---

# Anexo censo de fantasmas (misma madrugada, tarea #17 paso 0)

`scratchpad/censo_fantasmas.py` sobre los 32 outs canónicos:
**0.0% de rachas estáticas ≥2s en ball_track** — los círculos de
marcador/lona/cortina que Isaac fotografió viven en el DEBUG del
detector (modo búsqueda) pero NO sobreviven al filtro on-court del
pipeline (`ball_detections_oncourt`). Conclusiones:
1. Las features de trayectoria (rival geométrico, estela, touch_eval)
   están LIMPIAS — desbloqueadas sin remediación.
2. El problema real sigue siendo RECALL (balón perdido = sin track),
   no falsos estáticos en el canon.
3. La métrica fuera-de-cancha v0 (85% con margen +2m) es ARTEFACTO:
   el voleibol vive en las zonas libres (saques a -6m). Rehacer con
   límites conscientes de geometría (zona de saque incluida) antes de
   usarla como señal.
