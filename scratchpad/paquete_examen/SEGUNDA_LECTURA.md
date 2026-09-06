# Segunda lectura de la verdad v4.3 — auditoría por contradicción

2026-08-11. Disparada por el caso ambiguo: si una etiqueta cayó por mirar el
candidato en vez de la ventana, había que preguntarse cuántas más. Método:

1. **Señal**: todo caso donde el consenso de jueces contradice la verdad
   firmada (CHATARRA con mayoría de SÍ · JUEGO con mayoría de NO · FUERA con
   4/4 SÍ). Salieron **9 de 60**.
2. **Ojo propio**: mosaico de los 20 fotogramas + zoom nativo en el fotograma
   que señalan los jueces, caso por caso. Sin tocar el CSV: la verdad la
   firma Isaac.

## Veredictos de la segunda lectura

### 5 correcciones propuestas

| caso | firmada | propuesta | evidencia |
|---|---|---|---|
| `n_scout_113312_v2_t38` | CHATARRA | **JUEGO** | remate de la #12 en f02, bloqueo enfrente en f03; el candidato cae en f11 con el balón muerto |
| `n_scout_134010_t513` | JUEGO | **FUERA** | ningún contacto en cuadro: jugadoras paradas f01-f05, el balón entra ya volando en f06 y nadie lo toca; el "saque en f1" del titular es alucinación **premiada por la etiqueta** |
| `n_scout_094531_t173` | FUERA | **JUEGO** | la #10 corre bajo el balón en f19 y lo toma de voleo en f20; los 4 jueces coinciden (f19-20) |
| `n_scout_20260722_tb_s1e_vj670` | FUERA | **JUEGO** | balón baja en f16 → la #8 se lanza f18-19 → balón sube en f20 con ella en el piso: inversión de trayectoria = toque |
| `n_scout_20260722_tb_s1e_vj707` | FUERA | **JUEGO** | defensa al piso ~f14-15 (balón invertido) y voleo en el aire en f20 |

### 4 confirmadas (el panel se equivoca, la firma no)

| caso | firmada | por qué se sostiene |
|---|---|---|
| `n_scout_093011_t366` | JUEGO ✓ | bloqueo real en f01: balón pegado a las manos, sale disparado arriba-izquierda en f02. Fallo de recall genuino de los dos ER |
| `n_scout_20260721_h_segE_neg0` | JUEGO ✓ | saque en cuadro: sacadora en el aire en el borde izquierdo f02, follow-through f03 |
| `n_scout_20260721_h_segE_vj2302` | JUEGO ✓ | saque de la #16 visible en f06, balón sobre la mano |
| `n_scout_20260720_kh_seg1_vj4455` | FUERA ✓ | la "sacadora" del borde derecho es de la **cancha vecina** (piso rosa); los 4 votos SÍ son anclajes dispersos (f8/f11/f15/f18, acciones distintas) a esa cancha. El encuadre a una sola cancha es requisito, no preferencia |

## Marcador re-puntuado (si Isaac acepta las 5)

Clases quedarían: 32 JUEGO · 13 CHATARRA · 14 FUERA · 1 DUDA (45 decidibles).

| juez | firmada | 2ª lectura |
|---|---|---|
| **qwen3.8-max** | 28/29 · 13/14 | **32/32 · 13/13 — perfecto** |
| titular gemini-3.5-flash-lite | 28/29 · 12/14 | 31/32 · 12/13 |
| gemini-robotics-ER-2 | 22/29 · 12/14 | 26/32 · 12/13 |
| gemini-robotics-ER-1.6 | 21/29 · 13/14 | 25/32 · 13/13 |
| muse-glimmer-30b | 1/28 · 13/14 | 2/31 · 13/13 |

Ojo con la banda de ruido (σ≈3): qwen 45/45 y titular 43/45 siguen siendo
**empate técnico en calidad** — la diferencia operativa real sigue siendo la
latencia (6 s vs 122 s). Lo que sí cambia: los ER suben +4 de recall cada
uno — **una parte del "déficit" del catálogo era ruido de etiqueta**. Y el
único fallo de recall que le quedaría al titular (t173) es un toque en f20,
el último fotograma.

## El patrón raíz: los errores viven en los BORDES de la ventana

Los 5 propuestos comparten anatomía: el toque real está en **f01-f02 o
f19-f20** y el candidato del detector en f11. La firma se hizo mirando el
instante del candidato (centro); el prompt pregunta por toda la secuencia.
Con 3 s la etiqueta era correcta; el re-corte a 5 s metió el toque por el
borde y **la firma no caducó con la ventana**. Son las hermanas de las 22
rescatadas — las que el rescate rozó y no volteó.

## Parche propuesto al examen (5 puntos, por orden de costo)

1. **La firma caduca con la ventana** — regla dura: cambiar el corte anula
   TODA firma previa del caso, no solo las FUERA. (Costo: cero, es
   disciplina. Esta ronda la pagó: 5 etiquetas.)
2. **Firmar también el fotograma**: en la herramienta del cel, al votar
   JUEGO se pide un tap en el fotograma del toque →
   `frame_del_toque_humano`. Mata la ambigüedad ventana/candidato, da la
   vara para auditar `frame_del_toque` de los jueces, y cuesta un tap.
   **[IMPLEMENTADO 2026-08-13** en `revision_cel.py`: grid f01–f20 tras
   votar JUEGO/TOQUE_NO_RALLY; valor `CLASE[?][@fNN]`; probado con
   Node+DOM simulado.**]**
3. **Cola de re-firma por contradicción como paso estándar del scorer**:
   consenso ≥3/4 contra la verdad → el caso entra a re-firma con zoom en el
   fotograma del consenso ANTES de publicar tabla. (Esta auditoría,
   institucionalizada. Hoy encontró 5/9.)
4. **Semántica declarada**: la clase describe la VENTANA (lo que pregunta el
   prompt). El candidato se evalúa aparte con |frame_juez − frame_humano| ≤
   tolerancia — métrica nueva que producción sí necesita y hoy no se mide.
5. **Guardia de borde**: si el toque humano cae en f01-f02 o f19-f20, el
   caso se marca "toque al borde" y se reporta aparte (candidato a
   re-corte recentrado). El fallo del titular en t173 (toque en f20) es
   exactamente este bucket.

## Herramienta lista (plantilla v2, con opciones nuevas)

`scratchpad/candidatos_bateria/refirma_2a_lectura.html` — lote de re-firma
con los 5 casos. *(La v1 nació muerta: un reemplazo sin comillas en el JS
tumbaba todo el script — por eso no se veía nada. La v2 es autocontenida y
está probada ejecutando su JS con DOM simulado.)*

Opciones de calificación ampliadas — cada una existe porque el scorer la
trata distinto:

| botón | tratamiento |
|---|---|
| JUEGO | recall (+ pregunta la **zona del toque**: inicio/centro/final → alimenta el bucket "toque al borde") |
| **TOQUE no-rally** | hay contacto físico pero no es jugada del rally → puntúa como chatarra y se reporta aparte como **trampa dura** (la discriminación juego/no-juego, medida limpia). Es la lectura 2 del caso ambiguo, que antes no tenía botón |
| CHATARRA | especificidad, estrato "limpia" |
| toque FUERA / no distingo | fuera del scoring (igual que siempre) |
| **PENDIENTE** | no es firma: cola para pantalla grande, y el scorer lo declara |
| **⚑ dudoso** | el caso puntúa normal, pero el marcador se calcula **con y sin dudosos**; si el ranking cambia al quitarlos, se declara. Sensibilidad, no exclusión silenciosa |

Valor guardado: `CLASE[?][@ini|@mid|@fin]` — string plano, compatible con
los consumidores de siempre (partir en `?` y `@`).

La propuesta de la 2ª lectura va oculta detrás de **"ver 2ª lectura"** para
no anclar el primer vistazo. **Retro-porte hecho (2026-08-13, orden de
Isaac)**: `revision_cel.py` trae ya las opciones v2 para todos los lotes
futuros, con un upgrade — en vez del panel de zona, **grid de fotograma
f01–f20** (el parche #2 del examen: `frame_del_toque_humano` por un tap;
los buckets ini/borde/fin se derivan del número). El lote de re-firma de
los 5 casos NO se regeneró: sigue siendo el que tienes en el cel.

*Generado por `scratchpad/refirma_2a_lectura.py`. Evidencia base:
`paquete_examen.py` + zooms de esta sesión. Nada del CSV se tocó.*
