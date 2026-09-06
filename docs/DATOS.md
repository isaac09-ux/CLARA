# DATOS — política de manejo de datos

**Este es el ÚNICO documento sobre el tema.** Hasta 2026-08-07 la regla vivía
repartida en docstrings de scripts y en secciones sueltas de otros docs; se
borró de ahí y se centralizó aquí. Si mañana aparece una regla de datos escrita
en otro archivo, no se duplica: se mueve a este documento.

## 1. Por qué existe esta política

Las jugadoras que graba CLARA son menores de edad. El material del pipeline
(video de tribuna, crops de jugadoras, rosters fotografiados, brackets) contiene
caras y nombres de menores. Todo lo demás en este documento se deriva de ese
hecho.

## 2. La regla raíz

**Los nombres nunca salen de la máquina. Las imágenes solo salen a proveedores
que no retienen ni entrenan. El texto que sale a la nube es agregado y anónimo.**

## 3. Qué se queda local, sin excepción

| Dato | Dónde vive | Garantía |
|---|---|---|
| Nombres de jugadoras | `roster.json`, `data/rosters/*.json` | ignorados por git (`.gitignore` líneas 52 y 105); nunca se suben, nunca entran a un prompt |
| Fotos de roster y de bracket | `data/rosters/` | se parsean con modelo local (LM Studio); cero bytes a la nube |
| Video crudo y proxies | `data/videos/` | ignorado por git |
| Anotación de keypoints | herramienta local de OpenCV | existe para no mandar footage a un anotador de terceros |
| Datasets derivados | `data/court_labels/`, `data/dorsales/`, … | ignorados por git |

Corolario operativo: **el parseo de rosters se hace con modelo local**, no con
API de nube, aunque el modelo local sea más lento. La lentitud es el precio de
la regla, no un problema a optimizar.

## 4. Qué sí puede salir, y con qué condición

| Carril | Qué sale | Condición |
|---|---|---|
| Juez de video / examen de modelos | frames y clips (contienen caras) | solo a proveedores con no-retención y no-entrenamiento declarados |
| Cualquier broker (OpenRouter y similares) | lo mismo | obligatorio `provider = {"data_collection": "deny"}` en el cuerpo de la petición — sin eso, el broker puede enrutar a un proveedor que guarde o entrene |
| Narración y análisis LLM (LUCIA) | agregados anónimos de **rivales**: dorsal, conteos, tendencias, `n` | formato `"equipo Y · jugadora #N"`; **ningún nombre**, ninguna jugadora propia identificada |
| Contra-planes adversariales | hechos medidos con su `n`, por dorsal | mismo formato anónimo |
| Dataset de fine-tune | dorsales sí, **nombres jamás** | viaja a Colab por el Drive privado de Isaac; se borra del Drive al terminar el entrenamiento |

Los modelos locales (LM Studio, Ollama) no tienen restricción de contenido:
por definición nada sale de la máquina.

## 5. Pruebas y material sintético

Para medir un parser, un OCR o cualquier cosa que consuma rosters **no se usan
fotos reales de menores**: se generan imágenes sintéticas con nombres ficticios
y ground truth conocido. Un test que necesita datos reales de menores para
existir, no se escribe.

## 6. Qué NO es esta política

Que las jugadoras rivales queden como *tracks* anónimos en `src/jersey_id.py`
es una decisión de **diseño de scouting** (roster cerrado vs. open-set), no una
medida de privacidad. Coincide con esta política, pero no la implementa: si
mañana el diseño cambiara a open-set, la regla de nombres seguiría intacta.

## 7. Cómo se aplica

- Antes de mandar cualquier cosa a un servicio de terceros: revisar la tabla
  de la sección 4. Si el carril no está en la tabla, no existe permiso todavía.
- Antes de agregar una dependencia que suba datos (anotadores, hosting de
  datasets, servicios de OCR): mismo criterio.
- Cuando un carril nuevo se autoriza, se agrega un renglón **aquí**, no un
  comentario en el script.
