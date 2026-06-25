export const meta = {
  name: 'label-jersey-crops',
  description: 'Etiqueta y verifica (doble lectura) crops de dorsales para dataset OCR',
  phases: [
    { title: 'Etiquetar', detail: 'un agente-visión lee cada lote: jugadora? número? legible?' },
    { title: 'Verificar', detail: '2o agente ciego re-lee los positivos; solo si coinciden, entra' },
  ],
}

// La lista de crops la inyecta build_label_workflow.py en __CROPS_JSON__.
// (Los scripts de workflow no tienen acceso a FS, por eso se embebe.)
const EMBEDDED = __CROPS_JSON__
const crops = (args && args.crops) || EMBEDDED
const BATCH = (args && args.batch) || 10
if (!crops.length) { log('No hay crops'); return { accepted: [], stats: { total: 0 } } }

const base = p => p.replace(/\\/g, '/').split('/').pop()

const batches = []
for (let i = 0; i < crops.length; i += BATCH) batches.push(crops.slice(i, i + BATCH))
log(`${crops.length} crops en ${batches.length} lotes de ${BATCH}`)

const LABEL_SCHEMA = {
  type: 'object', additionalProperties: false,
  properties: {
    results: {
      type: 'array',
      items: {
        type: 'object', additionalProperties: false,
        properties: {
          file: { type: 'string', description: 'la RUTA exacta que se te dio' },
          is_player: { type: 'boolean' },
          number_visible: { type: 'boolean' },
          number: { type: 'string', description: 'dígitos tal cual, o "" si nada' },
          legibility: { type: 'string', enum: ['clear', 'partial', 'none'] },
          confidence: { type: 'number' },
        },
        required: ['file', 'is_player', 'number_visible', 'number', 'legibility', 'confidence'],
      },
    },
  },
  required: ['results'],
}
const VERIFY_SCHEMA = LABEL_SCHEMA

const labelPrompt = (files) =>
  `Estás construyendo un dataset de OCR de NÚMEROS de dorsal de voleibol.\n` +
  `Abre visualmente (herramienta Read) CADA uno de estos archivos. Son recortes del torso/jersey de una persona.\n` +
  `Para CADA archivo decide ESTRICTAMENTE:\n` +
  `- is_player: ¿es una JUGADORA de voleibol con jersey de equipo? (NO espectador, NO árbitro, NO ropa casual, NO nuca/espalda desnuda)\n` +
  `- number_visible: ¿hay un NÚMERO de dorsal (1 o 2 dígitos) clara e inequívocamente legible?\n` +
  `- number: los dígitos exactos ("7","12","00"...). "" si no hay o es ilegible.\n` +
  `- legibility: "clear" (seguro de cada dígito), "partial" (un dígito ambiguo/cortado) o "none".\n` +
  `- confidence: 0..1.\n` +
  `SÉ ESTRICTO: si no estás seguro de que sea un dígito -> number_visible=false, number="", legibility != "clear".\n` +
  `Letras y nombres de equipo NO son números. Usa la RUTA EXACTA dada como campo "file".\n` +
  `No explores el repo ni leas otros archivos. Archivos:\n` + files.map(f => `- ${f}`).join('\n') +
  `\nDevuelve el array results con un objeto por archivo.`

const verifyPrompt = (files) =>
  `Eres el SEGUNDO revisor, ESCÉPTICO, que verifica lecturas de números de dorsal para un dataset OCR.\n` +
  `NO conoces ninguna lectura previa. Abre cada imagen (Read) y reporta SOLO lo que TÚ ves con certeza.\n` +
  `Si un dígito es ambiguo, NO adivines: legibility "partial" o "none". Mismos campos que el etiquetador.\n` +
  `Usa la ruta exacta dada como "file". No explores otros archivos. Archivos:\n` + files.map(f => `- ${f}`).join('\n') +
  `\nDevuelve el array results, uno por archivo.`

const isNum = s => /^[0-9]{1,2}$/.test((s || '').trim())

const records = await pipeline(
  batches,
  (batch) => agent(labelPrompt(batch), {
    schema: LABEL_SCHEMA, agentType: 'general-purpose',
    phase: 'Etiquetar', label: `label[${base(batch[0])}+${batch.length}]`,
  }),
  async (labelRes, batch, idx) => {
    const byBase = {}; batch.forEach(p => { byBase[base(p)] = p })
    const resolve = f => byBase[base(f || '')] || f
    const rows = (labelRes && labelRes.results) || []
    const pos = rows.filter(r => r.is_player && r.number_visible &&
      r.legibility !== 'none' && isNum(r.number))
    if (!pos.length) return []
    const files = pos.map(p => resolve(p.file))
    const v = await agent(verifyPrompt(files), {
      schema: VERIFY_SCHEMA, agentType: 'general-purpose',
      phase: 'Verificar', label: `verify[${files.length}]`,
    })
    const vbyBase = {}; ((v && v.results) || []).forEach(r => { vbyBase[base(resolve(r.file))] = r })
    return pos.map(p => {
      const path = resolve(p.file)
      const vr = vbyBase[base(path)] || {}
      const ln = (p.number || '').trim()
      const vn = (vr.number || '').trim()
      const agree = !!vr.number_visible && isNum(vn) && ln === vn &&
        (p.legibility === 'clear' || vr.legibility === 'clear')
      return {
        file: path, number: ln, verify_number: vn,
        label_leg: p.legibility, verify_leg: vr.legibility || 'none',
        lconf: p.confidence, vconf: vr.confidence || 0, agree,
      }
    })
  },
)

const flat = records.filter(Boolean).flat()
const accepted = flat.filter(r => r.agree)
const disagreed = flat.filter(r => !r.agree)
const hist = {}
accepted.forEach(r => { hist[r.number] = (hist[r.number] || 0) + 1 })
log(`positivos: ${flat.length} | aceptados: ${accepted.length} | descartados: ${disagreed.length}`)
log(`números distintos: ${Object.keys(hist).length} -> ${JSON.stringify(hist)}`)

return {
  accepted, disagreed,
  stats: {
    crops: crops.length, positives: flat.length,
    accepted: accepted.length, disagreed: disagreed.length,
    distinct_numbers: Object.keys(hist).length, histogram: hist,
  },
}
