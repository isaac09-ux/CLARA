"use client";

// Revisor de toques — scouting ASISTIDO al estilo Data Volley.
//
// CLARA propone cada toque (segundo, equipo, dorsal, coordenada); el humano
// lo ve en un clip de ±1 s y pone lo que la visión no puede saber: el
// fundamento y la calidad. La tabla de compuestos de ovscout2 deduce media
// captura (saque # ⇒ recepción =). Lo confirmado se guarda por el puente
// /api/save-toques y LUCIA lo convierte en un .dvw con fundamentos REALES.
//
// DOS ENTRADAS, UNA LÓGICA. En PC se teclea literalmente un código DV (a07R-),
// como un scout de la industria. En el CELULAR —que es donde Isaac revisa casi
// siempre— no hay teclado físico, así que hay botones grandes. Las dos
// entradas producen la MISMA acción (`accionDeTecla` → `aplicar`): no existen
// dos comportamientos que puedan desincronizarse.
//
// Idea tomada de ovscout2 (openvolley, MIT): el modo "click" guiado con video
// sincronizado y prellenado. Descartado: su prellenado de evaluación "+" por
// defecto — aquí lo que nadie puso se queda vacío (ver lib/scouting.js).

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  accionDeTecla, codigoDV, dorsalTecleado, propuesta, resultadoDelToque,
  destinoDelDigito, FUNDAMENTOS, EVALUACIONES, NOMBRE_FUNDAMENTO, REJILLA_ZONAS,
} from "@/lib/scouting";

const VENTANA_S = 1.0;   // segundos antes y después del contacto en el clip

// Lectura de cada símbolo para quien no scoutea con Data Volley (y color de la
// marca: jade lo bueno, tezontle lo malo).
const EVAL_INFO = {
  "#": { nombre: "perfecto", clase: "ev-top" },
  "+": { nombre: "bueno", clase: "ev-bien" },
  "!": { nombre: "regular", clase: "ev-medio" },
  "-": { nombre: "malo", clase: "ev-mal" },
  "/": { nombre: "muy malo", clase: "ev-muymal" },
  "=": { nombre: "error", clase: "ev-error" },
};

export default function TouchReview({ active = true }) {
  const [fuentes, setFuentes] = useState(null);
  const [fuenteId, setFuenteId] = useState("");
  const [datos, setDatos] = useState(null);           // toques propuestos por CLARA
  const [revisiones, setRevisiones] = useState({});    // clave → revisión confirmada/rechazada
  const [idx, setIdx] = useState(0);
  const [borrador, setBorrador] = useState(null);
  const [estadoGuardado, setEstadoGuardado] = useState("");
  const [tecladoDorsal, setTecladoDorsal] = useState(false);
  const videoRef = useRef(null);
  const paradaRef = useRef(null);
  const dorsalBufRef = useRef("");
  // ¿Ya se pasó de la parte del dorsal en este código (se tecleó fundamento o
  // calificación)? Decide si un dígito es dorsal o zona (ver destinoDelDigito).
  const fundamentoTecleadoRef = useRef(false);

  // ── Carga: catálogo → propuestas → revisiones previas (para retomar) ─────
  useEffect(() => {
    fetch("/clara/toques-sources.json", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : { sources: [] }))
      .then((cat) => {
        const items = (cat.sources || []).filter((s) =>
          /^[a-z0-9-]{1,64}$/.test(s.id || "") &&
          /^\/clara\/toques-[a-z0-9-]+\.json$/.test(s.toques_url || ""));
        setFuentes(items);
        if (items.length) setFuenteId(items.some((s) => s.id === cat.default_id) ? cat.default_id : items[0].id);
      })
      .catch(() => setFuentes([]));
  }, []);

  useEffect(() => {
    const fuente = (fuentes || []).find((s) => s.id === fuenteId);
    if (!fuente) return;
    let vivo = true;
    Promise.all([
      fetch(fuente.toques_url, { cache: "no-store" }).then((r) => r.json()),
      fetch(`/api/save-toques?id=${fuente.id}`, { cache: "no-store" })
        .then((r) => (r.ok ? r.json() : { toques: [] })).catch(() => ({ toques: [] })),
    ]).then(([d, prev]) => {
      if (!vivo) return;
      setDatos(d);
      setRevisiones(Object.fromEntries((prev.toques || []).map((t) => [t.clave, t])));
      const primero = d.toques.findIndex((t) => !(prev.toques || []).some((p) => p.clave === t.clave));
      setIdx(primero >= 0 ? primero : 0);
    }).catch(() => { if (vivo) setDatos({ toques: [] }); });
    return () => { vivo = false; };
  }, [fuentes, fuenteId]);

  const toques = datos?.toques || [];
  const actual = toques[idx];

  // Dorsales que CLARA ya vio en este partido: en el cel se eligen de un toque
  // en vez de teclearlos.
  const dorsalesConocidos = useMemo(() => [...new Set(
    toques.map((t) => t.dorsal).filter((d) => Number.isInteger(d)))].sort((a, b) => a - b),
  [toques]);

  // El toque anterior que cuenta para el compuesto: el último CONFIRMADO antes
  // de éste (los rechazados no existieron).
  // Junto con él viaja su segundo: el hueco de tiempo decide si el toque
  // actual sigue en el mismo rally (ver VENTANA_RALLY_S en lib/scouting.js).
  const previoConfirmado = useMemo(() => {
    for (let i = idx - 1; i >= 0; i--) {
      const r = revisiones[toques[i].clave];
      if (r?.estado === "confirmado") return { ...r, t: toques[i].t };
    }
    return null;
  }, [idx, revisiones, toques]);

  // Borrador del toque actual: lo ya revisado, o la propuesta (CLARA + compuesto).
  useEffect(() => {
    if (!actual) { setBorrador(null); return; }
    dorsalBufRef.current = "";
    fundamentoTecleadoRef.current = false;
    setTecladoDorsal(false);
    const hecho = revisiones[actual.clave];
    if (hecho?.estado === "confirmado") { setBorrador({ ...hecho }); return; }
    const base = { equipo: actual.equipo, dorsal: actual.dorsal };
    const gap = previoConfirmado ? actual.t - previoConfirmado.t : null;
    setBorrador({ ...base, ...propuesta(previoConfirmado, base, gap) });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [idx, actual?.clave]);

  // ── Video: clip de ±1 s alrededor del contacto ──────────────────────────
  const verClip = useCallback(() => {
    const v = videoRef.current;
    if (!v || !actual) return;
    v.currentTime = Math.max(0, actual.t - VENTANA_S);
    paradaRef.current = actual.t + VENTANA_S;
    v.play()?.catch?.(() => {});
  }, [actual]);

  useEffect(() => { if (active) verClip(); }, [idx, active, verClip]);

  const alAvanzar = () => {
    const v = videoRef.current;
    if (v && paradaRef.current != null && v.currentTime >= paradaRef.current) {
      v.pause();
      paradaRef.current = null;
    }
  };

  // ── Guardado ────────────────────────────────────────────────────────────
  const guardar = useCallback(async (nuevas) => {
    if (!datos) return;
    setEstadoGuardado("guardando…");
    try {
      const r = await fetch("/api/save-toques", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          version: "0.1", id: datos.id, scouting: datos.scouting,
          video_offset_s: datos.video_offset_s, fps: datos.fps,
          toques: Object.values(nuevas),
        }),
      });
      const j = await r.json();
      setEstadoGuardado(r.ok ? `guardado (${j.n})` : `no se guardó: ${j.error}`);
    } catch (e) {
      setEstadoGuardado(`no se guardó: ${e.message}`);
    }
  }, [datos]);

  const cerrar = useCallback((estado) => {
    if (!actual || !borrador) return;
    if (estado === "confirmado" && !borrador.fundamento) {
      setEstadoGuardado("falta el fundamento");
      return;
    }
    const rev = estado === "rechazado"
      ? { clave: actual.clave, frame: actual.frame, track_id: actual.track_id, estado }
      : { clave: actual.clave, frame: actual.frame, track_id: actual.track_id, estado,
          fundamento: borrador.fundamento, evaluacion: borrador.evaluacion || null,
          equipo: borrador.equipo || null,
          dorsal: Number.isInteger(borrador.dorsal) ? borrador.dorsal : null,
          zona: Number.isInteger(borrador.zona) ? borrador.zona : null };
    const nuevas = { ...revisiones, [actual.clave]: rev };
    setRevisiones(nuevas);
    guardar(nuevas);
    if (idx < toques.length - 1) setIdx(idx + 1);
  }, [actual, borrador, revisiones, guardar, idx, toques.length]);

  // ── La única lógica: teclado y botones llegan aquí ──────────────────────
  const aplicar = useCallback((acc) => {
    switch (acc.tipo) {
      case "equipo":
        fundamentoTecleadoRef.current = false;     // empieza otro código
        dorsalBufRef.current = "";
        setBorrador((b) => ({ ...b, equipo: acc.valor }));
        break;
      case "digito": {
        // Como en un código DV: antes del fundamento es dorsal, después zona.
        if (destinoDelDigito(fundamentoTecleadoRef.current, acc.valor) === "zona") {
          setBorrador((b) => ({ ...b, zona: Number(acc.valor) }));
          break;
        }
        const { buffer, dorsal } = dorsalTecleado(dorsalBufRef.current, acc.valor);
        dorsalBufRef.current = buffer;
        setBorrador((b) => ({ ...b, dorsal }));
        break;
      }
      case "zona":     // tocada en la canchita del cel (tocar la misma la quita)
        setBorrador((b) => ({ ...b, zona: b.zona === acc.valor ? null : acc.valor }));
        break;
      case "dorsal":   // elegido de la lista en el cel
        dorsalBufRef.current = "";
        setBorrador((b) => ({ ...b, dorsal: acc.valor }));
        break;
      case "fundamento":
        fundamentoTecleadoRef.current = true;
        setBorrador((b) => ({ ...b, fundamento: acc.valor }));
        break;
      case "evaluacion":
        // La calificación también va DESPUÉS del dorsal en un código DV: con el
        // fundamento prellenado, "+4" tiene que leerse calidad + y zona 4.
        fundamentoTecleadoRef.current = true;
        setBorrador((b) => ({ ...b, evaluacion: acc.valor }));
        break;
      case "confirmar": cerrar("confirmado"); break;
      case "rechazar": cerrar("rechazado"); break;
      case "siguiente": setIdx((i) => Math.min(i + 1, toques.length - 1)); break;
      case "anterior": setIdx((i) => Math.max(i - 1, 0)); break;
      case "repetir": verClip(); break;
      case "reproducir": {
        const v = videoRef.current;
        if (v) { paradaRef.current = null; if (v.paused) v.play()?.catch?.(() => {}); else v.pause(); }
        break;
      }
      default: break;
    }
  }, [cerrar, toques.length, verClip]);

  useEffect(() => {
    if (!active) return;
    const alTeclear = (e) => {
      if (/^(INPUT|SELECT|TEXTAREA)$/.test(e.target?.tagName || "")) return;
      const acc = accionDeTecla(e.key);
      if (!acc) return;
      // preventDefault también evita el DOBLE disparo: tras tocar un botón en
      // PC queda enfocado, y Enter/Espacio lo "clickearía" además de nuestra
      // acción — confirmaría dos toques de golpe.
      e.preventDefault();
      aplicar(acc);
    };
    window.addEventListener("keydown", alTeclear);
    return () => window.removeEventListener("keydown", alTeclear);
  }, [active, aplicar]);

  // ── Render ──────────────────────────────────────────────────────────────
  if (fuentes === null) return <p role="status" className="toques-aviso">Cargando…</p>;
  if (!fuentes.length) {
    return <p role="status" className="toques-aviso">
      Todavía no hay toques preparados. Genéralos con{" "}
      <code>python src/preparar_toques.py &lt;scouting&gt; --id … --video-url /clara/….mp4</code>.
    </p>;
  }
  if (!datos || !actual || !borrador) return <p role="status" className="toques-aviso">Preparando toques…</p>;

  const confirmados = Object.values(revisiones).filter((r) => r.estado === "confirmado").length;
  const rechazados = Object.values(revisiones).filter((r) => r.estado === "rechazado").length;
  const cierra = resultadoDelToque(borrador.fundamento, borrador.evaluacion);
  const nombresEquipo = datos.equipos || { "*": "Local", a: "Visita" };

  return <section className="toques">
    <div className="toques-video">
      <video ref={videoRef} src={datos.video_url} onTimeUpdate={alAvanzar} onClick={verClip}
        aria-label="Clip del toque (tócalo para repetir)" playsInline preload="auto" muted />
      <div className="toques-codigo">
        <span data-testid="codigo-dv">{codigoDV(borrador)}</span>
        <small>
          {idx + 1}/{toques.length} · {actual.t.toFixed(1)} s
          {borrador.fundamento ? ` · ${NOMBRE_FUNDAMENTO[borrador.fundamento]}` : ""}
          {Number.isInteger(borrador.zona) ? ` · zona ${borrador.zona}` : ""}
          {cierra ? ` · ${cierra === "W" ? "punto a favor" : "punto en contra"}` : ""}
        </small>
      </div>
      {!actual.equipo && <p className="toques-nota">CLARA no supo el equipo: elígelo.</p>}
      {actual.sugerencia_clara && <p className="toques-nota">
        CLARA sugería “{actual.sugerencia_clara}” (heurística, sin validar).</p>}
    </div>

    <div className="toques-panel">
      <div className="toques-fila" role="group" aria-label="Equipo">
        {["*", "a"].map((e) => <button key={e} aria-pressed={borrador.equipo === e}
          onClick={() => aplicar({ tipo: "equipo", valor: e })}>
          {nombresEquipo[e] || e} <kbd>{e}</kbd></button>)}
      </div>

      <div className="toques-fila" role="group" aria-label="Dorsal">
        {dorsalesConocidos.map((d) => <button key={d} className="chico" aria-pressed={borrador.dorsal === d}
          onClick={() => aplicar({ tipo: "dorsal", valor: d })}>#{d}</button>)}
        <button className="chico" aria-pressed={tecladoDorsal}
          onClick={() => setTecladoDorsal((v) => !v)}>otro…</button>
      </div>
      {tecladoDorsal && <div className="toques-fila digitos" role="group" aria-label="Teclado de dorsal">
        {"1234567890".split("").map((d) => <button key={d} className="chico"
          onClick={() => aplicar({ tipo: "digito", valor: d })}>{d}</button>)}
      </div>}

      <div className="toques-rejilla" role="group" aria-label="Fundamento">
        {FUNDAMENTOS.map((f) => <button key={f} aria-pressed={borrador.fundamento === f}
          onClick={() => aplicar({ tipo: "fundamento", valor: f })}>
          <b>{f}</b><span>{NOMBRE_FUNDAMENTO[f]}</span></button>)}
      </div>

      <div className="toques-rejilla evals" role="group" aria-label="Calidad">
        {EVALUACIONES.map((e) => <button key={e} className={EVAL_INFO[e].clase}
          aria-pressed={borrador.evaluacion === e}
          onClick={() => aplicar({ tipo: "evaluacion", valor: e })}>
          <b>{e}</b><span>{EVAL_INFO[e].nombre}</span></button>)}
      </div>

      <div className="toques-zonas" role="group" aria-label="Zona de la jugadora">
        <span className="toques-red">red</span>
        {REJILLA_ZONAS.flat().map((z) => <button key={z} className="chico"
          aria-label={`zona ${z}`} aria-pressed={borrador.zona === z}
          onClick={() => aplicar({ tipo: "zona", valor: z })}>{z}</button>)}
      </div>

      {/* Cerrar el toque y navegar van en filas separadas: confirmar es lo que
          más se toca en el cel y merece el botón más grande. */}
      <div className="toques-cierre">
        <button className="rechazo" onClick={() => aplicar({ tipo: "rechazar" })}>no fue toque</button>
        <button className="confirma" onClick={() => aplicar({ tipo: "confirmar" })}>✓ confirmar</button>
      </div>
      <div className="toques-acciones">
        <button aria-label="Anterior" onClick={() => aplicar({ tipo: "anterior" })}>◀</button>
        <button onClick={() => aplicar({ tipo: "repetir" })}>repetir clip</button>
        <button aria-label="Siguiente" onClick={() => aplicar({ tipo: "siguiente" })}>▶</button>
      </div>
      <p role="status" className="toques-nota">{estadoGuardado}</p>
      <p className="toques-ayuda">
        En PC teclea el código como en Data Volley: <kbd>*</kbd>/<kbd>a</kbd> · dorsal ·{" "}
        <kbd>S R E A B D F</kbd> · <kbd># + ! - / =</kbd> · zona: dígito <i>después</i> del
        fundamento · <kbd>Enter</kbd> · <kbd>x</kbd> no fue toque ·{" "}
        <kbd>r</kbd> repite · <kbd>← →</kbd>
      </p>

      <details className="toques-lista">
        <summary>{confirmados} confirmados · {rechazados} descartados ·{" "}
          {toques.length - confirmados - rechazados} por revisar</summary>
        <ol>
          {toques.map((t, i) => {
            const r = revisiones[t.clave];
            const etiqueta = r?.estado === "confirmado" ? codigoDV(r)
              : r?.estado === "rechazado" ? "no fue toque" : "—";
            return <li key={t.clave}>
              <button onClick={() => setIdx(i)} aria-current={i === idx}
                className={r?.estado === "rechazado" ? "descartado" : ""}>
                {t.t.toFixed(1)} s · {etiqueta}
              </button>
            </li>;
          })}
        </ol>
      </details>
    </div>
  </section>;
}
