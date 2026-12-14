"use client";

import { useEffect, useRef, useState } from "react";

// CLARA prepara este artefacto local, igual que public/clara/frames.
export default function CoachZones({ active = true }) {
  const [ready, setReady] = useState(null);
  const [sources, setSources] = useState([]);
  const [selectedId, setSelectedId] = useState("");
  const videoRef = useRef(null);
  useEffect(() => {
    const abort = new AbortController();
    async function load() {
      const response = await fetch("/clara/coach-sources.json", {
        cache: "no-store", signal: abort.signal,
      });
      if (response.ok) {
        const catalog = await response.json();
        const items = (Array.isArray(catalog.sources) ? catalog.sources : []).filter(
          (item) => typeof item.id === "string" && typeof item.title === "string" &&
            ((typeof item.review_url === "string" &&
              /^\/clara\/[a-zA-Z0-9_-]+\.html$/.test(item.review_url)) ||
             (typeof item.video_url === "string" &&
              /^\/clara\/[a-zA-Z0-9_-]+\.(mp4|webm)$/.test(item.video_url)))
        );
        if (items.length) {
          setSources(items);
          setSelectedId((previous) => items.some((item) => item.id === previous) ? previous
            : items.some((item) => item.id === catalog.default_id) ? catalog.default_id : items[0].id);
          setReady(true);
          return;
        }
      }
      const legacy = await fetch("/clara/coach-zones.html", {
        method: "HEAD", signal: abort.signal,
      });
      setReady(legacy.ok);
    }
    load()
      .catch((error) => { if (error.name !== "AbortError") setReady(false); });
    const timer = setInterval(() => {
      load().catch(() => {});
    }, 5000);
    return () => { clearInterval(timer); abort.abort(); };
  }, []);

  // Conservar selección y video al cambiar de pestaña, pausando la reproducción.
  useEffect(() => {
    if (!active) {
      videoRef.current?.pause();
      const frame = document.getElementById("coach-zone-frame");
      frame?.contentWindow?.postMessage({ type: "clara-coach-pause" }, window.location.origin);
    }
  }, [active]);

  if (ready === null) return <p role="status" style={{ padding: 24 }}>Preparando tu revisión…</p>;
  if (!ready) return <p role="status" style={{ padding: 24 }}>Todavía no hay una revisión de zonas preparada para este partido.</p>;
  const selected = sources.find((item) => item.id === selectedId);
  const reviewUrl = selected?.review_url || "/clara/coach-zones.html";
  const reviewRevision = /^[a-f0-9]{64}$/.test(selected?.review_revision || "")
    ? selected.review_revision : "";
  return <section>
    {sources.length > 0 && <div style={{ padding: "12px 24px", display: "flex", gap: 12, alignItems: "center" }}>
      <label htmlFor="coach-match">Partido</label>
      <select id="coach-match" value={selectedId} onChange={(event) => setSelectedId(event.target.value)}
        style={{ padding: 10, maxWidth: "80%", color: "var(--text)", background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 8 }}>
        {sources.map((item) => <option key={item.id} value={item.id}>{item.title}</option>)}
      </select>
    </div>}
    {selected?.video_url && !selected.review_url ? <div style={{ padding: "0 24px 24px" }}>
      <video key={selected.video_url} ref={videoRef} src={selected.video_url}
        aria-label="Video del partido seleccionado" controls playsInline preload="metadata"
        poster={selected.poster_url && /^\/clara\/[a-zA-Z0-9_-]+\.jpg$/.test(selected.poster_url)
          ? selected.poster_url : undefined}
        style={{ display: "block", width: "100%", maxHeight: "75vh", background: "#000", borderRadius: 12 }} />
      <p role="status" style={{ paddingTop: 14, color: "var(--text-dim)" }}>
        {selected.analysis_status === "awaiting_calibration"
          ? "Falta ajustar la cancha para calcular las zonas de este partido."
          : selected.analysis_status === "analyzing"
          ? "CLARA está preparando las propuestas de este partido."
          : "Video listo. Las propuestas de zonas de este partido todavía no se han generado."}
      </p>
      {selected.analysis_status === "awaiting_calibration" && <p style={{ paddingTop: 12 }}>
        <a href="/?calibrar=copa" style={{ color: "var(--accent)", fontWeight: 600 }}>Ajustar cancha</a>
        <span style={{ color: "var(--text-dim)" }}> · La imagen ya está preparada. Marca cuatro referencias y guarda.</span>
      </p>}
    </div> : <iframe id="coach-zone-frame" title="Revisión de zonas del coach"
      key={`${reviewUrl}:${reviewRevision}`}
      src={reviewRevision ? `${reviewUrl}?v=${reviewRevision}` : reviewUrl}
      style={{ width: "100%", minHeight: "calc(100vh - 115px)", border: 0, background: "var(--bg)" }} />}
  </section>;
}
