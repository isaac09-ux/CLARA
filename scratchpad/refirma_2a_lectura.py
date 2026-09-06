# -*- coding: utf-8 -*-
"""refirma_2a_lectura.py — lote de re-firma de la 2ª lectura, plantilla v2.

v1 murió al abrirse: al adaptar la plantilla del lote estándar se reemplazó
`LOTE=__LOTE__` por `LOTE=R` — una letra sin comillas es un identificador
inexistente y el ReferenceError tumbó TODO el script (sin imagen, botones
muertos). v2 es autocontenida: su plantilla vive aquí, sin sustituciones
frágiles sobre la de revision_cel.

NOVEDAD v2 — más opciones de calificación (petición de Isaac 2026-08-11:
"a veces es difícil decidir"). Regla de diseño: cada opción nueva existe
solo porque el scorer la trata DISTINTO; si dos botones puntúan igual y no
se reportan aparte, sobra uno.

  veredicto            tratamiento en el scorer
  ─────────────────    ────────────────────────────────────────────────
  JUEGO                denominador de recall (el juez debe decir SÍ)
  TOQUE no-rally       denominador de ESPECIFICIDAD (el juez debe decir
                       NO: el prompt pide toques DEL RALLY) — pero se
                       reporta como estrato propio "trampa dura", que es
                       la discriminación juego/no-juego medida limpia
  CHATARRA             especificidad, estrato "limpia" (no hay toque)
  toque FUERA          fuera del scoring (material insuficiente)
  no distingo (DUDA)   fuera del scoring (ni el ojo humano puede)
  PENDIENTE            NO es verdad: cola para pantalla grande; el caso
                       sigue sin firma y el scorer lo declara

  modificador «dudoso» sufijo '?' — el caso PUNTÚA normal, pero la ficha
                       se calcula CON y SIN dudosos; si el orden de tiers
                       cambia al quitarlos, se declara (análisis de
                       sensibilidad, no exclusión silenciosa)
  zona del toque       sufijo '@ini' / '@mid' / '@fin' tras JUEGO o
                       TOQUE no-rally — alimenta el bucket "toque al
                       borde" (f01-02/f19-20), donde vivieron los 5
                       errores de esta ronda

Formato del valor guardado: CLASE[?][@zona] — sigue siendo string plano,
así que los consumidores viejos solo necesitan partir en '?' y '@'.

Los WebP animados ya existen en scratchpad/_webp/ (los 60).
"""
import base64
import json
import sys
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
WEBP = RAIZ / "scratchpad/_webp"
OUT = RAIZ / "scratchpad/candidatos_bateria/refirma_2a_lectura.html"
VERDAD = RAIZ / "scratchpad/candidatos_bateria/verdad_v43_firmada.json"
POOL = RAIZ / "scratchpad/bateria_v43_pool.json"
sys.stdout.reconfigure(encoding="utf-8")

# id -> (propuesta de la 2ª lectura, pista de dónde mirar) — ocultas hasta
# que Isaac pida "ver 2ª lectura", para no anclar el primer vistazo.
CASOS = {
    "n_scout_113312_v2_t38": (
        "JUEGO", "remate de la #12 blanca en f02 (bloqueo enfrente en f03); "
                 "el candidato del detector cae en f11, con el balón ya muerto"),
    "n_scout_134010_t513": (
        "FUERA", "ningún contacto en cuadro: el balón entra ya volando (f06) "
                 "desde fuera; el 'saque en f1' del titular no existe"),
    "n_scout_094531_t173": (
        "JUEGO", "la #10 corre bajo el balón en f19 y lo toma de voleo en f20"),
    "n_scout_20260722_tb_s1e_vj670": (
        "JUEGO", "defensa de la #8: balón baja en f16, se lanza en f18‑19, "
                 "balón sube en f20 con ella en el piso"),
    "n_scout_20260722_tb_s1e_vj707": (
        "JUEGO", "defensa al piso ~f14‑15 (balón invertido hacia arriba) y "
                 "voleo en el aire en f20"),
}

PLANTILLA_V2 = r"""<!doctype html><html lang="es"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Re-firma 2ª lectura — 5 casos</title><style>
:root{--bg:#0d0d0d;--fg:#f0f0f0;--mut:#8a8a8a;--ok:#2ecc71;--no:#e74c3c;
 --dud:#f1c40f;--fu:#9b59b6;--tnr:#e67e22;--pen:#566}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;background:#000;padding:10px 14px;display:flex;
 gap:12px;align-items:center;border-bottom:1px solid #262626;z-index:9}
#pos{font-weight:700;font-size:15px;white-space:nowrap}
#barra{height:6px;background:#2a2a2a;flex:1;border-radius:3px;overflow:hidden}
#barra i{display:block;height:100%;background:var(--ok);width:0;transition:width .2s}
main{padding:12px;max-width:640px;margin:0 auto}
img{width:100%;border-radius:10px;display:block;background:#000}
.meta{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0;font-size:13px;color:var(--mut)}
.chip{background:#1e1e1e;padding:4px 10px;border-radius:99px}
.prev{background:#3a2a5a;color:#d9c2ff}
#dud{width:100%;margin-top:4px;padding:11px;font-size:14px;font-weight:600;
 border:1px dashed #555;border-radius:10px;background:#161616;color:var(--mut)}
#dud.on{background:#4a3a00;color:#ffd591;border-color:#ffd591}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px}
button{padding:17px 6px;font-size:15.5px;font-weight:700;border:0;border-radius:12px;
 color:#111;cursor:pointer}
.j{background:var(--ok)}.t{background:var(--tnr)}.c{background:var(--no);color:#fff}
.f{background:var(--fu);color:#fff}.d{background:var(--dud)}
.p{background:var(--pen);color:#fff}
#zona{display:none;margin-top:10px;padding:12px;background:#161616;border-radius:12px}
#zona.ver{display:block}
#zona .grid{margin-top:8px}
#zona button{background:#2a4a6a;color:#fff;font-size:14px;padding:14px 6px}
#zona .nose{background:#333;color:var(--mut)}
.barra2{display:flex;gap:8px;margin-top:12px}
.barra2 button{flex:1;padding:13px;font-size:14px;background:#222;color:var(--fg);font-weight:600}
#votos{margin-top:12px;padding:10px;background:#161616;border-radius:10px;
 font-size:13.5px;line-height:1.6;display:none}
#votos.ver{display:block}
.ayuda{color:var(--mut);font-size:12.5px;margin-top:16px;border-top:1px solid #262626;padding-top:12px}
#fin{display:none;padding:16px;background:#132;border-radius:12px;margin-top:14px}
</style></head><body>
<header><span id="pos"></span><div id="barra"><i></i></div></header>
<main>
 <img id="img" alt="">
 <div class="meta" id="meta"></div>
 <button id="dud" onclick="toggleDud()">⚑ marcar este voto como DUDOSO</button>
 <div class="grid" id="botones">
  <button class="j" onclick="votar('JUEGO')">JUEGO</button>
  <button class="t" onclick="votar('TOQUE_NO_RALLY')">TOQUE no‑rally</button>
  <button class="c" onclick="votar('CHATARRA')">CHATARRA</button>
  <button class="f" onclick="votar('FUERA')">toque FUERA</button>
  <button class="d" onclick="votar('DUDA')">no distingo</button>
  <button class="p" onclick="votar('PENDIENTE')">PENDIENTE<br><small>pantalla grande</small></button>
 </div>
 <div id="zona">
  <b>¿dónde está el toque?</b>
  <div class="grid">
   <button onclick="zonar('ini')">al INICIO (f1‑4)</button>
   <button onclick="zonar('mid')">al CENTRO</button>
   <button onclick="zonar('fin')">al FINAL (f17‑20)</button>
   <button class="nose" onclick="zonar('')">no ubico el fotograma</button>
  </div>
 </div>
 <div class="barra2">
  <button onclick="ir(-1)">◀ anterior</button>
  <button onclick="verVotos()">ver 2ª lectura</button>
  <button onclick="copiar()">copiar JSON</button>
 </div>
 <div id="votos"></div>
 <div id="fin"><b>Lote terminado.</b><br>Dale <b>copiar JSON</b> y pégalo en el chat.</div>
 <div class="ayuda">
  <b>JUEGO</b> toque del rally visible · <b>TOQUE no‑rally</b> hay contacto
  físico pero no es jugada del rally (calentamiento, entre puntos, después
  del punto — puntúa como chatarra pero se reporta aparte como trampa dura) ·
  <b>CHATARRA</b> no hay toque · <b>toque FUERA</b> jugada viva pero el
  contacto no se alcanza a ver · <b>no distingo</b> la imagen no da ·
  <b>PENDIENTE</b> lo decides en pantalla grande, no cuenta como firma.<br><br>
  <b>⚑ dudoso</b>: el caso puntúa normal, pero el marcador se calcula con y
  sin dudosos — si el ranking cambia al quitarlos, se declara.<br><br>
  La 2ª lectura está oculta a propósito: si la ves antes te ancla. Tu
  veredicto es la verdad; ella es contexto.
 </div>
</main>
<script>
const V=__DATOS__, N=V.length;
const K='veredictos_v43_refirma2a';
const R=JSON.parse(localStorage.getItem(K)||'{}');
let i=0, dudoso=false, pendClase=null;
const $=id=>document.getElementById(id);
function pinta(){
 const v=V[i], mio=R[v.id];
 $('img').src='data:image/webp;base64,'+v.img;
 $('pos').textContent=(i+1)+'/'+N;
 $('barra').firstElementChild.style.width=(100*Object.keys(R).length/N)+'%';
 $('meta').innerHTML='<span class="chip">'+(v.vista||'')+'</span>'+
  (v.previo?'<span class="chip prev">'+v.previo+'</span>':'')+
  (mio?'<span class="chip" style="background:#064;color:#fff">tu voto: '+mio+'</span>':'');
 $('votos').className=''; $('zona').className='';
 $('botones').style.display='';
 dudoso=false; $('dud').className=''; pendClase=null;
 $('fin').style.display=Object.keys(R).length>=N?'block':'none';
}
function toggleDud(){ dudoso=!dudoso; $('dud').className=dudoso?'on':''; }
function guardar(val){ R[V[i].id]=val; localStorage.setItem(K,JSON.stringify(R));
 if(i<N-1){i++;} pinta(); }
function votar(x){
 const suf=dudoso?'?':'';
 if(x==='JUEGO'||x==='TOQUE_NO_RALLY'){
  pendClase=x+suf;
  $('botones').style.display='none'; $('zona').className='ver';
  return;
 }
 guardar(x+suf);
}
function zonar(z){ guardar(pendClase+(z?'@'+z:'')); }
function ir(d){ i=Math.max(0,Math.min(N-1,i+d)); pinta(); }
function verVotos(){ const v=V[i];
 $('votos').innerHTML='<b>2ª lectura:</b><br>'+(v.pistas||[]).join('<br>');
 $('votos').className='ver'; }
function copiar(){
 const t=JSON.stringify({lote:'refirma_2a',firmado_por:'isaac',veredictos:R});
 navigator.clipboard.writeText(t).then(()=>alert('Copiado ('+Object.keys(R).length+' ventanas). Pégalo en el chat.'),
  ()=>{ const a=document.createElement('textarea'); a.value=t; document.body.appendChild(a);
        a.select(); document.execCommand('copy'); a.remove(); alert('Copiado.'); });
}
pinta();
</script></body></html>"""


def main():
    verdad = json.loads(VERDAD.read_text("utf-8"))["veredictos"]
    origen = {w["window_id"]: w["origen"] for w in
              json.loads(POOL.read_text("utf-8"))["windows"]}
    datos = []
    for wid, (prop, pista) in CASOS.items():
        datos.append({
            "id": wid,
            "vista": origen[wid]["vista"],
            "previo": f"firmada: {verdad[wid]}",
            "pistas": [f"propone: {prop}", pista],
            "img": base64.b64encode((WEBP / f"{wid}.webp").read_bytes()).decode(),
        })
    html = PLANTILLA_V2.replace("__DATOS__", json.dumps(datos, ensure_ascii=False))
    OUT.write_text(html, encoding="utf-8")
    print(f"listo: {OUT} · {len(datos)} ventanas · {OUT.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
