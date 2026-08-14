# -*- coding: utf-8 -*-
"""revision_cel.py — la firma de las 60 ventanas, para el celular.

Isaac no está en la PC. La herramienta de escritorio son 123 MB de imágenes
sueltas atadas a rutas locales: inservible en el cel.

PRIVACIDAD (la misma regla, sin excepción por comodidad): son caras de
menores, así que NO se publica como artifact ni se sirve por el túnel. Un
artifact crea una URL hospedada y el túnel una pública — las dos cruzan la
línea. Lo que sí: **archivos autocontenidos** que viajan por el chat, donde
este material ya está, y se abren desde el almacenamiento del teléfono.

Diseño para pulgar:
  - Cada ventana es un WebP ANIMADO (20 fotogramas, 4 fps) en vez de 20
    imágenes: la compresión entre cuadros lo baja ~5×, y en el cel lo que
    hace falta es VER el movimiento, no pasar cuadro por cuadro.
  - Tres archivos de 20 ventanas (~7 MB c/u) en vez de uno de 20 MB.
  - Botones grandes; los votos de los modelos siguen ocultos hasta decidir.
  - Botón COPIAR: manda el JSON al portapapeles para pegarlo en el chat,
    que en un teléfono es más fiable que descargar un archivo.
  - Primero las 33 que quedaron FUERA con 3 s: son las que este re-corte
    existe para rescatar.
"""
import base64
import json
import subprocess
import sys
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
FR = RAIZ / "out/bateria_nueva/frames_v43"
CAND = RAIZ / "scratchpad/candidatos_bateria/candidatos.jsonl"
PREVIO = RAIZ / "scratchpad/candidatos_bateria/veredictos_isaac_2026-08-10.json"
TMP = RAIZ / "scratchpad/_webp"
OUT = RAIZ / "scratchpad/candidatos_bateria"
ANCHO, CALIDAD, LOTE = 480, 55, 20
sys.stdout.reconfigure(encoding="utf-8")


def animar(wid):
    dst = TMP / f"{wid}.webp"
    if dst.exists():
        return dst
    TMP.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-framerate", "4", "-i",
                    str(FR / wid / "f%02d.jpg"), "-vf", f"scale={ANCHO}:-2",
                    "-loop", "0", "-q:v", str(CALIDAD), str(dst)],
                   capture_output=True)
    return dst


def main():
    cands = [json.loads(x) for x in CAND.read_text(encoding="utf-8").splitlines() if x.strip()]
    prev = json.loads(PREVIO.read_text(encoding="utf-8"))["veredictos"] if PREVIO.exists() else {}
    # las FUERA primero: son las que el re-corte a 5 s rescata
    cands.sort(key=lambda c: (prev.get(c["id"]) != "FUERA", c["id"]))

    salidas = []
    for i in range(0, len(cands), LOTE):
        lote = cands[i:i + LOTE]
        n = i // LOTE + 1
        datos = []
        for c in lote:
            w = animar(c["id"])
            datos.append({
                "id": c["id"], "vista": c.get("vista"),
                "hueco": bool(c.get("recall_hole")),
                "previo": prev.get(c["id"]),
                "votos": c.get("votos", {}),
                "img": base64.b64encode(w.read_bytes()).decode(),
            })
        html = PLANTILLA.replace("__LOTE__", str(n)).replace(
            "__TOTAL__", str((len(cands) + LOTE - 1) // LOTE)).replace(
            "__DATOS__", json.dumps(datos, ensure_ascii=False))
        f = OUT / f"firmar_cel_{n}.html"
        f.write_text(html, encoding="utf-8")
        salidas.append((f, f.stat().st_size / 1e6, len(lote),
                        sum(1 for d in datos if d["previo"] == "FUERA")))
        print(f"  lote {n}: {len(lote)} ventanas · {f.stat().st_size/1e6:.1f} MB "
              f"· {salidas[-1][3]} eran FUERA")
    print(f"\ntotal: {sum(s[1] for s in salidas):.1f} MB en {len(salidas)} archivos")


PLANTILLA = r"""<!doctype html><html lang="es"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Firmar lote __LOTE__/__TOTAL__</title><style>
:root{--bg:#0d0d0d;--fg:#f0f0f0;--mut:#8a8a8a;--ok:#2ecc71;--no:#e74c3c;--dud:#f1c40f;--fu:#9b59b6}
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
.hueco{background:#5a3a00;color:#ffd591}.prev{background:#3a2a5a;color:#d9c2ff}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:12px}
button{padding:20px 8px;font-size:17px;font-weight:700;border:0;border-radius:12px;
 color:#111;cursor:pointer}
.j{background:var(--ok)}.c{background:var(--no);color:#fff}
.d{background:var(--dud)}.f{background:var(--fu);color:#fff}
.t{background:#16a085;color:#fff}.p{background:#555;color:#fff}
.barra2{display:flex;gap:8px;margin-top:12px}
.barra2 button{flex:1;padding:13px;font-size:14px;background:#222;color:var(--fg);font-weight:600}
#dud.on{background:#f1c40f;color:#111}
#panelF{display:none;margin-top:12px;padding:10px;background:#161616;border-radius:10px}
#panelF.ver{display:block}
#panelF .gf{display:grid;grid-template-columns:repeat(5,1fr);gap:6px;margin-top:8px}
#panelF .gf button{padding:12px 4px;font-size:14px;background:#2a2a2a;color:var(--fg)}
#panelF .nf{width:100%;margin-top:8px;padding:11px;font-size:13px;background:#333;color:var(--mut)}
#votos{margin-top:12px;padding:10px;background:#161616;border-radius:10px;font-size:13px;display:none}
#votos.ver{display:block}
.ayuda{color:var(--mut);font-size:12.5px;margin-top:16px;border-top:1px solid #262626;padding-top:12px}
#fin{display:none;padding:16px;background:#132;border-radius:12px;margin-top:14px}
</style></head><body>
<header><span id="pos"></span><div id="barra"><i></i></div></header>
<main>
 <img id="img" alt="">
 <div class="meta" id="meta"></div>
 <div class="grid">
  <button class="j" onclick="votar('JUEGO')">JUEGO</button>
  <button class="t" onclick="votar('TOQUE_NO_RALLY')">TOQUE no-rally</button>
  <button class="c" onclick="votar('CHATARRA')">CHATARRA</button>
  <button class="f" onclick="votar('FUERA')">toque FUERA</button>
  <button class="d" onclick="votar('DUDA')">no distingo</button>
  <button class="p" onclick="votar('PENDIENTE')">PENDIENTE</button>
 </div>
 <div id="panelF"><b>¿fotograma del toque?</b> (un tap; aprox vale)
  <div class="gf" id="gf"></div>
  <button class="nf" onclick="sinFrame()">no ubico el fotograma</button>
 </div>
 <div class="barra2">
  <button onclick="ir(-1)">◀ ant</button>
  <button id="dud" onclick="toggleDud()">⚑ dudoso</button>
  <button onclick="verVotos()">modelos</button>
  <button onclick="copiar()">copiar</button>
 </div>
 <div id="votos"></div>
 <div id="fin"><b>Lote __LOTE__ terminado.</b><br>Dale <b>copiar</b> y
   pégalo en el chat.</div>
 <div class="ayuda">
  <b>JUEGO</b> toque del rally visible (pide el fotograma: un tap) ·
  <b>TOQUE no-rally</b> hay contacto físico pero no es jugada del rally
  (calentamiento, bote, pase muerto) · <b>CHATARRA</b> no hay toque ·
  <b>toque FUERA</b> jugada viva pero el contacto no se ve en el clip ·
  <b>no distingo</b> la imagen no da · <b>PENDIENTE</b> lo decides luego en
  pantalla grande (no cuenta como firma).<br>
  <b>⚑ dudoso</b>: márcalo ANTES de votar si te costó decidir — el marcador
  se calcula con y sin dudosos.<br><br>
  Los votos de los modelos están ocultos a propósito: si los ves antes te
  anclan. Tu veredicto es la verdad; ellos son contexto.
 </div>
</main>
<script>
const V=__DATOS__, N=V.length, LOTE=__LOTE__;
const K='veredictos_v43_'+LOTE;
const R=JSON.parse(localStorage.getItem(K)||'{}');
let i=0, dud=false, pend=null;
const $=id=>document.getElementById(id);
$('gf').innerHTML=Array.from({length:20},(_,n)=>
 '<button onclick="frameSel('+(n+1)+')">'+(n+1)+'</button>').join('');
function pinta(){
 const v=V[i], mio=R[v.id];
 $('img').src='data:image/webp;base64,'+v.img;
 $('pos').textContent=(i+1)+'/'+N;
 $('barra').firstElementChild.style.width=(100*Object.keys(R).length/N)+'%';
 $('meta').innerHTML='<span class="chip">'+(v.vista||'')+'</span>'+
  (v.hueco?'<span class="chip hueco">el detector dijo NO</span>':'')+
  (v.previo?'<span class="chip prev">en 3s: '+v.previo+'</span>':'')+
  (mio?'<span class="chip" style="background:#064;color:#fff">tu voto: '+mio+'</span>':'');
 $('votos').className='';
 $('panelF').className='';
 pend=null;
 dud=false; $('dud').className='';
 $('fin').style.display=Object.keys(R).length>=N?'block':'none';
}
function guardar(x,f){
 R[V[i].id]=x+(dud?'?':'')+(f?'@f'+String(f).padStart(2,'0'):'');
 localStorage.setItem(K,JSON.stringify(R));
 dud=false; $('dud').className='';
 if(i<N-1){i++;} pinta();
}
function votar(x){
 if(x==='JUEGO'||x==='TOQUE_NO_RALLY'){ pend=x; $('panelF').className='ver'; }
 else guardar(x,null);
}
function frameSel(n){ if(pend) guardar(pend,n); }
function sinFrame(){ if(pend) guardar(pend,null); }
function toggleDud(){ dud=!dud; $('dud').className=dud?'on':''; }
function ir(d){ i=Math.max(0,Math.min(N-1,i+d)); pinta(); }
function verVotos(){ const v=V[i];
 $('votos').innerHTML='<b>votaron:</b> '+Object.entries(v.votos||{})
  .map(([k,s])=>k.split('-')[0]+'='+(s?'SÍ':'no')).join(' · ');
 $('votos').className='ver'; }
function copiar(){
 const t=JSON.stringify({lote:LOTE,firmado_por:'isaac',veredictos:R});
 navigator.clipboard.writeText(t).then(()=>alert('Copiado ('+Object.keys(R).length+' ventanas). Pégalo en el chat.'),
  ()=>{ const a=document.createElement('textarea'); a.value=t; document.body.appendChild(a);
        a.select(); document.execCommand('copy'); a.remove(); alert('Copiado.'); });
}
pinta();
</script></body></html>"""


if __name__ == "__main__":
    main()
