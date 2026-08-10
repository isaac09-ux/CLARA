# -*- coding: utf-8 -*-
"""armar_revision.py — prepara la revisión clip-a-clip de Isaac para las 60
ventanas candidatas de la batería nueva.

PRIVACIDAD (candado duro): son caras de menores. La revisión es un archivo
HTML **local** con imágenes locales — NO se publica como artifact ni se sube
a ningún servicio. Por eso las rutas son relativas y no hay base64 ni CDN.

Diseño de la herramienta: la pregunta es "¿hubo un TOQUE DE JUEGO?", y eso se
ve en el MOVIMIENTO, no en una foto. Así que cada ventana se reproduce como
flipbook de sus 12 fotogramas (igual que lo vio el juez), con:
  - barra espaciadora = play/pausa, flechas = frame a frame
  - J = JUEGO · C = CHATARRA · D = no distingo · F = fuera de ventana
  - los votos de los 5 jueces visibles DESPUÉS de decidir (para no sesgarlo)
  - guardado en localStorage + botón para exportar el JSON firmado

El veredicto de Isaac es la VERDAD; los votos de los modelos son contexto.

LA TECLA F (2026-08-10, observación de Isaac): existen ventanas donde el
rally SÍ está vivo pero el toque cae fuera del clip de 3 s. Eso no es error
de nadie — es la clase mal definida y la ventana corta. Si Isaac tuviera que
meterlas a fuerza en JUEGO o CHATARRA, su firma codificaría una regla tácita
irreproducible (contra su propia doctrina: "GT con la forma de la métrica río
abajo"). Con F se registran aparte y separan **defecto de ventana** de
**defecto de juez**: las F son evidencia para dimensionar CLIP_S en v4.3, NO
fallos de los modelos, y se excluyen del scoring hasta que la clase se
redefina.

Ojo con el otro fenómeno que se le parece y NO es lo mismo: de las 25
ventanas donde un solo juez dice SÍ, 18 son mimo — y al menos una está
verificada a ojo como alucinación (dijo "toque de colocada" donde el balón
rodaba muerto y las jugadoras festejaban). Eso sí lo mata la firma.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
CAND = RAIZ / "scratchpad/candidatos_bateria/candidatos.jsonl"
ANCHO = 960
sys.stdout.reconfigure(encoding="utf-8")

# v4.3 (2026-08-10): mismas 60 ventanas, ventana de 5 s / 20 fotogramas.
# La firma de 3 s NO se hereda como verdad — dos segundos más pueden revelar
# un toque, así que una CHATARRA de antes puede ser JUEGO ahora. Se PRECARGA
# como "previo" para que Isaac confirme rápido lo obvio y se concentre en las
# 33 que quedaron FUERA, que son las que este re-corte existe para rescatar.
V43 = "--v3" not in sys.argv
NATIVO = RAIZ / ("out/bateria_nueva/frames_v43" if V43
                 else "out/bateria_nueva/frames_nativo")
DEST = RAIZ / ("scratchpad/candidatos_bateria/revision_v43" if V43
               else "scratchpad/candidatos_bateria/revision")
N_FRAMES = 20 if V43 else 12
PREVIO = RAIZ / "scratchpad/candidatos_bateria/veredictos_isaac_2026-08-10.json"


def main():
    cands = [json.loads(x) for x in CAND.read_text(encoding="utf-8").splitlines() if x.strip()]
    (DEST / "frames").mkdir(parents=True, exist_ok=True)
    listos = 0
    for c in cands:
        src, dst = NATIVO / c["id"], DEST / "frames" / c["id"]
        if len(sorted(dst.glob("f*.jpg"))) >= N_FRAMES:
            listos += 1
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("f*.jpg"))[:N_FRAMES]:
            subprocess.run(["ffmpeg", "-y", "-i", str(f), "-vf",
                            f"scale='min(iw,{ANCHO})':-2", "-q:v", "3",
                            str(dst / f.name)], capture_output=True)
        listos += 1
    print(f"frames de revisión listos: {listos}/{len(cands)} ventanas")

    # payload para el HTML (sin verdad: solo contexto)
    prev = {}
    if PREVIO.exists():
        prev = json.loads(PREVIO.read_text(encoding="utf-8"))["veredictos"]
    datos = [{
        "id": c["id"], "vista": c.get("vista"), "video": c.get("video"),
        "tier": None, "fps": c.get("fps"),
        "votos": c.get("votos", {}), "p": c.get("p_toque"),
        "dif": c.get("dificultad"), "hueco": bool(c.get("recall_hole")),
        "relleno": bool(c.get("relleno_balance")),
        "previo": prev.get(c["id"]),
    } for c in cands]
    # las que quedaron FUERA primero: son las que este re-corte rescata
    datos.sort(key=lambda d: (d.get("previo") != "FUERA", d["id"]))
    (DEST / "datos.js").write_text(
        f"window.NFRAMES = {N_FRAMES};\nwindow.VENTANAS = "
        + json.dumps(datos, ensure_ascii=False) + ";", encoding="utf-8")
    (DEST / "revisar.html").write_text(HTML, encoding="utf-8")
    peso = sum(f.stat().st_size for f in DEST.rglob("*.jpg")) / 1e6
    print(f"peso de las imágenes: {peso:.0f} MB")
    print(f"\nABRIR:  {DEST / 'revisar.html'}")
    print("(archivo LOCAL — no se sube a ningún lado; son caras de menores)")


HTML = r"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<title>Firma de la batería nueva — 60 ventanas</title>
<style>
 :root{--bg:#111;--fg:#eee;--mut:#888;--ok:#2ecc71;--no:#e74c3c;--dud:#f1c40f}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);
   font:15px/1.5 system-ui,sans-serif}
 header{position:sticky;top:0;background:#000;padding:10px 16px;
   display:flex;gap:16px;align-items:center;border-bottom:1px solid #333;z-index:5}
 #barra{height:6px;background:#333;flex:1;border-radius:3px;overflow:hidden}
 #barra i{display:block;height:100%;background:var(--ok);width:0}
 main{max-width:1000px;margin:0 auto;padding:16px}
 #img{width:100%;background:#000;border-radius:8px;display:block}
 .meta{display:flex;gap:14px;flex-wrap:wrap;color:var(--mut);font-size:13px;margin:10px 0}
 .chip{background:#222;padding:3px 9px;border-radius:99px}
 .hueco{background:#5a3a00;color:#ffd591}
 .btns{display:flex;gap:10px;margin:14px 0}
 button{flex:1;padding:14px;font-size:16px;font-weight:600;border:0;
   border-radius:8px;cursor:pointer;background:#222;color:var(--fg)}
 button.j{background:var(--ok);color:#000} button.c{background:var(--no)}
 button.d{background:var(--dud);color:#000}
 button.f{background:#8e44ad}
 #votos{margin-top:12px;padding:12px;background:#1a1a1a;border-radius:8px;
   font-size:13px;display:none}
 #votos.ver{display:block}
 .ayuda{color:var(--mut);font-size:12px;margin-top:18px;border-top:1px solid #333;padding-top:12px}
 .hecho{color:var(--ok)}
</style></head><body>
<header>
  <b id="pos">1/60</b><div id="barra"><i></i></div>
  <span id="cuenta" class="hecho"></span>
  <button style="flex:0;padding:8px 14px" onclick="exportar()">Exportar JSON</button>
</header>
<main>
  <img id="img" alt="">
  <div class="meta" id="meta"></div>
  <div class="btns">
    <button class="j" onclick="votar('JUEGO')">J — JUEGO</button>
    <button class="c" onclick="votar('CHATARRA')">C — CHATARRA</button>
    <button class="d" onclick="votar('DUDA')">D — no distingo</button>
    <button class="f" onclick="votar('FUERA')">F — juego, toque fuera</button>
  </div>
  <div id="votos"></div>
  <div class="ayuda">
    <b>espacio</b> play/pausa · <b>← →</b> frame a frame ·
    <b>J / C / D / F</b> votar · <b>P</b> ventana anterior ·
    <b>V</b> ver qué votaron los modelos<br>
    Tu veredicto es la VERDAD. Los votos de los modelos se ocultan a
    propósito para no sesgarte — se ven con V o después de votar.<br><br>
    <b>F = hay juego pero el toque queda fuera del clip.</b> No es JUEGO ni
    CHATARRA: es que la ventana de 3 s se quedó corta. Se registran aparte
    para dimensionar el clip en v4.3 y NO cuentan como fallo de los modelos.
    Úsala sin culpa — meter esas a fuerza en J o C es lo que ensucia la vara.
  </div>
</main>
<script src="datos.js"></script>
<script>
const V=window.VENTANAS, N=V.length, NF=window.NFRAMES||12;
let i=0, f=0, tocando=true, timer=null;
const R=JSON.parse(localStorage.getItem('veredictos_bateria')||'{}');
const $=id=>document.getElementById(id);
function pinta(){
  const v=V[i];
  $('img').src=`frames/${v.id}/f${String(f+1).padStart(2,'0')}.jpg`;
  $('pos').textContent=`${i+1}/${N}`;
  $('barra').firstElementChild.style.width=(100*Object.keys(R).length/N)+'%';
  $('cuenta').textContent=`${Object.keys(R).length} firmadas`;
  const mio=R[v.id];
  $('meta').innerHTML=
    `<span class="chip">${v.vista||'?'}</span>`+
    `<span class="chip">frame ${f+1}/${NF}</span>`+
    (v.hueco?`<span class="chip hueco">hueco de recall — el detector dijo NO</span>`:'')+
    (v.relleno?`<span class="chip">relleno de balance</span>`:'')+
    (v.previo?`<span class="chip" style="background:#3a2a5a">en 3s dijiste: ${v.previo}</span>`:'')+
    (mio?`<span class="chip" style="background:#064">tu voto: ${mio}</span>`:'');
  $('votos').innerHTML='<b>votaron:</b> '+Object.entries(v.votos||{})
    .map(([k,s])=>`${k.split('-')[0]}=${s?'SÍ':'no'}`).join(' · ');
  $('votos').className = mio ? 'ver' : '';
}
function paso(){ f=(f+1)%NF; pinta(); }
function play(on){ tocando=on; clearInterval(timer);
  if(on) timer=setInterval(paso,180); }
function ir(d){ i=(i+d+N)%N; f=0; pinta(); play(true); }
function votar(x){ R[V[i].id]=x;
  localStorage.setItem('veredictos_bateria',JSON.stringify(R));
  pinta(); setTimeout(()=>ir(1),350); }
function exportar(){
  const b=new Blob([JSON.stringify({firmado_por:'isaac',
    fecha:new Date().toISOString(),veredictos:R},null,1)],{type:'application/json'});
  const a=document.createElement('a'); a.href=URL.createObjectURL(b);
  a.download='veredictos_bateria_nueva.json'; a.click();
}
addEventListener('keydown',e=>{
  const k=e.key.toLowerCase();
  if(k===' '){e.preventDefault();play(!tocando);}
  else if(e.key==='ArrowRight'){play(false);f=(f+1)%NF;pinta();}
  else if(e.key==='ArrowLeft'){play(false);f=(f+NF-1)%NF;pinta();}
  else if(k==='j')votar('JUEGO'); else if(k==='c')votar('CHATARRA');
  else if(k==='d')votar('DUDA'); else if(k==='f')votar('FUERA');
  else if(k==='p')ir(-1);
  else if(k==='v')$('votos').className='ver';
});
pinta(); play(true);
</script></body></html>"""


if __name__ == "__main__":
    main()
