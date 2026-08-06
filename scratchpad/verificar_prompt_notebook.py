# -*- coding: utf-8 -*-
"""
verificar_prompt_notebook.py — el prompt del notebook debe ser
BYTE-IDÉNTICO al que produjo las etiquetas.

Si difieren en una coma, el modelo se entrena contra un contrato distinto
del que generó su verdad. Es el tipo de error que no rompe nada, no
avisa, y solo se paga en la métrica final sin que nadie sepa por qué.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\isaac\CLARA\scratchpad")
sys.stdout.reconfigure(encoding="utf-8")
from maestro_etiquetas import PROMPT_V3 as CANON  # noqa: E402

ruta = Path(sys.argv[1] if len(sys.argv) > 1
            else r"C:\Users\isaac\CLARA\clara_alba_v3.ipynb")
nb = json.loads(ruta.read_text(encoding="utf-8"))

celda = next((c for c in nb["cells"]
              if c["cell_type"] == "code"
              and "PROMPT_V3 = (" in "".join(c["source"])), None)
if celda is None:
    sys.exit("⛔ no encontré la celda con PROMPT_V3")

# se ejecuta SOLO la asignación del prompt, en un espacio vacío
src = "".join(celda["source"])
ini = src.index("PROMPT_V3 = (")
fin = src.index("\n)", ini) + 2
ns = {}
exec(src[ini:fin], ns)                                    # noqa: S102
delnb = ns["PROMPT_V3"]

h1 = hashlib.sha256(CANON.encode()).hexdigest()[:16]
h2 = hashlib.sha256(delnb.encode()).hexdigest()[:16]
print(f"fábrica  : {len(CANON):4d} chars · {h1}")
print(f"notebook : {len(delnb):4d} chars · {h2}")

if CANON == delnb:
    print("\n✅ IDÉNTICOS — el notebook entrena contra el mismo contrato "
          "que generó las etiquetas")
    sys.exit(0)

print("\n⛔ DIFIEREN. Primera divergencia:")
for i, (a, b) in enumerate(zip(CANON, delnb)):
    if a != b:
        print(f"  posición {i}")
        print(f"    fábrica  ...{CANON[max(0,i-40):i+40]!r}")
        print(f"    notebook ...{delnb[max(0,i-40):i+40]!r}")
        break
else:
    corto, largo = sorted((CANON, delnb), key=len)
    print(f"  uno es prefijo del otro; sobra: {largo[len(corto):]!r}")
sys.exit(1)
