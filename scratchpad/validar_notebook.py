# -*- coding: utf-8 -*-
"""
validar_notebook.py — ¿compila cada celda de código del notebook?

Un notebook con un typo se descubre a los 40 minutos, con la GPU
encendida y el bundle ya bajado. Esto lo descubre en un segundo.
Las líneas mágicas (!cmd, %%capture) no son Python: se neutralizan.
"""
import ast
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ruta = Path(sys.argv[1] if len(sys.argv) > 1
            else r"C:\Users\isaac\CLARA\clara_alba_v3.ipynb")
nb = json.loads(ruta.read_text(encoding="utf-8"))

mal = 0
# Primero lo que casi se me escapa: si las líneas de `source` no llevan
# su '\n', ''.join() las pega todas en un renglón. El notebook abre pero
# no corre, y ast.parse sobre la lista ya partida NO lo detecta — hay que
# mirar el TEXTO RECONSTRUIDO, que es lo que verá Jupyter.
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    if len(c["source"]) > 1 and "\n" not in src:
        mal += 1
        print(f"  celda {i}: {len(c['source'])} líneas pero el texto "
              f"reconstruido no tiene NINGÚN salto — se colapsa en un renglón")

for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    lineas = "".join(c["source"]).split("\n")
    limpio = []
    sigue_magia = False        # un `!cmd \` continúa en la línea siguiente
    for ln in lineas:
        s = ln.lstrip()
        sangria = " " * (len(ln) - len(s))
        if sigue_magia:
            # línea vacía, NO 'pass' con su sangría: la continuación de un
            # `!cmd \` suele ir más indentada que el comando, y un 'pass'
            # ahí da "unexpected indent" (falso positivo)
            limpio.append("")
            sigue_magia = s.endswith("\\")
        elif s.startswith(("!", "%")):
            limpio.append(sangria + "pass")
            sigue_magia = s.endswith("\\")
        else:
            limpio.append(ln)
    texto = "\n".join(limpio)
    try:
        ast.parse(texto)
    except SyntaxError as e:
        mal += 1
        print(f"  celda {i} · línea {e.lineno}: {e.msg}")
        if e.lineno and e.lineno <= len(limpio):
            print(f"     >> {limpio[e.lineno - 1][:95]}")

n_cod = sum(1 for c in nb["cells"] if c["cell_type"] == "code")
print(f"\n{ruta.name}: {len(nb['cells'])} celdas, {n_cod} de código")
print("✅ todas compilan" if not mal else f"⛔ {mal} con error de sintaxis")
sys.exit(1 if mal else 0)
