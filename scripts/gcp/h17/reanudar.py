"""Recuperar solo la prueba solicitada y sus imágenes exactas. Implementado por OpenAI Codex."""
import json
from pathlib import Path
import re
import sys


def recover(path, job, sha, registry, tmp):
    plan = json.loads(path.read_text())
    if (plan.get("solo_l4") != 1 or plan.get("deep") != 0 or plan.get("tpu") != ""
            or plan.get("xla_module_sha256") or plan.get("comparar_l4", 1) not in (0, 1)):
        raise ValueError("Sólo se reanudan pruebas NVIDIA L4. Conserva el ID híbrido para --estado.")
    if (plan.get("job") != job or plan.get("git_base") != sha or plan.get("recovery") != 1
            or plan.get("variante") != "h17_e2e"):
        raise ValueError("El ID, la versión o el commit no coinciden con el ensayo recuperable")
    for field, pattern in (("clip_sha256", r"[0-9a-f]{64}"), ("cal_sha256", r"[0-9a-f]{64}"),
                           ("ensayo", r"[0-9a-f]{24}")):
        if not re.fullmatch(pattern, plan[field]):
            raise ValueError(f"Huella incorrecta en {field}")
    image = plan["l4"]
    if not re.fullmatch(re.escape(registry) + r"@sha256:[0-9a-f]{64}", image):
        raise ValueError("Imagen no verificada para L4")
    (tmp / "l4.image").write_text(image + "\n")
    # Los planes L4 originales comparaban siempre dos pasadas.
    fields = [str(int(plan.get("comparar_l4", 1))), plan["clip_sha256"], plan["cal_sha256"], plan["ensayo"]]
    (tmp / "modo").write_text(" ".join(fields) + "\n")


if __name__ == "__main__":
    recover(Path(sys.argv[1]), *sys.argv[2:5], Path(sys.argv[5]))
