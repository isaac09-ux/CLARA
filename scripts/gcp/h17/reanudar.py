"""Recuperar solo la prueba solicitada y sus imágenes exactas. Implementado por OpenAI Codex."""
import json
from pathlib import Path
import re
import sys


def recover(path, job, sha, registry, tmp):
    plan = json.loads(path.read_text())
    if (plan.get("job") != job or plan.get("git_base") != sha or plan.get("recovery") != 1
            or plan.get("variante") != "h17_e2e" or plan.get("solo_l4") not in (0, 1)
            or plan.get("deep") not in (0, 1) or (plan["solo_l4"] and plan["deep"])):
        raise ValueError("El ID, la versión o el commit no coinciden con el ensayo recuperable")
    for field, pattern in (("clip_sha256", r"[0-9a-f]{64}"), ("cal_sha256", r"[0-9a-f]{64}"),
                           ("ensayo", r"[0-9a-f]{24}")):
        if not re.fullmatch(pattern, plan[field]):
            raise ValueError(f"Huella incorrecta en {field}")
    for role in ("tpu", "l4"):
        image = plan[role]
        if role == "tpu" and plan["solo_l4"]:
            if image:
                raise ValueError("No se esperaba TPU")
        elif not re.fullmatch(re.escape(registry) + r"@sha256:[0-9a-f]{64}", image):
            raise ValueError(f"Imagen no verificada para {role}")
        (tmp / f"{role}.image").write_text(image + "\n")
    (tmp / "modo").write_text(" ".join(str(plan[k]) for k in
                                      ("solo_l4", "deep", "clip_sha256", "cal_sha256", "ensayo")) + "\n")


if __name__ == "__main__":
    recover(Path(sys.argv[1]), *sys.argv[2:5], Path(sys.argv[5]))
