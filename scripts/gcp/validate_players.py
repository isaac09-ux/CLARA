"""Revisión independiente del clip de la etapa 3. Solo requiere Python estándar."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

if __package__:
    from .benchmark_players import audit
else:
    from benchmark_players import audit


def _sample(data):
    """One fixed frame per second, plus the two ends of every observed track."""
    required = set(range(0, 1800, 60))
    seen = defaultdict(set)
    for g in data["track_samples"]:
        frames = [s["frame"] for s in g["samples"]]
        required.update((min(frames), max(frames)))
        for frame in frames:
            seen[frame].add(g["id"])
    return required, seen


def template(data, digest):
    required, seen = _sample(data)
    # Include only the location as a visual aid, never the model's answers.
    locations = {(s["frame"], g["id"]): [s.get("court_x"), s.get("court_y")]
                 for g in data["track_samples"] for s in g["samples"] if s["frame"] in required}
    return dict(scouting_sha256=digest, cuadros=[
        dict(frame=f, cuadro_video=f+3600, revisado=False,
             jugadoras=[dict(track_id=t, posicion_m=locations[f, t], lado=None, dorsal=None)
                        for t in sorted(seen[f])])
        for f in sorted(required)])


def evaluate(data, reference):
    required, seen = _sample(data)
    rows = {r["id"]: r for r in data["tracks"]}
    history, identities = defaultdict(list), defaultdict(set)
    checked = set()
    by_player, by_frame = {}, {}
    correct = wrong = withheld = missed = extra = unknown = 0
    for snapshot in reference["cuadros"]:
        frame = snapshot["frame"]
        if (type(frame) is not int or not 0 <= frame < 1800 or frame in checked
                or snapshot.get("cuadro_video", frame+3600) != frame+3600
                or snapshot.get("revisado") is not True or not isinstance(snapshot["jugadoras"], list)):
            raise ValueError("Cuadro inválido, repetido o sin revisar")
        checked.add(frame)
        used, labels = set(), set()
        visible = snapshot["jugadoras"]
        by_frame[str(frame)] = dict(visibles=len(visible), detectadas=len(seen[frame]))
        for label in snapshot["jugadoras"]:
            tid, side, number = label["track_id"], label["lado"], label["dorsal"]
            if tid is not None:
                if type(tid) is not int or tid not in seen[frame] or tid in used:
                    raise ValueError("Tramo duplicado o ausente del cuadro")
                used.add(tid)
            if number is None:
                unknown += 1
                continue
            key = side, number
            if (side not in ("A", "B") or type(number) is not int or not 1 <= number <= 99
                    or key in labels):
                raise ValueError("Lado o dorsal inválido o repetido")
            labels.add(key)
            stats = by_player.setdefault(f"{side}#{number}", dict(visibles=0, aciertos=0))
            stats["visibles"] += 1
            if tid is None:
                missed += 1
                continue
            row = rows[tid]
            if row["player_status"] != "confirmed":
                withheld += 1
                continue
            pid = row["player_id"]
            hit = key == (row["side"], row["identity"]["number"])
            stats["aciertos"] += int(hit)
            correct += int(hit)
            wrong += int(not hit)
            history[key].append((frame, tid, pid, hit))
            identities[pid].add(key)
        # Removing a false positive from the template cannot hide that detection.
        extra += len(seen[frame] - used)
    if not required <= checked:
        raise ValueError("Faltan cuadros requeridos de la muestra")
    switches = returns = successes = 0
    for records in history.values():
        records.sort()
        for a, b in zip(records, records[1:]):
            switches += int(a[2] != b[2])
            if a[1] != b[1]:
                returns += 1
                successes += int(a[2] == b[2] and a[3] and b[3])
    merges = sum(len(keys) > 1 for keys in identities.values())
    identified = correct + wrong
    return dict(cuadros_revisados=len(checked), aciertos=correct, errores=wrong, sin_resolver=withheld,
                sin_etiqueta=unknown, omitidas=missed, sobrantes=extra,
                precision=correct/identified if identified else None,
                por_jugadora=by_player, por_cuadro=by_frame,
                cambios_id=switches, fusiones_erroneas=merges,
                regresos_entre_tramos=returns, regresos_correctos=successes,
                muestra_aprobada=bool(correct and not (wrong or withheld or unknown or missed or extra
                                                       or switches or merges)))


def review(folder, reference_path=None):
    report = json.loads((folder/"benchmark.json").read_bytes())
    source = (folder/"con_ocr"/"scouting_data.json").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if (report["mode"] != "etapa3_ids" or report.get("error")
            or digest != report.get("scouting_sha256")):
        raise ValueError("El archivo de trayectorias no corresponde a esta medición de etapa 3")
    data = json.loads(source)
    counts = audit(data)
    if reference_path is None:
        return template(data, digest)
    raw = reference_path.read_bytes()
    reference = json.loads(raw)
    if reference["scouting_sha256"] != digest:
        raise ValueError("La revisión pertenece a otra corrida")
    result = evaluate(data, reference)
    summary = report["resumen"]
    summary["exactitud_ids"] = result
    passed = (report["passed_technical"] is True and summary["objetivo_bucle_24"] is True
              and not summary["incidencias"] and counts["cobertura_observaciones"] == 1
              and result["muestra_aprobada"])
    report.update(passed=passed, estado_calidad="muestra_aprobada" if passed else "rechazada",
                  referencia_sha256=hashlib.sha256(raw).hexdigest())
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("carpeta", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plantilla", type=Path)
    mode.add_argument("--referencia", type=Path)
    args = cli.parse_args()
    dest = args.plantilla or args.carpeta/"benchmark.validated.json"
    try:
        result = review(args.carpeta, args.referencia)
        with dest.open("x", encoding="utf-8") as out:
            json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        cli.error(str(exc))
    print(dest)
    if args.referencia:
        metrics = result["resumen"]["exactitud_ids"]
        print(result["estado_calidad"], {k: v for k, v in metrics.items() if not k.startswith("por_")})
        return 0 if result["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
