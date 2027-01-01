#!/usr/bin/env python3
"""touch_video_fusion.py — Fusión juez-de-video ⟷ detect_touches (recall de toques).

Por qué: el detector de aceleración pierde toques — no solo colocadas (el hueco
documentado): el careo del 2026-07-14 midió que pierde ataques y saques enteros
cuando el ball-track se cae (7/7 sondas honestas con contacto real según el juez
de video, 2/2 verificadas por humano). El juez (Gemini flash-lite sobre clips de
3 s elegidos por video_judge.py) es una señal de contacto INDEPENDIENTE de la
trayectoria visual. Sus hallazgos entran aquí como toques recuperados.

DISEÑO (docs/touch_video_fusion.md, panel 3 diseños × 3 jueces, jul 2026) —
segunda instancia del patrón de touch_audio_fusion: entrada 100% aditiva con
discriminador `source`, gate de fiabilidad con auto-descalificación DECLARADA y
diag top-level persistido. Lo que en audio es el offset físico, aquí son TRES
candados fail-closed (en orden):

  1. run_mismatch        el findings debe declarar audited_run_id == run.run_id
                         del scouting que se enriquece (el juez auditó ESTE
                         régimen de percepción).
  1b. enriched_mismatch  el run_id NO cambia al re-correr touch_machine con
                         otros flags (--audio-recover, --inpaint): si el sha
                         del enriched auditado difiere del que está en disco,
                         los toques contra los que se eligieron las sondas ya
                         no son los actuales → 0 inserciones (cazado en
                         revisión adversarial 2026-07-15; para esto estampa
                         video_judge el audited_enriched_sha256).
  2. sensitivity_low     los controles se re-corren en CADA partido: si la
                         sensibilidad < min_sensitivity o hay pocos controles,
                         0 inserciones (defensa contra deriva del alias del
                         modelo y gimnasios fuera del régimen validado).
  3. sample_not_verified / human_sample_failed
                         sin bloque human_verification aprobado (Isaac vio una
                         muestra de clips, video_judge.py --review), la fusión
                         se niega. La verificación humana es parte del
                         contrato, no opcional.

En cualquier reason != 'ok': passthrough deepcopy idéntico, conteos en 0 —
"0 confirmados, 0 rescatados, 0 contaminación" (el precedente del audio).

Decisiones que NO se renegocian sin releer el doc de diseño:
  - track_id=None SIEMPRE (el dictamen no trae jugadora): la fila es invisible
    para pose/aduana/biomecánica/touch_counts → 0 contaminación, nada se
    re-corre. El candidato espacial va como EVIDENCIA (vjudge_nearest_*), no
    como atribución (patrón gate_rejected_track_id).
  - SIN touches[].label: LUCIA (ir.py:702-704) asciende cualquier label
    presente a señal fuerte e ignora el label_source entrante. La acción
    APROXIMADA viaja como sustrato vjudge_action + reliability='approximate'.
    label_source='video_judge' queda reservado para v0.2 coordinado con LUCIA.
  - SIN contact_confidence: el juez no emite confianza numérica; sin física
    detrás no se escribe número (convención opcional-por-ausencia del repo).
  - El juez NUNCA descarta toques medidos (tuvo 1 falso negativo en 15
    controles): n_descartados es 0 por diseño en v0.1.
  - Corre DESPUÉS de group_into_rallies/label_touches_geometricos (divergencia
    declarada vs audio): darles seq_in_rally re-numeraría los seq existentes y
    cambiaría los labels heuristic_seq de LUCIA entre partidos ya ingestados.
    Los toques preexistentes quedan byte-idénticos; rally_id de la fila nueva
    sale por lookup de rango (clave AUSENTE si cae entre rallies).

Smoke:  python src/touch_video_fusion.py enriched.json findings.json
"""
import sys
import json
import copy

VERSION = "0.1"

# El frame de un hallazgo es el CENTRO de la ventana de sonda, no el contacto
# (el dictamen del juez no localiza dentro del clip). Cualquier consumidor que
# asuma frame exacto se equivoca hasta ±90 frames — por eso cada fila lo declara.
FRAME_PRECISION = "window_1.5s"
WARNING_ACTION = "vjudge_action es APROXIMADA (nivel heuristic_seq) — NO copiar a label"


def _passthrough(touches, diag, reason):
    diag["reason"] = reason
    return copy.deepcopy(touches), diag


def _sensibilidad_controles(windows):
    """(sensibilidad, n_controles) sobre las ventanas control SIN error del juez.

    Un control es un clip centrado en un toque que el detector SÍ vio: si el
    juez no ve contacto ahí, es un falso negativo del juez. La sensibilidad se
    recalcula por partido — el juez no vive de la validación del gimnasio
    naranja (2026-07-14): cada gimnasio/iluminación lo re-valida.
    """
    ctrl = [w for w in windows
            if w.get("tipo") == "control"
            and isinstance(w.get("juez"), dict) and "error" not in w["juez"]]
    if not ctrl:
        return None, 0
    conf = sum(1 for w in ctrl if w["juez"].get("contact"))
    return conf / len(ctrl), len(ctrl)


def _rally_id_de(frame, rallies):
    """rally_id por lookup de rango de frames, o None (clave ausente: el
    hallazgo cayó entre rallies — justo donde falló el tracking; se declara,
    no se inventa)."""
    for r in rallies or []:
        if r.get("start_frame") is not None and r.get("end_frame") is not None \
                and r["start_frame"] <= frame <= r["end_frame"]:
            return r.get("id")
    return None


def validar_human_verification(findings):
    """P0.3 (plan 2026-07-21): el resumen human_verification NO se cree — se
    RECALCULA desde las ventanas y se coteja campo por campo. → (ok, razón).
    Findings sin review_policy (v1, pre-2026-07-21) no son fusibles: se
    re-abren con --review para estampar política v2 (legacy declarado, no
    conversión automática)."""
    hv = findings.get("human_verification")
    if not isinstance(hv, dict):
        return False, "sin_bloque"
    hallazgos = [w for w in findings.get("windows", [])
                 if w.get("tipo") == "sonda"
                 and isinstance(w.get("juez"), dict)
                 and "error" not in w["juez"] and w["juez"].get("contact")]
    con_review = [w for w in hallazgos if "review" in w]
    ids_reales = [w["window_id"] for w in con_review]
    ids_estampados = hv.get("reviewed_window_ids") or []
    if len(set(ids_estampados)) != len(ids_estampados):
        return False, "ids_duplicados"
    if sorted(ids_estampados) != sorted(ids_reales):
        return False, "ids_no_coinciden"
    n_ok = sum(1 for w in con_review if w.get("review") == "s")
    n_fail = sum(1 for w in con_review if w.get("review") == "n")
    n_dud = sum(1 for w in con_review if w.get("review") == "d")
    if n_ok + n_fail + n_dud != len(con_review):
        return False, "marcas_invalidas"
    if (hv.get("n_ok"), hv.get("n_fail"), hv.get("n_dudoso")) != \
            (n_ok, n_fail, n_dud):
        return False, "contadores_no_coinciden"
    policy = findings.get("review_policy")
    if not isinstance(policy, dict):
        return False, "review_policy_ausente_v1"
    if policy.get("version") != "v2":
        return False, "review_policy_desconocida"
    requeridas = set(policy.get("required_window_ids") or [])
    if not requeridas:
        return False, "required_vacio"
    if not requeridas <= set(ids_reales):
        return False, "muestra_incompleta"
    if bool(hv.get("sample_pass")) != (n_fail == 0):
        return False, "sample_pass_incoherente"
    return True, "ok"


def fuse_video_touches(touches, findings, fps, *, run_id=None, rallies=None,
                       enable=False, max_add=10, min_sensitivity=0.8,
                       min_controls=10, min_spacing_s=None,
                       findings_sha256=None, enriched_sha256=None):
    """Fusiona los dictámenes del juez de video con los toques. → (touches, diag).

    Aditivo y opt-in: enable=False o sin findings → COPIA idéntica + diag.
    findings: dict de video_judge_findings.json (lo escribe src/video_judge.py;
    el careo_juez_video.json histórico del scratchpad NO es fusible — le faltan
    audited_run_id, candidatos y verificación; se re-audita, no se parcha).
    rallies: lista de group_into_rallies (para el lookup de rally_id).
    min_spacing_s: None (default) = derivar el anti-doble-conteo de la
    GARANTÍA DE SELECCIÓN (params.ventana_f del findings, fallback 1.5 s):
    la sonda se eligió sin toque detectado en esa ventana, así que cualquier
    toque actual dentro de ella (audio-recover, inpaint, gate distinto) es
    candidato al MISMO contacto — la sonda cae a n_omitidas_spacing.
    enriched_sha256: sha256 del enriched auditado tal como está HOY en disco;
    si difiere de findings.audited_enriched_sha256 → enriched_mismatch.
    """
    diag = {"enabled": bool(enable), "applied": False, "reliable": False,
            "reason": None, "judge_model": None, "prompt_version": None,
            "findings_sha256": findings_sha256, "audited_run_id": None,
            "n_windows": 0, "n_probes": 0, "n_controls": 0,
            "sensibilidad_controles": None,
            "n_recuperados": 0, "n_confirmados": 0, "n_descartados": 0,
            "n_excluidas_review": 0, "n_omitidas_spacing": 0,
            "n_omitidas_max_add": 0,
            "human_verification": None, "review_contract": None,
            "params": None, "warning": WARNING_ACTION}

    # 0. GUARDAS de forma: passthrough garantizado (claves y orden idénticos).
    if not enable:
        return _passthrough(touches, diag, "disabled")
    if not findings or not findings.get("windows"):
        return _passthrough(touches, diag, "no_findings")
    if not fps or fps <= 0:
        return _passthrough(touches, diag, "fps_invalido")

    windows = findings["windows"]
    diag["judge_model"] = findings.get("model")
    diag["prompt_version"] = findings.get("prompt_version")
    diag["audited_run_id"] = findings.get("audited_run_id")
    diag["n_windows"] = len(windows)
    diag["n_probes"] = sum(1 for w in windows if w.get("tipo") == "sonda")
    diag["n_controls"] = sum(1 for w in windows if w.get("tipo") == "control")
    diag["params"] = dict(findings.get("params") or {}, max_add=max_add)

    # 1. CANDADO run_mismatch: el juez debe haber auditado ESTE régimen. Sus
    # sondas se eligieron a >1.5s de los toques de ESE enriched; un findings
    # de otra corrida inyectaría duplicados con cara de hallazgo.
    if run_id is None or findings.get("audited_run_id") != run_id:
        return _passthrough(touches, diag, "run_mismatch")

    # 1b. CANDADO enriched_mismatch: el run_id no cambia al re-correr
    # touch_machine con otros flags — el sha del enriched auditado sí. Si el
    # caller lo aporta y no casa, los toques actuales NO son los auditados.
    if enriched_sha256 is not None and \
            findings.get("audited_enriched_sha256") != enriched_sha256:
        return _passthrough(touches, diag, "enriched_mismatch")

    # 2. CANDADO sensitivity_low: re-validación del juez por partido.
    sens, n_ctrl = _sensibilidad_controles(windows)
    diag["sensibilidad_controles"] = None if sens is None else round(sens, 3)
    if n_ctrl < min_controls or sens is None or sens < min_sensitivity:
        return _passthrough(touches, diag, "sensitivity_low")

    # 3. CANDADO humano: sin muestra vista y aprobada por Isaac, 0 filas.
    hv = findings.get("human_verification")
    diag["human_verification"] = hv
    if not isinstance(hv, dict) or not hv.get("reviewed_window_ids"):
        return _passthrough(touches, diag, "sample_not_verified")
    if not hv.get("sample_pass"):
        return _passthrough(touches, diag, "human_sample_failed")

    # 3b. CANDADO review_contract_invalid (P0.3): el resumen no se cree —
    # se recalcula desde las ventanas. Contadores editados, IDs fantasma,
    # muestra obligatoria incompleta o política desconocida ⇒ 0 filas.
    ok_rc, razon_rc = validar_human_verification(findings)
    diag["review_contract"] = razon_rc
    if not ok_rc:
        return _passthrough(touches, diag, "review_contract_invalid")

    out = copy.deepcopy(touches)
    diag["reliable"] = True

    # 4. ANOTAR CONTROLES: solo claves nuevas sobre toques existentes (match
    # por frame exacto — el control se centró en ese toque). Un
    # vjudge_confirmed=false es dato, no sentencia: NUNCA descarta. Las filas
    # video_recovered quedan FUERA: un control sobre ellas sería el juez
    # validándose a sí mismo, y anotarlas pisaría su vjudge_* (procedencia).
    por_frame = {}
    for t in out:
        if t.get("source") == "video_recovered":
            continue
        por_frame.setdefault(t.get("frame"), t)
    n_conf = 0
    for w in windows:
        if w.get("tipo") != "control":
            continue
        juez = w.get("juez")
        if not isinstance(juez, dict) or "error" in juez:
            continue
        t = por_frame.get(w.get("frame"))
        if t is None:
            continue
        t["vjudge_confirmed"] = bool(juez.get("contact"))
        t["vjudge_contact_type"] = juez.get("contact_type")
        t["vjudge_window_id"] = w.get("window_id")
        if juez.get("contact"):
            n_conf += 1
    diag["n_confirmados"] = n_conf

    # 5. INSERTAR SONDAS con contacto. Exclusiones declaradas:
    #    - review 'n' (falso positivo: ya tumbó el lote, cinturón extra) o
    #      'd' (dudoso: no tumba el lote pero ESA ventana no entra).
    #    - dedupe por vjudge_window_id contra toques ya presentes (idempotencia:
    #      fusionar dos veces el mismo findings no duplica).
    #    - anti-doble-conteo contra CUALQUIER toque existente, con la VENTANA
    #      DE SELECCIÓN completa (params.ventana_f, ±1.5s por default): la
    #      sonda se eligió sin toque en esa ventana, así que un toque actual
    #      dentro de ella (audio-recover, inpaint, otro gate) apunta al mismo
    #      contacto. El ±0.2s del detector NO bastaba (revisión 2026-07-15).
    #    - techo max_add (freno de presupuesto/contaminación, independiente
    #      del número de sondas del careo).
    ya_ins = {t.get("vjudge_window_id") for t in out if t.get("vjudge_window_id")}
    if min_spacing_s is not None:
        spacing = max(1, int(round(min_spacing_s * fps)))
    else:
        vf = (findings.get("params") or {}).get("ventana_f")
        spacing = int(vf) if vf else max(1, int(round(1.5 * fps)))
    ocupados = sorted(t["frame"] for t in out)
    reviewed = set(hv.get("reviewed_window_ids") or [])

    candidatas = []
    for w in windows:
        if w.get("tipo") != "sonda":
            continue
        juez = w.get("juez")
        if not isinstance(juez, dict) or "error" in juez:
            continue
        if not juez.get("contact"):
            continue
        if w.get("review") in ("n", "d"):
            diag["n_excluidas_review"] += 1
            continue
        if w.get("window_id") in ya_ins:
            continue
        candidatas.append(w)
    candidatas.sort(key=lambda w: w.get("frame", 0))

    recuperados = []
    for w in candidatas:
        frame = int(w["frame"])
        if any(abs(frame - f) < spacing for f in ocupados):
            diag["n_omitidas_spacing"] += 1
            continue
        if len(recuperados) >= max_add:
            diag["n_omitidas_max_add"] += 1
            continue
        juez = w["juez"]
        rec = {"frame": frame,
               "track_id": None,
               "is_interpolated": True,
               "source": "video_recovered",
               "video_recovered": True,
               "frame_precision": FRAME_PRECISION,
               "attribution_basis": "none",
               "vjudge_contact": True,
               "vjudge_contact_type": juez.get("contact_type"),
               "vjudge_action": juez.get("action"),
               "vjudge_action_reliability": "approximate",
               "vjudge_description": juez.get("description"),
               "vjudge_model": findings.get("model"),
               "vjudge_window_id": w.get("window_id"),
               "vjudge_human_verified": (w.get("window_id") in reviewed
                                         and w.get("review") == "s")}
        # sustrato medido por Python al elegir la sonda (nunca por el LLM):
        if w.get("ball_court_x") is not None:
            rec["court_x"] = w["ball_court_x"]
            rec["court_y"] = w.get("ball_court_y")
        cand = w.get("candidates") or []
        if cand:
            rec["vjudge_nearest_track_id"] = cand[0].get("track_id")
            rec["vjudge_nearest_dist_m"] = cand[0].get("dist_m")
        rid = _rally_id_de(frame, rallies)
        if rid is not None:
            rec["rally_id"] = rid
        recuperados.append(rec)
        ocupados.append(frame)
        ocupados.sort()

    out.extend(recuperados)
    diag["n_recuperados"] = len(recuperados)

    # 6. re-sort por frame (invariante de group_into_rallies/event_labels).
    out.sort(key=lambda t: t["frame"])
    diag["applied"] = True
    diag["reason"] = "ok"
    return out, diag


# ─── Smoke test standalone ──────────────────────────────────────────────
def _smoke(enriched_path, findings_path):
    data = json.load(open(enriched_path, encoding="utf-8"))
    findings = json.load(open(findings_path, encoding="utf-8"))
    touches = data.get("touches") or []
    if not touches:
        print("el JSON no tiene touches[] (corre src/rally_engine/engine.py primero)")
        return
    fused, diag = fuse_video_touches(
        touches, findings, data.get("fps") or 30.0,
        run_id=(data.get("run") or {}).get("run_id"),
        rallies=data.get("touch_rallies"), enable=True)
    print(f"diag: {json.dumps(diag, ensure_ascii=False)}")
    rec = sum(1 for t in fused if t.get("source") == "video_recovered")
    print(f"-> {len(fused)} toques ({rec} video-recuperados, "
          f"{diag['n_confirmados']} controles confirmados)")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if len(sys.argv) < 3:
        sys.exit("uso: python src/touch_video_fusion.py enriched.json findings.json")
    _smoke(sys.argv[1], sys.argv[2])
