"""Suite de pruebas 100 % CPU (sin descargas de Hugging Face) para la integración
Cloudflare Clef (`clef-flash` + `clef-2`) en cascada asíncrona para CLARA.

Cubre los 5 criterios obligatorios:
  1. Validación anti-fugas (`clara_clef_data.py`): rechaza todas las claves prohibidas
     en `record.state` (incluso anidadas), `solo_plantilla`, casos duplicados e índices
     de vistas no consecutivos.
  2. Compuertas conservadoras y carga de bundle (`clara_clef_referee.py`):
     - `offload_ngram_to_cpu=True` automático en `clef-2` (omitido si el loader no lo acepta);
     - cabeza `joint_head.safetensors` cargada en FP32 sobre backbone congelado;
     - forward dentro de `torch.no_grad()` (nunca `torch.inference_mode()`);
     - guard de proceso que prohíbe cargar `clef-flash` y `clef-2` simultáneamente;
     - `Temperature Scaling` exacto;
     - `'otro'` nunca dispara `confirmar_observacion`;
     - `continuidad` bloquea `proponer_asociacion` si `p_distinta + p_mezcla_interna > 0.02`.
  3. Cascada completa end-to-end (`clara_clef_cascade.py`):
     `cascade_stage1` → `escalados_clef2.jsonl` → `cascade_stage2` → `merge`,
     más `flash_only` y `clef2_only`.
  4. Extractor multi-partido (`clara_clef_extractor.py`) validado con `clara_clef_data`.
  5. Aislamiento de dependencias en `requirements-clef.txt` (cero dependencias prohibidas).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from clara_clef_cascade import (  # noqa: E402
    CONFUSABLE_DORSAL_PAIRS,
    evaluate_stage1_escalation,
    is_confusable_pair,
    main as cascade_main,
    merge_cascade_verdicts,
    run_cascade_stage1,
    run_cascade_stage2,
    run_single_model_queue,
)
from clara_clef_data import (  # noqa: E402
    ClefValidationError,
    FORBIDDEN_STATE_KEYS,
    OBSTACULO_OPTIONS,
    RELACION_OPTIONS,
    build_continuity_record,
    build_dorsal_record,
    load_jsonl,
    validate_jsonl_records,
    validate_record,
)
from clara_clef_extractor import extract_clef_cases  # noqa: E402
from clara_clef_referee import (  # noqa: E402
    ClaraClefReferee,
    apply_temperature_scaling,
    compute_continuity_suggestion,
    compute_dorsal_suggestion,
)


def _dummy_images(n: int = 2) -> list[Image.Image]:
    return [Image.new("RGB", (32, 48), color=(40, 80, 120)) for _ in range(n)]


def _make_manifest_bundle(
    root: Path,
    *,
    name: str,
    base_model_id: str,
    temperatures: dict[str, float] | None = None,
    with_head_weights: bool = False,
) -> Path:
    bdir = root / name
    bdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": "clara_clef_v1",
        "base_model_id": base_model_id,
        "temperatures": temperatures or {"lectura": 1.0, "obstaculo": 1.0, "relacion": 1.0},
    }
    (bdir / "clara_clef_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if with_head_weights:
        head = nn.Linear(4, 4)
        with torch.no_grad():
            head.weight.fill_(0.25)
            head.bias.fill_(0.10)
        # Guardar en float16 a propósito para verificar que ClaraClefReferee la promueve a FP32
        tensors = {k: v.to(dtype=torch.float16) for k, v in head.state_dict().items()}
        save_file(tensors, str(bdir / "joint_head.safetensors"))
    return bdir


def _make_mock_backbone_dir(root: Path, *, name: str, supports_offload_ngram: bool) -> Path:
    """Crea un directorio backbone local con un `joint_schema_model.py` simulado (0 red)."""
    bdir = root / name
    bdir.mkdir(parents=True, exist_ok=True)

    sig_extra = ", offload_ngram_to_cpu=False" if supports_offload_ngram else ""
    code = f"""
import torch
import torch.nn as nn

LAST_LOAD_KWARGS = {{}}
LAST_FORWARD_STATE = {{}}

class _FakeClefModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(4, 4)
        self.joint_head = nn.Linear(4, 4)

    def forward(self, record, images=None):
        LAST_FORWARD_STATE["grad_enabled"] = torch.is_grad_enabled()
        LAST_FORWARD_STATE["inference_mode"] = torch.is_inference_mode_enabled()
        LAST_FORWARD_STATE["head_dtype"] = str(self.joint_head.weight.dtype)
        LAST_FORWARD_STATE["backbone_requires_grad"] = any(p.requires_grad for p in self.backbone.parameters())
        out = {{}}
        for q_name, q_spec in record["questions"].items():
            opts = q_spec.get("options") or q_spec.get("criteria")
            logits = [0.0 for _ in opts]
            logits[0] = 4.0
            out[q_name] = torch.tensor(logits, dtype=torch.float32)
        return {{"question_logits": out}}

def load_release_model(path, device="cpu", torch_dtype=None{sig_extra}):
    LAST_LOAD_KWARGS.clear()
    LAST_LOAD_KWARGS["path"] = path
    LAST_LOAD_KWARGS["device"] = device
    LAST_LOAD_KWARGS["torch_dtype"] = str(torch_dtype)
    {"LAST_LOAD_KWARGS['offload_ngram_to_cpu'] = offload_ngram_to_cpu" if supports_offload_ngram else ""}
    return _FakeClefModel(), {{"mock_processor": True}}
"""
    (bdir / "joint_schema_model.py").write_text(code, encoding="utf-8")
    return bdir


class TestClefSchemaAndAntiLeakValidation(unittest.TestCase):
    """Criterio 1: Validación estricta `clara_clef_v1` y bloqueo recursivo de fugas."""

    def test_valid_dorsal_and_continuity_records_pass(self):
        d_rec = build_dorsal_record(
            caso="p1_d_001",
            partido="partido_test",
            vistas=[{"cuadro": 10}, {"cuadro": 25}],
            image_refs=["crops/v0.jpg", "crops/v1.jpg"],
            candidate_numbers=[7, 18, 19],
            ambito="side:A",
        )
        c_rec = build_continuity_record(
            caso="p1_c_001",
            partido="partido_test",
            modo="entre_tramos",
            fps=60.0,
            delta_cuadros=42,
            ambito="side:B",
            vistas=[{"tramo": "antes", "cuadro": 100}, {"tramo": "despues", "cuadro": 142}],
            image_refs=["crops/c0.jpg", "crops/c1.jpg"],
            coseno_radio=0.9612,
        )
        validated = validate_jsonl_records([d_rec, c_rec])
        self.assertEqual(len(validated), 2)
        self.assertEqual(
            set(c_rec["questions"]["relacion"]["options"]),
            set(RELACION_OPTIONS),
        )

    def test_every_forbidden_key_rejected_at_root_and_nested_in_state(self):
        base = build_dorsal_record(
            caso="p1_leak",
            partido="partido_test",
            vistas=[{"cuadro": 10}, {"cuadro": 20}],
            image_refs=["a.jpg", "b.jpg"],
            candidate_numbers=[7, 11],
        )
        for key in sorted(FORBIDDEN_STATE_KEYS):
            with self.subTest(location="state_root", key=key):
                bad = copy.deepcopy(base)
                bad["state"][key] = "leaked"
                with self.assertRaises(ClefValidationError):
                    validate_record(bad)

            with self.subTest(location="state_nested_vista", key=key):
                bad_nested = copy.deepcopy(base)
                bad_nested["state"]["vistas"][1][key] = "leaked_nested"
                with self.assertRaises(ClefValidationError):
                    validate_record(bad_nested)

    def test_rejects_bad_view_indices_duplicates_solo_plantilla_and_bad_tasks(self):
        base = build_dorsal_record(
            caso="p1_bad",
            partido="partido_test",
            vistas=[{"cuadro": 10}, {"cuadro": 20}],
            image_refs=["a.jpg", "b.jpg"],
            candidate_numbers=[7, 11],
        )

        # Índices mal ordenados / no consecutivos
        for bad_indices in ([0, 2], [1, 2], [1, 0], [0, 0]):
            bad = copy.deepcopy(base)
            for i, idx_val in enumerate(bad_indices):
                bad["state"]["vistas"][i]["indice"] = idx_val
            with self.assertRaises(ClefValidationError):
                validate_record(bad)

        # Desajuste len(vistas) != len(image_refs)
        mismatch = copy.deepcopy(base)
        mismatch["image_refs"].append("c.jpg")
        with self.assertRaises(ClefValidationError):
            validate_record(mismatch)

        # solo_plantilla prohibido
        plantilla = copy.deepcopy(base)
        plantilla["meta"]["solo_plantilla"] = True
        with self.assertRaises(ClefValidationError):
            validate_record(plantilla)

        # meta.partido faltante
        no_match = copy.deepcopy(base)
        no_match["meta"]["partido"] = ""
        with self.assertRaises(ClefValidationError):
            validate_record(no_match)

        # meta.caso duplicado en JSONL
        with self.assertRaises(ClefValidationError):
            validate_jsonl_records([base, copy.deepcopy(base)])

        # Continuidad con modo inválido o coseno_radio fuera de [-1, 1]
        c_bad = build_continuity_record(
            caso="c_bad",
            partido="partido_test",
            modo="frontera_interna",
            fps=60.0,
            delta_cuadros=5,
            ambito="side:A",
            vistas=[{"tramo": "antes"}, {"tramo": "despues"}],
            image_refs=["a.jpg", "b.jpg"],
        )
        c_bad["state"]["modo"] = "otro_modo"
        with self.assertRaises(ClefValidationError):
            validate_record(c_bad)

        c_cos = build_continuity_record(
            caso="c_cos",
            partido="partido_test",
            modo="entre_tramos",
            fps=60.0,
            delta_cuadros=12,
            ambito="side:A",
            vistas=[{"tramo": "antes"}, {"tramo": "despues"}],
            image_refs=["a.jpg", "b.jpg"],
        )
        c_cos["state"]["coseno_radio"] = 1.45
        with self.assertRaises(ClefValidationError):
            validate_record(c_cos)


class TestClefRefereeBundleLoadingAndConservativeGates(unittest.TestCase):
    """Criterio 2: Bundle loader (FP32 head, offload_ngram, guard), Temperature Scaling y compuertas."""

    def test_missing_joint_head_fails_before_backbone(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as td:
            for name in ("clef-flash", "clef-2"):
                folder = _make_manifest_bundle(Path(td), name=name, base_model_id=f"Cloudflare/{name}")
                loader = Mock()
                with self.assertRaisesRegex(FileNotFoundError, "joint_head"):
                    ClaraClefReferee(folder, device="cpu", runtime_loader=loader)
                loader.assert_not_called()

    def test_bundle_loading_offload_ngram_fp32_head_no_grad_and_single_model_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            flash_bundle = _make_manifest_bundle(
                root,
                name="clara_clef_v1_pilot_bundle",
                base_model_id="Cloudflare/clef-flash",
                temperatures={"lectura": 1.4, "obstaculo": 1.2, "relacion": 1.1},
                with_head_weights=True,
            )
            clef2_bundle = _make_manifest_bundle(
                root,
                name="clara_clef2_v1_bundle",
                base_model_id="Cloudflare/clef-2",
                temperatures={"lectura": 1.6, "obstaculo": 1.1, "relacion": 1.25},
                with_head_weights=True,
            )
            flash_bb = _make_mock_backbone_dir(root, name="bb_flash", supports_offload_ngram=False)
            clef2_bb = _make_mock_backbone_dir(root, name="bb_clef2", supports_offload_ngram=True)

            d_rec = build_dorsal_record(
                caso="load_d1",
                partido="p_load",
                vistas=[{"cuadro": 10}, {"cuadro": 20}],
                image_refs=["v0.jpg", "v1.jpg"],
                candidate_numbers=[7, 14],
            )

            # 1) Cargar clef-flash: no pasa offload_ngram_to_cpu; cabeza en FP32; bloquea clef-2 simultáneo
            with ClaraClefReferee(flash_bundle, device="cpu", backbone_dir=flash_bb) as ref_flash:
                self.assertEqual(ref_flash.model_name, "clef-flash")
                self.assertFalse(ref_flash.offload_ngram_used)
                self.assertTrue(ref_flash.head_loaded)
                self.assertEqual(ref_flash.model.joint_head.weight.dtype, torch.float32)

                # Prohibido cargar clef-2 mientras clef-flash sigue abierto
                with self.assertRaises(RuntimeError):
                    ClaraClefReferee(clef2_bundle, device="cpu", backbone_dir=clef2_bb)

                out = ref_flash.verify_dorsal(d_rec, images=_dummy_images(2))
                self.assertEqual(out["model"], "clef-flash")
                self.assertFalse(ref_flash.jsm.LAST_FORWARD_STATE["grad_enabled"])
                self.assertFalse(ref_flash.jsm.LAST_FORWARD_STATE["inference_mode"])
                self.assertEqual(ref_flash.jsm.LAST_FORWARD_STATE["head_dtype"], "torch.float32")
                self.assertFalse(ref_flash.jsm.LAST_FORWARD_STATE["backbone_requires_grad"])

            # 2) Tras cerrar clef-flash, clef-2 carga y activa offload_ngram_to_cpu=True automáticamente
            with ClaraClefReferee(clef2_bundle, device="cpu", backbone_dir=clef2_bb) as ref_c2:
                self.assertEqual(ref_c2.model_name, "clef-2")
                self.assertTrue(ref_c2.offload_ngram_used)
                self.assertTrue(ref_c2.jsm.LAST_LOAD_KWARGS.get("offload_ngram_to_cpu"))
                self.assertTrue(ref_c2.head_loaded)
                self.assertEqual(ref_c2.model.joint_head.weight.dtype, torch.float32)

    def test_temperature_scaling_and_conservative_dorsal_and_continuity_gates(self):
        # 1) Temperature Scaling exacto
        opts = ["n_7", "n_14", "otro", "parcial", "ilegible", "objetivo_incierto"]
        logits = [4.0, 2.0, 0.0, 0.0, 0.0, 0.0]
        p_t1 = apply_temperature_scaling(logits, opts, temperature=1.0)
        p_t2 = apply_temperature_scaling(logits, opts, temperature=2.0)
        p_t05 = apply_temperature_scaling(logits, opts, temperature=0.5)
        self.assertAlmostEqual(sum(p_t1.values()), 1.0, places=6)
        self.assertAlmostEqual(sum(p_t2.values()), 1.0, places=6)
        self.assertGreater(p_t05["n_7"], p_t1["n_7"])
        self.assertLess(p_t2["n_7"], p_t1["n_7"])

        # 2) 'otro' NUNCA dispara confirmar_observacion, incluso con probabilidad 0.99
        obs_clean = {o: (0.95 if o == "ninguno" else 0.01) for o in OBSTACULO_OPTIONS}
        lect_otro = {o: (0.99 if o == "otro" else 0.002) for o in opts}
        sug_otro, info_otro, _ = compute_dorsal_suggestion(lect_otro, obs_clean)
        self.assertEqual(sug_otro, "conflicto_otro_buscar_vista")
        self.assertIsNone(info_otro["dorsal_number"])

        # 3) Umbral independiente del 0.85 del OCR: 0.87 NO confirma (requiere >= 0.90)
        obs_red = {o: (0.85 if o == "red" else 0.03) for o in OBSTACULO_OPTIONS}
        lect_087 = {o: (0.87 if o == "n_7" else 0.026) for o in opts}
        sug_087, _, _ = compute_dorsal_suggestion(lect_087, obs_red)
        self.assertEqual(sug_087, "buscar_evidencia_por_red")

        # 4) Dorsal concreto >= 0.90 sí confirma
        lect_095 = {o: (0.95 if o == "n_7" else 0.01) for o in opts}
        sug_095, info_095, _ = compute_dorsal_suggestion(lect_095, obs_clean)
        self.assertEqual(sug_095, "confirmar_observacion")
        self.assertEqual(info_095["dorsal_number"], 7)

        # 5) Continuidad bloquea proponer_asociacion si p_distinta + p_mezcla_interna > 0.02
        rel_risky = {"misma": 0.96, "distinta": 0.02, "mezcla_interna": 0.01, "incierta": 0.01}
        sug_risky, info_risky = compute_continuity_suggestion(rel_risky)
        self.assertEqual(sug_risky, "revision_pendiente")
        self.assertAlmostEqual(info_risky["conflict_risk"], 0.03, places=6)

        # 6) Continuidad aprueba solo con p_misma >= 0.92 Y riesgo <= 0.02
        rel_safe = {"misma": 0.95, "distinta": 0.008, "mezcla_interna": 0.005, "incierta": 0.037}
        sug_safe, _ = compute_continuity_suggestion(rel_safe)
        self.assertEqual(sug_safe, "proponer_asociacion")

        # 7) Mezcla interna >= 0.70 -> aislar_y_resegmentar; distinta >= 0.70 -> bloquear_union_o_revisar_frontera
        sug_mix, _ = compute_continuity_suggestion(
            {"misma": 0.10, "distinta": 0.10, "mezcla_interna": 0.75, "incierta": 0.05}
        )
        self.assertEqual(sug_mix, "aislar_y_resegmentar")

        sug_dist, _ = compute_continuity_suggestion(
            {"misma": 0.08, "distinta": 0.80, "mezcla_interna": 0.05, "incierta": 0.07}
        )
        self.assertEqual(sug_dist, "bloquear_union_o_revisar_frontera")


class TestClefCascadeEndToEnd(unittest.TestCase):
    """Criterio 3: Cascada completa `cascade_stage1` -> `escalados_clef2` -> `cascade_stage2` -> `merge`."""

    def test_full_cascade_escalation_rules_and_merge_provenance(self):
        # Verificar pares confusos obligatorios
        for a, b in ((18, 19), (16, 19), (2, 8), (3, 23), (1, 11)):
            self.assertTrue(is_confusable_pair(a, b))
            self.assertIn(frozenset({a, b}), CONFUSABLE_DORSAL_PAIRS)
        self.assertFalse(is_confusable_pair(7, 14))

        # Construir cola mixta de 7 casos cubriendo cada regla de cierre/escalamiento
        rec_clean = build_dorsal_record(
            caso="c_clean_7", partido="p_casc",
            vistas=[{"cuadro": 10}], image_refs=["i0.jpg"], candidate_numbers=[7, 14],
        )
        rec_confusable = build_dorsal_record(
            caso="c_conf_18_19", partido="p_casc",
            vistas=[{"cuadro": 20}], image_refs=["i1.jpg"], candidate_numbers=[18, 19, 7],
        )
        rec_otro = build_dorsal_record(
            caso="c_otro", partido="p_casc",
            vistas=[{"cuadro": 30}], image_refs=["i2.jpg"], candidate_numbers=[4, 5],
        )
        rec_low_obs = build_dorsal_record(
            caso="c_low_red", partido="p_casc",
            vistas=[{"cuadro": 40}], image_refs=["i3.jpg"], candidate_numbers=[12, 15],
        )
        rec_narrow = build_dorsal_record(
            caso="c_narrow", partido="p_casc",
            vistas=[{"cuadro": 50}], image_refs=["i4.jpg"], candidate_numbers=[5, 12],
        )
        rec_track_conflict = build_dorsal_record(
            caso="c_track_conf", partido="p_casc",
            vistas=[{"cuadro": 60}], image_refs=["i5.jpg"], candidate_numbers=[7, 9],
        )
        rec_cont = build_continuity_record(
            caso="c_cont_01", partido="p_casc",
            modo="entre_tramos", fps=60.0, delta_cuadros=30, ambito="side:A",
            vistas=[{"tramo": "antes", "cuadro": 100}, {"tramo": "despues", "cuadro": 130}],
            image_refs=["c0.jpg", "c1.jpg"], coseno_radio=0.96,
        )
        queue = [
            rec_clean, rec_confusable, rec_otro, rec_low_obs,
            rec_narrow, rec_track_conflict, rec_cont,
        ]
        imgs = {
            r["meta"]["caso"]: _dummy_images(len(r["image_refs"]))
            for r in queue
        }

        flash_calls: list[int] = []
        clef2_calls: list[int] = []

        def fake_flash_infer(clean_rec, _images):
            # Asegurar que continuidad JAMÁS entra a clef-flash en Stage 1
            self.assertEqual(clean_rec["state"]["tarea"], "dorsal")
            cuadro = clean_rec["state"]["vistas"][0]["cuadro"]
            flash_calls.append(cuadro)
            l_opts = clean_rec["questions"]["lectura"]["options"]
            obs_clean = {o: (6.0 if o == "ninguno" else 0.0) for o in OBSTACULO_OPTIONS}

            if cuadro == 10:  # limpio: n_7 ~0.99, obstaculo ninguno
                return {
                    "lectura": {o: (8.0 if o == "n_7" else 0.0) for o in l_opts},
                    "obstaculo": obs_clean,
                }
            if cuadro == 20:  # par confuso 18/19 (incluso con conf >= 0.90!)
                return {
                    "lectura": {o: (7.0 if o == "n_18" else (4.2 if o == "n_19" else 0.0)) for o in l_opts},
                    "obstaculo": obs_clean,
                }
            if cuadro == 30:  # otro con confianza alta
                return {
                    "lectura": {o: (8.0 if o == "otro" else 0.0) for o in l_opts},
                    "obstaculo": obs_clean,
                }
            if cuadro == 40:  # baja confianza + obstáculo red
                return {
                    "lectura": {o: (2.2 if o == "n_12" else (0.8 if o == "n_15" else 0.0)) for o in l_opts},
                    "obstaculo": {o: (5.0 if o == "red" else 0.0) for o in OBSTACULO_OPTIONS},
                }
            if cuadro == 50:  # margen estrecho
                return {
                    "lectura": {o: (2.6 if o == "n_5" else (2.4 if o == "n_12" else 0.0)) for o in l_opts},
                    "obstaculo": obs_clean,
                }
            # cuadro == 60: limpio visualmente (n_7), pero contradice contexto externo (prev_dorsal=9)
            return {
                "lectura": {o: (8.0 if o == "n_7" else 0.0) for o in l_opts},
                "obstaculo": obs_clean,
            }

        def fake_clef2_infer(clean_rec, _images):
            tarea = clean_rec["state"]["tarea"]
            clef2_calls.append(clean_rec["state"]["vistas"][0]["cuadro"])
            if tarea == "continuidad":
                return {
                    "relacion": {"misma": 7.5, "distinta": 0.0, "mezcla_interna": 0.0, "incierta": 1.0}
                }
            l_opts = clean_rec["questions"]["lectura"]["options"]
            target = l_opts[0]
            return {
                "lectura": {o: (7.5 if o == target else 0.0) for o in l_opts},
                "obstaculo": {o: (6.0 if o == "ninguno" else 0.0) for o in OBSTACULO_OPTIONS},
            }

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            flash_bundle = _make_manifest_bundle(
                root, name="b_flash", base_model_id="Cloudflare/clef-flash"
            )
            clef2_bundle = _make_manifest_bundle(
                root, name="b_clef2", base_model_id="Cloudflare/clef-2"
            )
            out_dir = root / "cascade_out"

            # Stage 1 (L4): solo clef-flash cargado
            with ClaraClefReferee(flash_bundle, device="cpu", infer_fn=fake_flash_infer) as ref_s1:
                s1_summary = run_cascade_stage1(
                    queue,
                    ref_s1,
                    out_dir=out_dir,
                    external_context={"c_track_conf": {"prev_dorsal": 9}},
                    images_by_caso=imgs,
                )

            self.assertEqual(s1_summary["total"], 7)
            self.assertEqual(s1_summary["closed_stage1"], 1)  # solo c_clean_7
            self.assertEqual(s1_summary["escalated"], 6)
            self.assertNotIn(100, flash_calls)  # continuidad nunca tocó clef-flash

            # Verificar escalados_clef2.jsonl pasa validación anti-fugas estricta
            escalated = load_jsonl(s1_summary["escalated_path"], validate=True)
            esc_reasons_by_caso = {r["meta"]["caso"]: r["escalation_reasons"] for r in escalated}
            self.assertNotIn("c_clean_7", esc_reasons_by_caso)
            self.assertIn("confusable_pair", esc_reasons_by_caso["c_conf_18_19"])
            self.assertIn("conflicto_otro", esc_reasons_by_caso["c_otro"])
            self.assertIn("low_conf", esc_reasons_by_caso["c_low_red"])
            self.assertIn("obstaculo", esc_reasons_by_caso["c_low_red"])
            self.assertIn("narrow_margin", esc_reasons_by_caso["c_narrow"])
            self.assertIn("track_conflict", esc_reasons_by_caso["c_track_conf"])
            self.assertEqual(esc_reasons_by_caso["c_cont_01"], ["continuidad_always_clef2"])

            # Stage 2 (G4): solo clef-2 cargado (tras cerrar clef-flash)
            with ClaraClefReferee(clef2_bundle, device="cpu", infer_fn=fake_clef2_infer) as ref_s2:
                s2_summary = run_cascade_stage2(
                    escalated,
                    ref_s2,
                    out_dir=out_dir,
                    images_by_caso=imgs,
                )
            self.assertEqual(s2_summary["processed"], 6)
            self.assertEqual(len(clef2_calls), 6)

            # Merge final preservando trazabilidad completa
            s1_rows = load_jsonl(s1_summary["stage1_verdicts_path"], validate=False)
            s2_rows = load_jsonl(s2_summary["stage2_verdicts_path"], validate=False)
            merge_summary = merge_cascade_verdicts(
                s1_rows, s2_rows, out_path=out_dir / "clef_verdicts_final.jsonl"
            )
            self.assertEqual(merge_summary["total"], 7)
            self.assertEqual(merge_summary["resolved_by_counts"], {"clef-flash": 1, "clef-2": 6})

            final_rows = load_jsonl(merge_summary["final_verdicts_path"], validate=False)
            by_caso = {r["caso"]: r for r in final_rows}
            self.assertEqual(by_caso["c_clean_7"]["resolved_by"], "clef-flash")
            self.assertEqual(by_caso["c_clean_7"]["escalation_reasons"], [])
            self.assertIsNotNone(by_caso["c_clean_7"]["stage1_probabilities"])
            self.assertIsNone(by_caso["c_clean_7"]["stage2_probabilities"])

            # Un dorsal escalado conserva probabilidades calibradas de AMBOS modelos
            self.assertEqual(by_caso["c_conf_18_19"]["resolved_by"], "clef-2")
            self.assertIn("confusable_pair", by_caso["c_conf_18_19"]["escalation_reasons"])
            self.assertIsNotNone(by_caso["c_conf_18_19"]["stage1_probabilities"])
            self.assertIsNotNone(by_caso["c_conf_18_19"]["stage2_probabilities"])

            # Continuidad resuelta directamente en Stage 2 (clef-2)
            self.assertEqual(by_caso["c_cont_01"]["resolved_by"], "clef-2")
            self.assertEqual(by_caso["c_cont_01"]["sugerencia_clara"], "proponer_asociacion")
            self.assertIsNone(by_caso["c_cont_01"]["stage1_probabilities"])
            self.assertIsNotNone(by_caso["c_cont_01"]["stage2_probabilities"])

            # Modos flash_only y clef2_only
            with ClaraClefReferee(clef2_bundle, device="cpu", infer_fn=fake_clef2_infer) as ref_only:
                only_sum = run_single_model_queue(
                    queue,
                    ref_only,
                    out_path=out_dir / "clef2_only.jsonl",
                    mode_label="clef2_only",
                    images_by_caso=imgs,
                )
            self.assertEqual(only_sum["total"], 7)
            self.assertEqual(only_sum["model"], "clef-2")

            # Smoke test CLI de --mode merge
            rc = cascade_main([
                "--mode", "merge",
                "--out-dir", str(out_dir),
            ])
            self.assertEqual(rc, 0)

        # Verificar regla de margen estricto cuando force_escalate_confusable=False
        v_18_19 = {
            "tarea": "dorsal",
            "lectura": {"choice": "n_18", "confidence": 0.91, "top2_choice": "n_19", "margin": 0.25},
            "obstaculo": {"choice": "ninguno", "confidence": 0.95},
        }
        self.assertIn(
            "confusable_pair",
            evaluate_stage1_escalation(v_18_19, force_escalate_confusable=False, confusable_min_margin=0.35),
        )


class TestClefExtractorAndDependencyIsolation(unittest.TestCase):
    """Criterios 4 y 5: Extractor validado con `clara_clef_data` y aislamiento de dependencias."""

    def test_calibrated_crops_follow_raw_spans_and_reject_missing_samples(self):
        import cv2
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "court.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30., (160, 120))
            frame = np.zeros((120, 160, 3), np.uint8)
            frame[:, 80:] = 230
            for _ in range(8):
                writer.write(frame)
            writer.release()
            rows = [{"id": 7, "side": "A", "raw_spans": [[8, 0, 3], [9, 4, 7]]}]
            samples = [dict(frame=f, court_x=2., court_y=6.) for f in range(8)]
            data = dict(fps=30., total_frames=8, frame_size_px=[160, 120], tracks=rows,
                        track_samples=[dict(id=7, samples=samples)], calibrated=True)
            boxes = {str(i): [dict(frame=f, bbox=[x, 10, x+40, 110]) for f in range(8)]
                     for i, x in ((8, 10), (9, 100))}
            raw = root / "raw_tracks.json"
            raw.write_text(json.dumps(boxes))
            out = root / "out"
            opts = dict(out_dir=out, video_path=video, raw_tracks=raw)
            result = extract_clef_cases(data, **opts)
            self.assertEqual(result["mode"], "review")
            self.assertIsNone(result["jsonl_path"])
            self.assertEqual(result["crops_written"], 4)
            self.assertEqual([cv2.imread(str(p)).mean() > 128 for p in sorted(out.rglob("*.jpg"))],
                             [False, False, True, True])
            self.assertNotIn("bbox", samples[0])
            rows[0]["raw_spans"].append([9, 0, 1])
            with self.assertRaisesRegex(ValueError, "origen"):
                extract_clef_cases(data, **opts)
            rows[0]["raw_spans"].pop()
            del boxes["9"]
            raw.write_text(json.dumps(boxes))
            with self.assertRaisesRegex(ValueError, "muestra original"):
                extract_clef_cases(data, roster_numbers=[19], **opts)
            self.assertFalse(list(out.glob("*.jsonl")))

    def test_original_scaled_by_size_and_time(self):
        import cv2
        import importlib.util
        if not importlib.util.find_spec("av"):
            self.skipTest("La lectura por PTS requiere PyAV")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "court.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30., (320, 240))
            for i in range(30):
                frame = np.zeros((240, 320, 3), np.uint8)
                frame[:, 160:] = i * 8
                writer.write(frame)
            writer.release()
            data = dict(fps=60., frame_size_px=[160, 120], total_frames=60, tracks=[dict(id=1)],
                        track_samples=[dict(id=1, samples=[dict(frame=f, bbox=[90, 10, 130, 110])
                                                          for f in (0, 42)])])
            result = extract_clef_cases(data, out_dir=root, video_path=video,
                                        roster_numbers=[19], crops_only=True)
            self.assertIsNone(result["jsonl_path"])
            last = cv2.imread(str(sorted(root.rglob("*.jpg"))[-1]))
            self.assertEqual(last.shape[:2], (100, 80))
            self.assertAlmostEqual(float(last.mean()), 21 * 8, delta=3.)

    def test_extractor_emits_validated_dorsal_and_continuity_jsonl_and_crops(self):
        import cv2

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vid_path = root / "match_clef.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (320, 240))
            for _ in range(130):
                writer.write(np.full((240, 320, 3), 80, dtype=np.uint8))
            writer.release()

            def _sample(f: int, cx: float, cy: float, bx: float = 100.0):
                return {
                    "frame": f,
                    "court_x": cx,
                    "court_y": cy,
                    "bbox": [bx, 40.0, bx + 60.0, 200.0],
                    "pose": {
                        "kp": [[bx + 30.0, 55.0]] + [[bx + 30.0, 90.0]] * 4
                        + [[bx + 15.0, 85.0], [bx + 45.0, 85.0]]
                        + [[bx + 15.0, 110.0], [bx + 45.0, 110.0]]
                        + [[bx + 15.0, 130.0], [bx + 45.0, 130.0]]
                        + [[bx + 18.0, 140.0], [bx + 42.0, 140.0]]
                        + [[bx + 18.0, 175.0], [bx + 42.0, 175.0]]
                        + [[bx + 18.0, 198.0], [bx + 42.0, 198.0]],
                        "sc": [0.95] * 17,
                    },
                }

            emb1 = [1.0, 0.2, 0.0, 0.0]
            emb2 = [0.99, 0.22, 0.0, 0.0]
            scouting = {
                "match_id": "copa_clef_01",
                "video": "copa_clef_01.mp4",
                "fps": 60.0,
                "stride": 1,
                "net_y": 9.0,
                "tracks": [
                    {
                        "id": 10, "side": "A", "team": "A", "player_status": "review",
                        "player_id": "P0010",
                        "appearance_embedding": emb1,
                        "identity": {
                            "number": None, "proposed_number": 18, "confidence": 0.72,
                            "needs_review": True, "review_reason": "low_conf",
                            "identity_scope": "side:A", "scope_stable": True,
                        },
                    },
                    {
                        "id": 11, "side": "A", "team": "A", "player_status": "provisional",
                        "player_id": "P0011",
                        "appearance_embedding": emb2,
                        "identity": {
                            "number": None, "confidence": 0.0,
                            "identity_scope": "side:A", "scope_stable": True,
                        },
                    },
                    {
                        "id": 20, "side": "B", "team": "B", "player_status": "unresolved",
                        "appearance_embedding": [0.0, 0.0, 1.0, 0.1],
                        "identity": {
                            "number": None, "mixed_identities": True, "distinct_numbers": [3, 23],
                            "identity_scope": "side:B", "scope_stable": True,
                        },
                    },
                ],
                "track_samples": [
                    {"id": 10, "samples": [_sample(f, 4.0, 7.8) for f in range(0, 40)]},
                    {"id": 11, "samples": [_sample(f, 4.3, 7.6) for f in range(65, 110)]},
                    {"id": 20, "samples": [_sample(f, 5.0, 11.5) for f in range(0, 50)]
                     + [_sample(f, 6.2, 12.2) for f in range(60, 110)]},
                ],
                "tracking_continuity": {
                    "identity_switches": {
                        "20": {"start": 45, "end": 65, "cut": 60, "reason": "motion"}
                    }
                },
            }

            out_dir = root / "extracted"
            summary = extract_clef_cases(
                scouting,
                out_dir=out_dir,
                partido="copa_clef_01",
                video_path=vid_path,
                roster_numbers=[7, 16, 18, 19],
            )
            self.assertGreaterEqual(summary["n_dorsal"], 2)
            self.assertGreaterEqual(summary["n_continuidad_entre_tramos"], 1)
            self.assertGreaterEqual(summary["n_continuidad_frontera_interna"], 1)
            self.assertGreater(summary["crops_written"], 0)

            # Validar la salida JSONL completa con clara_clef_data
            records = load_jsonl(summary["jsonl_path"], validate=True)
            self.assertEqual(len(records), summary["n_total"])
            idx_data = json.loads(Path(summary["index_path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(idx_data), len(records))
            modos = set()
            for rec in records:
                self.assertIsNone(rec["targets"])
                caso = rec["meta"]["caso"]
                if rec["state"]["tarea"] == "continuidad":
                    modos.add(rec["state"]["modo"])
                    if rec["state"]["modo"] == "entre_tramos":
                        self.assertIsNotNone(rec["state"].get("coseno_radio"))
                else:
                    # Lista corta debe incluir candidatos reales + distractores confusos del track
                    opts = rec["questions"]["lectura"]["options"]
                    self.assertIn("otro", opts)
                    tid = idx_data[caso]["track_id"]
                    if tid == 10:
                        self.assertIn("n_18", opts)
                        self.assertIn("n_19", opts)
                    elif tid == 20:
                        self.assertIn("n_3", opts)
                        self.assertIn("n_23", opts)
                # Cada imagen referenciada debe existir en disco
                for ref in rec["image_refs"]:
                    self.assertTrue((out_dir / ref).is_file())

            self.assertEqual(modos, {"entre_tramos", "frontera_interna"})

    def test_clef_dependencies_are_isolated_and_contain_no_forbidden_packages(self):
        clef_req = (ROOT / "requirements-clef.txt").read_text(encoding="utf-8")
        active = "\n".join(
            ln.split("#", 1)[0].strip().lower()
            for ln in clef_req.splitlines()
            if ln.split("#", 1)[0].strip()
        )
        self.assertIn("transformers>=5.26.0.dev0", active)
        self.assertIn("xgrammar", active)
        for forbidden in ("paddleocr", "parseq", "rtmlib", "bytetrack"):
            self.assertNotIn(forbidden, active)

        # requirements.txt y requirements-gcp.txt permanecen aislados (sin xgrammar)
        for base_req in ("requirements.txt", "requirements-gcp.txt"):
            txt = (ROOT / base_req).read_text(encoding="utf-8").lower()
            self.assertNotIn("xgrammar", txt)


if __name__ == "__main__":
    unittest.main()
