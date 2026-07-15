"""Bug del dígito doblado (fichado en A/B OCR 2026-07-12/14, 3 avistamientos):
GLM lee 'dd' donde el jersey dice 'd' ('4'→'44'). El pliegue en resolve() usa
EVIDENCIA, no prohibiciones: solo pliega el dd sin respaldo de PARSeq."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jersey_id import JerseyIdentifier  # noqa: E402


def test_t8_el_44_solo_glm_se_pliega_al_4_de_parseq():
    """El caso real: '44' votado solo por GLM, '4' con respaldo PARSeq."""
    tv = {44: 3.4, 4: 2.1, 26: 1.0}
    tvp = {4: 2.1}                       # PARSeq solo respaldó al 4
    tv, dobles = JerseyIdentifier._plegar_dobles(tv, tvp)
    assert 44 not in tv and dobles == [44]
    assert tv[4] == 5.5                  # el peso del 44 se sumó al 4
    assert max(tv, key=tv.get) == 4      # el veredicto correcto GANA


def test_99_real_con_respaldo_parseq_NO_se_pliega():
    """La #99 de Tokio es real: PARSeq también la lee → su doble conserva
    respaldo y el pliegue no la toca (aunque exista un '9' en la urna)."""
    tv = {99: 5.0, 9: 0.8}
    tvp = {99: 3.0, 9: 0.8}
    tv, dobles = JerseyIdentifier._plegar_dobles(tv, tvp)
    assert dobles == [] and tv[99] == 5.0


def test_dd_sin_counterpart_no_se_toca():
    """Un 22 solo-GLM SIN un '2' en la urna no se pliega a nada: no hay
    evidencia de que sea doblado — podría ser un 22 real mal muestreado."""
    tv = {22: 2.0, 7: 1.0}
    tvp = {7: 1.0}
    tv, dobles = JerseyIdentifier._plegar_dobles(tv, tvp)
    assert dobles == [] and tv[22] == 2.0


def test_d_sin_respaldo_parseq_tampoco_pliega():
    """Si NI el 'd' tiene respaldo de PARSeq (dos lecturas GLM en guerra),
    no hay árbitro: se respeta la urna tal cual."""
    tv = {44: 3.0, 4: 1.0}
    tvp = {}
    tv, dobles = JerseyIdentifier._plegar_dobles(tv, tvp)
    assert dobles == [] and tv[44] == 3.0
