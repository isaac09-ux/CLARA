"""Vocabulario biomecanico v1: geometria pura, verificable a mano."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biomecanica import _angulo, metricas_de_pose


def _k_base():
    """Esqueleto sintetico de pie, 17 puntos COCO en coords imagen."""
    k = [[0.0, 0.0]] * 17
    k[5], k[6] = [90, 100], [110, 100]     # hombros
    k[9], k[10] = [85, 150], [115, 150]    # munecas ABAJO de hombros
    k[11], k[12] = [92, 160], [108, 160]   # caderas (ancho 16)
    k[13], k[14] = [92, 210], [108, 210]   # rodillas
    k[15], k[16] = [92, 260], [108, 260]   # tobillos (ancho 16)
    return [list(p) for p in k]


BBOX = [80, 90, 120, 270]  # alto 180


def test_contacto_bajo_y_alto():
    k = _k_base()
    assert metricas_de_pose(k, BBOX)["contacto_alto"] is False
    k[9] = [85, 80]   # muneca izquierda sobre los hombros
    assert metricas_de_pose(k, BBOX)["contacto_alto"] is True


def test_base_y_peso_centrado():
    m = metricas_de_pose(_k_base(), BBOX)
    assert m["base_ancha_ratio"] == 1.0        # tobillos = caderas
    assert m["peso_adelantado"] == 0.0         # cadera sobre los tobillos


def test_peso_adelantado_con_signo():
    k = _k_base()
    for i in (11, 12):
        k[i][0] += 18   # cadera desplazada 18px a la derecha
    m = metricas_de_pose(k, BBOX)
    assert m["peso_adelantado"] == 0.1         # 18/180


def test_flexion_recta_y_flexionada():
    m = metricas_de_pose(_k_base(), BBOX)
    assert m["flexion_rodilla_deg"] == 180.0   # pierna vertical recta
    k = _k_base()
    k[13], k[14] = [72, 205], [88, 205]        # rodillas adelantadas
    m2 = metricas_de_pose(k, BBOX)
    assert m2["flexion_rodilla_deg"] < 150     # flexion real


def test_angulo_degenerado_no_revienta():
    assert _angulo([0, 0], [0, 0], [1, 1]) is None
