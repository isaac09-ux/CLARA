"""Tests del detector de esquinas por CONSENSO (court_detector.py).

Sin SAM, sin red, sin pesos: la etapa de líneas y el score se prueban sobre
una cancha SINTÉTICA en perspectiva (líneas blancas sobre piso oscuro), y el
consenso/juez con candidatos inyectados (juez_fn fake). Correr:
    python -m unittest tests.test_court_detector
"""
import os
import sys
import unittest
import unittest.mock

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import court_detector as cd  # noqa: E402

W, H = 1280, 720
# Cancha sintética en perspectiva [TL, TR, BR, BL] (fondo arriba, cerca abajo)
TRUE_CORNERS = np.array([[420, 180], [860, 180], [1100, 620], [180, 620]],
                        np.float32)


def frame_sintetico(grosor=4):
    """Gimnasio sintético: piso gris, cancha de líneas blancas EN PERSPECTIVA
    con línea central y de ataque (las interiores NO deben confundir a la
    etapa de líneas, que usa las EXTREMAS de cada orientación)."""
    img = np.full((H, W, 3), 70, np.uint8)
    img += np.random.default_rng(7).integers(
        0, 12, (H, W, 3), dtype=np.uint8)          # textura de madera pobre
    c = TRUE_CORNERS.astype(int)
    cv2.polylines(img, [c.reshape(-1, 1, 2)], True, (255, 255, 255), grosor)
    # homografía verdad → líneas interiores (central y ataque) bien puestas
    canon = (cd.CANONICAL_CORNERS).astype(np.float32)
    H_c2i = cv2.getPerspectiveTransform(canon, TRUE_CORNERS)

    def to_img(pts_m):
        p = np.array(pts_m, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, H_c2i).reshape(-1, 2).astype(int)

    cy = cd.COURT_L / 2.0
    for y in (cy, cy - 3.0, cy + 3.0):
        a, b = to_img([[0, y], [cd.COURT_W, y]])
        cv2.line(img, tuple(a), tuple(b), (255, 255, 255), grosor - 1)
    return img


# ---------------------------------------------------------------------------
# Helpers compartidos: segmentadores falsos, espía de Ollama, env limpio
# ---------------------------------------------------------------------------
class GoodSegmenter:
    """SAM falso BUENO: máscara exactamente del polígono TRUE_CORNERS."""

    def court_mask(self, path, prompts, image=None):
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [TRUE_CORNERS.astype(int).reshape(-1, 1, 2)], 255)
        return m


class FullFloorSegmenter:
    """SAM falso DESBORDADO: 'piso entero' (el fallo clásico medido en vivo)."""

    def court_mask(self, path, prompts, image=None):
        m = np.zeros((H, W), np.uint8)
        m[60:H - 10, 20:W - 20] = 255
        return m


class FailSegmenter:
    def court_mask(self, path, prompts, image=None):
        raise RuntimeError("sam caido")


class SpyOllama:
    """Espía para parchear clara_reason.ollama_chat. OJO (trampa medida):
    juez_qwen/qwen_propone importan ollama_chat DENTRO de la función, así que
    parchear cd.ollama_chat NO intercepta nada — el target correcto es
    clara_reason.ollama_chat."""

    def __init__(self, respuesta='{"ganador":"A","confianza":0.9,"razon":"x"}'):
        self.llamadas = []
        self.respuesta = respuesta

    def __call__(self, host, api_key, model, messages, images=None):
        self.llamadas.append({"host": host, "api_key": api_key,
                              "model": model, "messages": messages,
                              "images": list(images or [])})
        if isinstance(self.respuesta, BaseException):
            raise self.respuesta
        return self.respuesta


def sin_ollama_env(**extra):
    """Entorno de Ollama NEUTRALIZADO ("" es falsy para los `or` del código).
    Esta máquina tiene OLLAMA_API_KEY a nivel usuario: sin esto, los tests
    dependerían de la máquina en que corren."""
    env = {"OLLAMA_API_KEY": "", "OLLAMA_HOST": ""}
    env.update(extra)
    return unittest.mock.patch.dict(os.environ, env)


class TestEtapaLineas(unittest.TestCase):
    def test_recupera_las_esquinas_sinteticas(self):
        corners, diag = cd.etapa_lineas(frame_sintetico())
        self.assertIsNotNone(corners, f"diag={diag}")
        got = cd._reordenar_por_posicion(corners)
        want = cd._reordenar_por_posicion(TRUE_CORNERS)
        err = float(np.mean(np.linalg.norm(got - want, axis=1)))
        self.assertLess(err, 25.0, f"error medio {err:.1f}px (diag={diag})")

    def test_sin_lineas_devuelve_none_con_diag(self):
        liso = np.full((H, W, 3), 70, np.uint8)
        corners, diag = cd.etapa_lineas(liso)
        self.assertIsNone(corners)
        self.assertIn("error", diag)

    def test_quad_angosto_tipo_red_se_rechaza(self):
        """Fallo medido en vivo: la RED (banda blanca vertical) producía un
        quad angosto que pasaba el área mínima. El gate de extensión lo mata."""
        img = np.full((H, W, 3), 70, np.uint8)
        # "red": quad angosto y alto en el centro (ancho ~250px << 45% de W)
        red = np.array([[520, 30], [760, 35], [700, 640], [560, 635]], int)
        cv2.polylines(img, [red.reshape(-1, 1, 2)], True, (255, 255, 255), 4)
        corners, diag = cd.etapa_lineas(img)
        self.assertIsNone(corners, f"no debió aceptar el quad de la red: {diag}")
        self.assertIn("error", diag)


class TestScore(unittest.TestCase):
    def test_esquinas_correctas_puntuan_alto(self):
        s = cd.score_esquinas(frame_sintetico(), TRUE_CORNERS)
        self.assertGreater(s, 0.6, f"score={s}")

    def test_esquinas_malas_puntuan_bajo(self):
        malas = np.array([[10, 10], [W - 10, 10], [W - 10, H - 10],
                          [10, H - 10]], np.float32)   # frame entero
        s_mal = cd.score_esquinas(frame_sintetico(), malas)
        s_bien = cd.score_esquinas(frame_sintetico(), TRUE_CORNERS)
        self.assertLess(s_mal, s_bien)

    def test_degeneradas_dan_menos_uno(self):
        colineales = np.array([[0, 0], [100, 0], [200, 0], [300, 0]],
                              np.float32)
        self.assertEqual(cd.score_esquinas(frame_sintetico(), colineales), -1.0)

    def test_score_atenua_quads_chicos(self):
        """Consciente de escala: un quad chico en zona densa de bordes no debe
        ganarle a la cancha real por concentración espuria de alineación."""
        frame = frame_sintetico()
        chico = np.array([[600, 300], [720, 300], [730, 420], [590, 420]],
                         np.float32)   # ~1.5% del frame, sobre la zona central
        s_chico = cd.score_esquinas(frame, chico)
        s_real = cd.score_esquinas(frame, TRUE_CORNERS)
        self.assertLess(s_chico, 0.45, "el factor de área debe atenuarlo")
        self.assertGreater(s_real, s_chico)


class TestQuadsDegenerados(unittest.TestCase):
    """Fallos MEDIDOS en footage real (val_multiuso/sam_frames, 2026-06):
    etapa_lineas emitía quads que pasaban los gates pero llegaban al consenso
    con score -1.0 (homografía singular)."""

    # Quad real medido (val_multiuso_8s.mp4 frame 146): trapecio sesgado de
    # área 472k px² — NO degenerado, pero suma/diferencia le asignaban el
    # mismo punto a TR/BR y a TL/BL → colapso a [P0,P2,P2,P0] con área 0.
    QUAD_SESGADO = np.array([[-262.8, 406.0], [1861.0, 973.6],
                             [2304.9, 958.8], [933.6, 406.0]], np.float32)

    # Quad astilla real medido (sam_frames/frame_1200.jpg): dos esquinas a
    # ~7px (las líneas "extremas" de un grupo convergen) — shoelace 152k px²
    # pasaba el gate de área pero no hay 4 esquinas reales.
    QUAD_ASTILLA = np.array([[701.6, 483.0], [1406.1, 993.0],
                             [1948.3, 956.3], [708.2, 483.0]], np.float32)

    def test_reordenar_quad_sesgado_no_colapsa(self):
        r = cd._reordenar_por_posicion(self.QUAD_SESGADO)
        for i in range(4):
            for j in range(i + 1, 4):
                self.assertGreater(
                    float(np.linalg.norm(r[i] - r[j])), 1.0,
                    f"puntos {i},{j} duplicados tras reordenar: {r}")
        self.assertGreater(cd._area_quad(r), 0.9 * cd._area_quad(
            self.QUAD_SESGADO), "el reorden no debe perder área")

    def test_reordenar_clasico_intacto(self):
        """El camino suma/diferencia clásico no cambia para quads normales."""
        r = cd._reordenar_por_posicion(TRUE_CORNERS)
        self.assertTrue(np.allclose(r, TRUE_CORNERS),
                        "TRUE_CORNERS ya está en orden TL,TR,BR,BL")

    def test_gate_rechaza_esquinas_casi_duplicadas(self):
        ok, motivo = cd._extension_plausible(self.QUAD_ASTILLA, 1920, 1080)
        self.assertFalse(ok, "quad astilla con 2 esquinas a 7px debe morir")
        self.assertIn("duplicadas", motivo)

    def test_gate_acepta_cancha_real(self):
        ok, motivo = cd._extension_plausible(TRUE_CORNERS, W, H)
        self.assertTrue(ok, motivo)

    def test_gate_acepta_cancha_en_diagonal(self):
        """Una cancha legítimamente sesgada (cámara en esquina) SÍ solapa
        fondo/frente — el gate de banda diagonal no debe matarla."""
        diag = np.array([[100, 100], [900, 300], [700, 900], [50, 500]],
                        np.float32)
        ok, motivo = cd._extension_plausible(diag, W, H)
        self.assertTrue(ok, motivo)

    def test_gate_rechaza_banda_diagonal(self):
        """El QUAD_SESGADO medido puntuaba 0.800 de chiripa una vez que el
        reorden ya no lo colapsa: fondo y frente no se solapan en x — es una
        banda diagonal sobre gradas/red, no una cancha filmada."""
        ok, motivo = cd._extension_plausible(self.QUAD_SESGADO, 1920, 1080)
        self.assertFalse(ok)
        self.assertIn("banda diagonal", motivo)

    def test_candidato_degenerado_no_gana_por_default(self):
        """Etapa de líneas devuelve un quad COLINEAL (homografía singular,
        score -1) y SAM falla: el consenso NO debe adoptarlo como 'lineas' —
        un candidato que ni proyecta no puede ser la cancha."""
        frame = frame_sintetico()
        colineal = np.array([[0, 0], [600, 200], [1200, 400], [300, 100]],
                            np.float32)
        with unittest.mock.patch.object(
                cd, "etapa_lineas", lambda f: (colineal, {"etapa": "lineas"})):
            res = cd.detect_court_corners(frame, FailSegmenter(),
                                          usar_juez=False, verbose=False)
        self.assertIsNone(res)


class TestConsenso(unittest.TestCase):
    A = TRUE_CORNERS
    B_CERCA = TRUE_CORNERS + 8.0      # acuerdo (~8px << 4% de 1280)
    B_LEJOS = TRUE_CORNERS + np.array([200.0, 0.0], np.float32)

    def test_acuerdo_promedia(self):
        final, fuente, diag = cd.consensuar(self.A, self.B_CERCA, 0.8, 0.6, W)
        self.assertEqual(fuente, "acuerdo")
        # promedio ponderado queda ENTRE ambos candidatos
        a = cd._reordenar_por_posicion(self.A)
        self.assertLess(float(np.abs(final - a).max()), 8.0)
        self.assertIn("acuerdo_px", diag)

    def test_desacuerdo_sin_juez_gana_el_score(self):
        final, fuente, _ = cd.consensuar(self.A, self.B_LEJOS, 0.3, 0.9, W)
        self.assertEqual(fuente, "score->lineas")
        b = cd._reordenar_por_posicion(self.B_LEJOS)
        self.assertTrue(np.allclose(final, b))

    def test_desacuerdo_con_juez_gana_el_juez(self):
        llamado = {"n": 0}

        def juez_fake():
            llamado["n"] += 1
            return {"ganador": "A", "confianza": 0.9, "razon": "test"}

        final, fuente, diag = cd.consensuar(self.A, self.B_LEJOS, 0.3, 0.9, W,
                                            juez_fn=juez_fake)
        self.assertEqual(fuente, "juez->sam3")
        self.assertEqual(llamado["n"], 1)
        self.assertEqual(diag["juez"]["ganador"], "A")

    def test_acuerdo_no_gasta_juez(self):
        llamado = {"n": 0}

        def juez_fake():
            llamado["n"] += 1
            return {"ganador": "B", "confianza": 1.0, "razon": ""}

        _, fuente, _ = cd.consensuar(self.A, self.B_CERCA, 0.8, 0.6, W,
                                     juez_fn=juez_fake)
        self.assertEqual(fuente, "acuerdo")
        self.assertEqual(llamado["n"], 0, "con acuerdo NO se llama al VLM")

    def test_juez_ninguno_falla_claro(self):
        """Si el juez ve que NINGUN candidato es la cancha, el consenso
        devuelve None en vez de elegir 'el menos malo'."""
        def juez_fake():
            return {"ganador": "ninguno", "confianza": 0.9,
                    "razon": "uno es el piso entero y el otro la red"}

        final, fuente, diag = cd.consensuar(self.A, self.B_LEJOS, 0.3, 0.9, W,
                                            juez_fn=juez_fake)
        self.assertIsNone(final)
        self.assertEqual(fuente, "juez->ninguno")
        self.assertEqual(diag["juez"]["ganador"], "ninguno")

    def test_un_solo_candidato_pasa_directo(self):
        final, fuente, _ = cd.consensuar(self.A, None, 0.7, -1, W)
        self.assertEqual(fuente, "sam3")
        final, fuente, _ = cd.consensuar(None, self.B_LEJOS, -1, 0.7, W)
        self.assertEqual(fuente, "lineas")
        final, fuente, _ = cd.consensuar(None, None, -1, -1, W)
        self.assertIsNone(final)
        self.assertEqual(fuente, "ninguna")


class TestOverlayQC(unittest.TestCase):
    def test_lineas_semitransparentes_no_tapan_jugadoras(self):
        """Feedback de la entrenadora: las líneas del QC iban OPACAS encima
        de los cuerpos. Deben ir mezcladas con el frame (pintadas en el piso),
        no a color puro."""
        frame = np.full((H, W, 3), 70, np.uint8)
        out = cd._overlay_candidatos(frame, None, None, final=TRUE_CORNERS)
        pts = cd._reordenar_por_posicion(TRUE_CORNERS).astype(int)
        # punto sobre el borde superior del quad (entre TL y TR)
        x = (pts[0][0] + pts[1][0]) // 2
        y = pts[0][1]
        pix = out[y, x].astype(int)
        self.assertFalse(np.array_equal(pix, [70, 70, 70]),
                         "la línea debe verse")
        self.assertLess(pix[1], 200,
                        "verde puro (220) = línea opaca; debe ir mezclada")


class TestEvidenciaJuez(unittest.TestCase):
    def test_overlay_semilla_pinta_la_mascara(self):
        frame = frame_sintetico()
        mask = np.zeros((H, W), np.uint8)
        mask[200:600, 300:1000] = 255
        out = cd._overlay_semilla(frame, mask)
        self.assertEqual(out.shape, frame.shape)
        # dentro de la máscara el frame cambió (tinte amarillo); fuera, no
        self.assertFalse(np.array_equal(out[400, 650], frame[400, 650]))
        self.assertTrue(np.array_equal(out[50, 50], frame[50, 50]))

    def test_prompt_describe_las_tres_imagenes(self):
        self.assertIn("Imagen 1", cd.JUEZ_PROMPT)
        self.assertIn("SEMILLA", cd.JUEZ_PROMPT)
        self.assertIn("Imagen 3", cd.JUEZ_PROMPT)
        self.assertIn("ninguno", cd.JUEZ_PROMPT)


class TestParseVeredicto(unittest.TestCase):
    def test_json_limpio(self):
        v = cd._parse_veredicto('{"ganador":"B","confianza":0.8,"razon":"x"}')
        self.assertEqual(v["ganador"], "B")

    def test_con_fences_y_texto(self):
        raw = 'Claro: ```json\n{"ganador": "A", "confianza": 0.7, ' \
              '"razon": "sigue las lineas"}\n``` listo'
        v = cd._parse_veredicto(raw)
        self.assertEqual(v["ganador"], "A")
        self.assertAlmostEqual(v["confianza"], 0.7)

    def test_basura_devuelve_none(self):
        self.assertIsNone(cd._parse_veredicto("no hay json aqui"))
        self.assertIsNone(cd._parse_veredicto('{"ganador":"C"}'))
        self.assertIsNone(cd._parse_veredicto(""))

    def test_parse_salida_real_gemma(self):
        """Crudo REAL capturado de gemma4:e2b local (sondeo 2026-06-05,
        format=json, 3 imágenes): JSON limpio con esquinas null."""
        raw = ('{"ganador": "ninguno", "confianza": 0.5, "razon": "Las '
               'líneas reales de la cancha de voleibol no son claramente '
               'visibles en las imágenes para determinar un ganador.", '
               '"esquinas": null}')
        v = cd._parse_veredicto(raw)
        self.assertIsNotNone(v)
        self.assertEqual(v["ganador"], "ninguno")
        self.assertAlmostEqual(v["confianza"], 0.5)
        self.assertNotIn("esquinas", v)


class TestResolucionHostLocal(unittest.TestCase):
    """'localhost' por substring NO reconocía 127.0.0.1 (bug medido): el juez
    moría sin key contra un server local, o mandaba el modelo CLOUD a
    localhost. Cualquier forma de loopback debe resolver al modelo LOCAL."""

    def test_resolver_modelo_localhost_usa_local(self):
        m = cd._resolver_modelo_juez(None, "http://localhost:11434")
        self.assertEqual(m, cd.DEFAULT_JUDGE_MODEL_LOCAL)

    def test_resolver_modelo_127_0_0_1_usa_local(self):
        m = cd._resolver_modelo_juez(None, "http://127.0.0.1:11434")
        self.assertEqual(m, cd.DEFAULT_JUDGE_MODEL_LOCAL)

    def test_resolver_modelo_cloud_por_defecto(self):
        with sin_ollama_env():
            self.assertEqual(cd._resolver_modelo_juez(None, None),
                             cd.DEFAULT_JUDGE_MODEL_CLOUD)
        self.assertEqual(cd._resolver_modelo_juez(None, "https://ollama.com"),
                         cd.DEFAULT_JUDGE_MODEL_CLOUD)

    def test_resolver_modelo_explicito_gana(self):
        self.assertEqual(cd._resolver_modelo_juez("gemma4:e4b",
                                                  "https://ollama.com"),
                         "gemma4:e4b")

    def test_juez_127_sin_key_no_corta_por_host(self):
        """juez_qwen con host 127.0.0.1 y SIN api key debe llamar a Ollama
        con el modelo local (antes: return None silencioso)."""
        spy = SpyOllama()
        frame = frame_sintetico()
        with sin_ollama_env(), \
             unittest.mock.patch("clara_reason.ollama_chat", spy):
            v = cd.juez_qwen(frame, TRUE_CORNERS, TRUE_CORNERS + 30.0,
                             {"A": 0.6, "B": 0.5},
                             host="http://127.0.0.1:11434")
        self.assertEqual(len(spy.llamadas), 1, "debió llamar al juez local")
        self.assertEqual(spy.llamadas[0]["model"],
                         cd.DEFAULT_JUDGE_MODEL_LOCAL)
        self.assertEqual(v["ganador"], "A")

    def test_qwen_propone_127_sin_key_corre(self):
        spy = SpyOllama(respuesta='{"esquinas":[[420,180],[860,180],'
                                  '[1100,620],[180,620]],"confianza":0.8,'
                                  '"razon":"x"}')
        with sin_ollama_env(), \
             unittest.mock.patch("clara_reason.ollama_chat", spy):
            p = cd.qwen_propone(frame_sintetico(),
                                host="http://127.0.0.1:11434")
        self.assertEqual(len(spy.llamadas), 1)
        self.assertEqual(spy.llamadas[0]["model"],
                         cd.DEFAULT_JUDGE_MODEL_LOCAL)
        self.assertIsNotNone(p)

    def test_qwen_propone_envia_el_contexto(self):
        """Con frame_contexto el VLM debe recibir 2 imágenes — la calidad de
        la propuesta depende de ver dónde fluye el juego."""
        spy = SpyOllama(respuesta='{"esquinas": null, "confianza": 0.2, '
                                  '"razon": "no claro"}')
        with sin_ollama_env(), \
             unittest.mock.patch("clara_reason.ollama_chat", spy):
            cd.qwen_propone(frame_sintetico(),
                            frame_contexto=frame_sintetico(),
                            host="http://127.0.0.1:11434")
        self.assertEqual(len(spy.llamadas[0]["images"]), 2)


class TestEtapaSamTmp(unittest.TestCase):
    def test_tmp_unico_por_proceso(self):
        """El jpg temporal de etapa_sam lleva el PID: dos procesos de CLARA
        a la vez no deben pisarse el frame."""
        rutas = []

        class SegEspia(GoodSegmenter):
            def court_mask(self, path, prompts, image=None):
                rutas.append(path)
                return super().court_mask(path, prompts, image)

        corners, _, _ = cd.etapa_sam(frame_sintetico(), SegEspia())
        self.assertIsNotNone(corners)
        self.assertIn(str(os.getpid()), os.path.basename(rutas[0]))


class TestEquipoQwen(unittest.TestCase):
    """Qwen como PARTE del equipo: sus esquinas compiten por score (nunca se
    aceptan a ciegas) y puede rescatar frames donde las etapas no vieron nada."""

    def test_parse_acepta_esquinas_validas(self):
        v = cd._parse_veredicto(
            '{"ganador":"ninguno","confianza":0.8,"razon":"x",'
            '"esquinas":[[1,2],[3,4],[5,6],[7,8]]}')
        self.assertEqual(v["esquinas"], [[1.0, 2.0], [3.0, 4.0],
                                         [5.0, 6.0], [7.0, 8.0]])

    def test_parse_ignora_esquinas_malformadas(self):
        for esq in ('null', '[[1,2],[3,4]]', '[[1,2],[3,4],[5,6],["x",8]]'):
            v = cd._parse_veredicto(
                f'{{"ganador":"A","confianza":0.5,"razon":"","esquinas":{esq}}}')
            self.assertNotIn("esquinas", v or {})

    def test_extension_plausible(self):
        ok, _ = cd._extension_plausible(TRUE_CORNERS, W, H)
        self.assertTrue(ok)
        red = np.array([[520, 30], [760, 35], [700, 640], [560, 635]],
                       np.float32)
        ok, motivo = cd._extension_plausible(red, W, H)
        self.assertFalse(ok)
        self.assertIn("implausible", motivo)

    def test_propuesta_del_juez_gana_si_puntua_mejor(self):
        """El juez dice 'ninguno' PERO aporta su lectura: si sus esquinas
        puntúan mejor que ambos candidatos, el equipo las adopta."""
        frame = frame_sintetico()
        propuesta = (TRUE_CORNERS + 3.0).tolist()

        def juez_fake(*a, **k):
            return {"ganador": "ninguno", "confianza": 0.9,
                    "razon": "ambos mal, esta es mi lectura",
                    "esquinas": propuesta}

        with unittest.mock.patch.object(cd, "juez_qwen", juez_fake):
            res = cd.detect_court_corners(frame, FullFloorSegmenter(),
                                          usar_juez=True, verbose=False)
        self.assertIsNotNone(res)
        self.assertEqual(res["fuente"], "qwen-propone")
        self.assertGreater(res["score"], 0.5)
        self.assertIn("score_qwen", res["diag"])

    def test_rescate_cuando_ninguna_etapa_ve_nada(self):
        """SAM caído + sin líneas → Qwen propone desde cero y, si sus esquinas
        pasan gates y score, rescata el frame."""
        frame = frame_sintetico()

        def propone_fake(*a, **k):
            return TRUE_CORNERS.copy()

        with unittest.mock.patch.object(cd, "qwen_propone", propone_fake), \
             unittest.mock.patch.object(
                 cd, "etapa_lineas", lambda f: (None, {"error": "forzado"})):
            res = cd.detect_court_corners(frame, FailSegmenter(),
                                          usar_juez=True, verbose=False)
        self.assertIsNotNone(res)
        self.assertEqual(res["fuente"], "qwen-rescate")

    def test_esquinas_duplicadas_del_juez_se_rechazan(self):
        """El gate de esquinas casi duplicadas aplica también a la lectura
        del VLM: un juez que repite un punto no aporta un quad real."""
        frame = frame_sintetico()
        dup = [[420, 180], [860, 180], [1100, 620], [424, 183]]  # TL≈BL

        def juez_fake(*a, **k):
            return {"ganador": "A", "confianza": 0.8, "razon": "x",
                    "esquinas": dup}

        with unittest.mock.patch.object(cd, "juez_qwen", juez_fake):
            res = cd.detect_court_corners(frame, FullFloorSegmenter(),
                                          usar_juez=True, verbose=False)
        self.assertIsNotNone(res)
        self.assertIn("duplicadas", res["diag"].get("qwen_rechazada", ""))

    def test_propuesta_implausible_se_rechaza(self):
        """Una lectura de Qwen tipo 'quad de la red' NO pasa aunque sea la
        única: los gates aplican a TODOS, también al VLM."""
        frame = frame_sintetico()

        def propone_red(*a, **k):
            return np.array([[520, 30], [760, 35], [700, 640], [560, 635]],
                            np.float32)

        with unittest.mock.patch.object(cd, "qwen_propone", propone_red), \
             unittest.mock.patch.object(
                 cd, "etapa_lineas", lambda f: (None, {"error": "forzado"})):
            res = cd.detect_court_corners(frame, FailSegmenter(),
                                          usar_juez=True, verbose=False)
        self.assertIsNone(res)


class TestLeerFrame(unittest.TestCase):
    """CAP_PROP_FRAME_COUNT sobrestima (medido: val_multiuso reporta 292 pero
    290-291 no decodifican) y el muestreo lineal incluye total-1: sin
    reintento hacia atrás se pierde un frame de muestra en silencio."""

    class FakeCap:
        def __init__(self, legibles):
            self.legibles = set(legibles)
            self.pos = 0

        def set(self, prop, v):
            self.pos = int(v)

        def read(self):
            if self.pos in self.legibles:
                return True, np.full((4, 4, 3), self.pos % 251, np.uint8)
            return False, None

    def test_frame_legible_directo(self):
        frame, idx = cd._leer_frame(self.FakeCap(range(300)), 291)
        self.assertIsNotNone(frame)
        self.assertEqual(idx, 291)

    def test_retrocede_si_el_final_no_decodifica(self):
        """El caso medido: total=292 pero el último legible es 289."""
        frame, idx = cd._leer_frame(self.FakeCap(range(290)), 291)
        self.assertIsNotNone(frame)
        self.assertEqual(idx, 289)

    def test_salto_geometrico_para_contenedores_mentirosos(self):
        """El caso GRANDE medido: val_multiuso reporta 292 frames pero solo
        0-241 decodifican (gap de 50) — el retroceso lineal corto no llega;
        los saltos geométricos sí."""
        frame, idx = cd._leer_frame(self.FakeCap(range(242)), 291)
        self.assertIsNotNone(frame)
        self.assertLessEqual(idx, 241)
        self.assertGreater(idx, 100, "debe quedarse cerca del final pedido, "
                                     "no irse al frame 0")

    def test_none_si_nada_legible(self):
        frame, idx = cd._leer_frame(self.FakeCap([]), 291)
        self.assertIsNone(frame)
        self.assertIsNone(idx)


class FakeVideoCapture:
    """VideoCapture falso: 100 frames sintéticos legibles, el resto falla
    (como los contenedores que mienten el frame count)."""

    REALES = 100

    def __init__(self, *a, **k):
        self.pos = 0

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(self.REALES)
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(W)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(H)
        return 0.0

    def set(self, prop, v):
        self.pos = int(v)

    def read(self):
        if 0 <= self.pos < self.REALES:
            self.pos += 1
            return True, frame_sintetico()
        return False, None

    def release(self):
        pass


class TestAutoCalibrateConsensus(unittest.TestCase):
    """El puente a CLARA con el juez TRABAJANDO de verdad: veto final del
    validador (el rol donde gemma4:e2b local demostró ser confiable) y
    rescate VLM de consensos débiles (medido: habría salvado el gym donde
    SAM se desbordó). Sin video real, sin SAM, sin red."""

    def _correr(self, spy, segmenter=None, usar_juez=True, detect_fake=None,
                qc=None):
        import contextlib
        with contextlib.ExitStack() as stack:
            stack.enter_context(unittest.mock.patch.object(
                cv2, "VideoCapture", FakeVideoCapture))
            stack.enter_context(
                unittest.mock.patch("clara_reason.ollama_chat", spy))
            stack.enter_context(sin_ollama_env())
            if detect_fake is not None:
                stack.enter_context(unittest.mock.patch.object(
                    cd, "detect_court_corners", detect_fake))
            return cd.auto_calibrate_consensus(
                "fake.mp4", segmenter=segmenter or GoodSegmenter(),
                usar_juez=usar_juez, judge_host="http://127.0.0.1:11434",
                qc_path=qc, verbose=False)

    def test_sin_juez_emite_por_score_y_no_llama_vlm(self):
        spy = SpyOllama()
        cal = self._correr(spy, usar_juez=False)
        self.assertIsNotNone(cal)
        self.assertEqual(len(spy.llamadas), 0, "sin juez NO se llama al VLM")
        self.assertGreaterEqual(cal["auto_calibration"]["interior_score"],
                                0.45)

    def test_validador_aprueba_y_queda_en_el_cal(self):
        spy = SpyOllama(respuesta='{"valido": true, "confianza": 0.9, '
                                  '"razon": "delimita el area de juego", '
                                  '"esquinas": null}')
        cal = self._correr(spy)
        self.assertIsNotNone(cal)
        self.assertEqual(len(spy.llamadas), 1,
                         "una sola llamada de validación por video")
        jv = cal["auto_calibration"]["juez_valida"]
        self.assertTrue(jv["valido"])
        self.assertEqual(spy.llamadas[0]["model"],
                         cd.DEFAULT_JUDGE_MODEL_LOCAL)

    # Resultado en ZONA GRIS [min_score, VETO_SCORE_UMBRAL): plausible pero
    # dudoso — ahí el veredicto del validador SÍ decide.
    GRIS = staticmethod(lambda: {
        "corners": cd._reordenar_por_posicion(TRUE_CORNERS),
        "score": 0.5, "fuente": "sam3", "diag": {},
        "candidatos": {"sam": None, "lineas": None}})

    def test_veto_en_zona_gris_bloquea_la_cal(self):
        spy = SpyOllama(respuesta='{"valido": false, "confianza": 0.9, '
                                  '"razon": "es la cancha de basket", '
                                  '"esquinas": null}')
        cal = self._correr(spy, detect_fake=lambda *a, **k: self.GRIS())
        self.assertIsNone(cal, "score 0.5 (zona gris) + veto = sin cal")

    def test_veto_con_score_fuerte_es_solo_advertencia(self):
        """Medido en vivo: gemma4:e2b vetó en falso un quad 0.787 correcto.
        Con score ≥ VETO_SCORE_UMBRAL la geometría manda: se emite la cal y
        el veredicto queda como advertencia en el cal.json."""
        spy = SpyOllama(respuesta='{"valido": false, "confianza": 0.9, '
                                  '"razon": "no veo coordenadas", '
                                  '"esquinas": null}')
        cal = self._correr(spy)   # GoodSegmenter → score > 0.6
        self.assertIsNotNone(cal, "score fuerte sobrevive al falso veto")
        self.assertIs(cal["auto_calibration"]["juez_valida"]["valido"], False,
                      "la duda del validador queda visible en el cal")

    def test_validador_caido_emite_por_score(self):
        """Sin VLM disponible el consenso NUNCA se cae: emite por score."""
        spy = SpyOllama(respuesta=RuntimeError("ollama caido"))
        cal = self._correr(spy)
        self.assertIsNotNone(cal)
        self.assertIsNone(cal["auto_calibration"]["juez_valida"])

    DEBIL = staticmethod(lambda: {
        "corners": cd._reordenar_por_posicion(TRUE_CORNERS + 200.0),
        "score": 0.2, "fuente": "sam3", "diag": {},
        "candidatos": {"sam": None, "lineas": None}})

    def test_rescate_nunca_emite_ni_con_score_alto(self):
        """Medido en vivo (gym Chihuahua): dos propuestas cloud plausibles
        puntuaron 0.537 y 0.745 y AMBAS eran cancha mala — el score no
        discrimina propuestas de fuente única en gyms con líneas densas.
        Las esquinas que SOLO vio el VLM jamás se auto-emiten."""
        esq = TRUE_CORNERS.tolist()   # puntúa ~0.7 en el frame sintético
        spy = SpyOllama(respuesta='{"esquinas": ' + str(esq) +
                                  ', "confianza": 0.9, "razon": "se ven"}')
        cal = self._correr(spy, detect_fake=lambda *a, **k: self.DEBIL())
        self.assertIsNone(cal, "propuesta de fuente única NO es cal")
        self.assertEqual(len(spy.llamadas), 1, "propone 1 vez, solo guía")

    def test_rescate_queda_como_guia_en_el_qc(self):
        import tempfile
        qc = os.path.join(tempfile.gettempdir(),
                          f"qc_guia_test_{os.getpid()}.jpg")
        esq = TRUE_CORNERS.tolist()
        spy = SpyOllama(respuesta='{"esquinas": ' + str(esq) +
                                  ', "confianza": 0.9, "razon": "se ven"}')
        try:
            cal = self._correr(spy, detect_fake=lambda *a, **k: self.DEBIL(),
                               qc=qc)
            self.assertIsNone(cal)
            self.assertTrue(os.path.exists(qc),
                            "la sugerencia VLM debe quedar en el QC de guía")
        finally:
            if os.path.exists(qc):
                os.remove(qc)

    def test_rescate_por_frame_tampoco_emite(self):
        """El rescate DENTRO de detect_court_corners (ambas etapas fallaron)
        también es fuente única: no compite por la emisión."""
        rescatado = {"corners": cd._reordenar_por_posicion(TRUE_CORNERS),
                     "score": 0.9, "fuente": "qwen-rescate",
                     "diag": {"score_qwen": 0.9},
                     "candidatos": {"sam": None, "lineas": None}}
        spy = SpyOllama()
        cal = self._correr(spy, detect_fake=lambda *a, **k: dict(rescatado))
        self.assertIsNone(cal, "fuente qwen-rescate no debe emitirse")
        self.assertEqual(len(spy.llamadas), 0,
                         "ya hay sugerencia del frame: no se vuelve a pedir")

    def test_rescate_final_alucinado_falla_claro(self):
        """Lo medido con gemma4:e2b: propone esquinas en escala equivocada —
        los gates las matan y el resultado es fallar claro, no cal basura."""
        debil = {"corners": cd._reordenar_por_posicion(TRUE_CORNERS + 200.0),
                 "score": 0.2, "fuente": "sam3", "diag": {},
                 "candidatos": {"sam": None, "lineas": None}}
        spy = SpyOllama(respuesta='{"esquinas": [[25,48],[75,48],[75,72],'
                                  '[25,72]], "confianza": 0.95, '
                                  '"razon": "alucinada"}')
        cal = self._correr(spy, detect_fake=lambda *a, **k: dict(debil))
        self.assertIsNone(cal)

    def test_validador_mejora_con_sus_esquinas(self):
        """El validador dice 'no válido' PERO aporta esquinas que puntúan
        mejor: el equipo las adopta (juez-valida-mejora) y el veto se
        suprime — su lectura ya corrigió el problema que señalaba."""
        gris = {"corners": cd._reordenar_por_posicion(TRUE_CORNERS + 30.0),
                "score": 0.5, "fuente": "sam3", "diag": {},
                "candidatos": {"sam": None, "lineas": None}}
        esq = TRUE_CORNERS.tolist()   # puntúa >0.6 en el frame sintético
        spy = SpyOllama(respuesta='{"valido": false, "confianza": 0.8, '
                                  '"razon": "esta corrido", '
                                  '"esquinas": ' + str(esq) + '}')
        cal = self._correr(spy, detect_fake=lambda *a, **k: dict(gris))
        self.assertIsNotNone(cal, "la mejora del validador debió emitirse")
        self.assertEqual(cal["auto_calibration"]["fuente"],
                         "juez-valida-mejora")
        self.assertGreater(cal["auto_calibration"]["interior_score"], 0.5)

    def test_veto_con_esquinas_rechazadas_sigue_vetando(self):
        """valido=false + esquinas que NO pasan los gates (quad de la red):
        no hay mejora real, el veto en zona gris se mantiene."""
        red = [[520, 30], [760, 35], [700, 640], [560, 635]]
        spy = SpyOllama(respuesta='{"valido": false, "confianza": 0.9, '
                                  '"razon": "es la red", '
                                  '"esquinas": ' + str(red) + '}')
        cal = self._correr(spy, detect_fake=lambda *a, **k: self.GRIS())
        self.assertIsNone(cal, "esquinas inválidas no cuentan como mejora")

    def test_rescate_usa_contexto_cuando_no_hay_best(self):
        """Ninguna etapa vio nada en ningún frame: el VLM propone sobre el
        frame de CONTEXTO y la sugerencia queda en el QC (cal sigue None)."""
        import tempfile
        qc = os.path.join(tempfile.gettempdir(),
                          f"qc_ctx_test_{os.getpid()}.jpg")
        esq = TRUE_CORNERS.tolist()
        spy = SpyOllama(respuesta='{"esquinas": ' + str(esq) +
                                  ', "confianza": 0.9, "razon": "se ven"}')
        try:
            cal = self._correr(spy, detect_fake=lambda *a, **k: None, qc=qc)
            self.assertIsNone(cal)
            self.assertEqual(len(spy.llamadas), 1,
                             "debió pedir propuesta sobre el contexto")
            self.assertTrue(os.path.exists(qc),
                            "QC con la sugerencia aunque no haya best")
        finally:
            if os.path.exists(qc):
                os.remove(qc)

    def test_qc_se_escribe_incluso_con_veto(self):
        import tempfile
        qc = os.path.join(tempfile.gettempdir(),
                          f"qc_veto_test_{os.getpid()}.jpg")
        spy = SpyOllama(respuesta='{"valido": false, "confianza": 0.9, '
                                  '"razon": "x", "esquinas": null}')
        try:
            cal = self._correr(spy, detect_fake=lambda *a, **k: self.GRIS(),
                               qc=qc)
            self.assertIsNone(cal)
            self.assertTrue(os.path.exists(qc),
                            "el QC se escribe aunque haya veto, para inspección")
        finally:
            if os.path.exists(qc):
                os.remove(qc)


class TestCoberturaMovimiento(unittest.TestCase):
    """Señal informativa (NO gate — medido en vivo: la cobertura cruda premia
    quads grandes): fracción del movimiento entre frames dentro del quad."""

    def _frames_con_blob(self, posiciones):
        """Frames grises con un 'blob jugadora' que se mueve por posiciones."""
        frames = []
        for (x, y) in posiciones:
            f = np.full((H, W, 3), 70, np.uint8)
            cv2.circle(f, (x, y), 25, (250, 250, 250), -1)
            frames.append(f)
        return frames

    def test_movimiento_dentro_da_cobertura_alta(self):
        frames = self._frames_con_blob([(600, 400), (700, 450), (650, 500)])
        cob = cd._cobertura_movimiento(frames, TRUE_CORNERS)
        self.assertIsNotNone(cob)
        self.assertGreater(cob, 0.9)

    def test_movimiento_fuera_da_cobertura_baja(self):
        frames = self._frames_con_blob([(100, 60), (200, 80), (150, 100)])
        cob = cd._cobertura_movimiento(frames, TRUE_CORNERS)
        self.assertIsNotNone(cob)
        self.assertLess(cob, 0.1)

    def test_video_estatico_devuelve_none(self):
        f = np.full((H, W, 3), 70, np.uint8)
        self.assertIsNone(cd._cobertura_movimiento([f, f.copy()],
                                                   TRUE_CORNERS))
        self.assertIsNone(cd._cobertura_movimiento([f], TRUE_CORNERS))


class TestParseValido(unittest.TestCase):
    def test_valido_bool_pasa(self):
        v = cd._parse_veredicto('{"valido": true, "confianza": 0.8, '
                                '"razon": "x"}', requiere_ganador=False)
        self.assertIs(v["valido"], True)
        v = cd._parse_veredicto('{"valido": false, "confianza": 0.8, '
                                '"razon": "x"}', requiere_ganador=False)
        self.assertIs(v["valido"], False)

    def test_valido_string_se_ignora(self):
        """'no' como string es truthy — solo se acepta bool real."""
        v = cd._parse_veredicto('{"valido": "no", "confianza": 0.8, '
                                '"razon": "x"}', requiere_ganador=False)
        self.assertNotIn("valido", v)


class TestContratoCal(unittest.TestCase):
    def test_cal_del_consenso_cumple_el_contrato_de_clara(self):
        import clara
        ordered = cd._reordenar_por_posicion(TRUE_CORNERS)
        canon_px = (cd.CANONICAL_CORNERS * 40).astype(np.float32)
        cal = {
            "video_reference": "v.mp4", "frame_shape": [H, W],
            "court_size_m": [float(cd.COURT_W), float(cd.COURT_L)],
            "pixels_per_meter": 40,
            "homography_matrix": cv2.getPerspectiveTransform(
                ordered, canon_px).tolist(),
            "half_court": False, "net_y": float(cd.COURT_L) / 2.0,
            "pixel_corners": ordered.astype(int).tolist(),
        }
        clara.validate_calibration(cal, source="consenso-test")
        self.assertIsNotNone(clara.ball_valid_region(cal, H, W))


if __name__ == "__main__":
    unittest.main()
