"""
Tests para el módulo de pre-procesamiento de video (video_preprocessor.py).

Verifica:
  1. get_video_info con un video real del proyecto (val_1080p_8s.mp4)
  2. needs_preprocessing → False para ≤4K, True para >4K (mock de ffprobe)
  3. get_optimal_imgsz → 640 (≤1920), 1280 (≤3840), 1280 (>3840)
  4. Manejo de errores: ffprobe no instalado, video inexistente, JSON inválido

Ejecutar:
    pytest tests/test_video_preprocessor.py -v
    python -m pytest tests/test_video_preprocessor.py -v
"""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

# Asegurar que la raíz del proyecto está en el path para importar video_preprocessor
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# También necesitamos src/ en el path para device_utils (importado indirectamente)
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import video_preprocessor as vp

# ── Videos de prueba disponibles en el proyecto ──────────────────────────
# Buscar un video real para el test de integración con ffprobe
_TEST_VIDEO_CANDIDATES = [
    _PROJECT_ROOT / "data" / "val_1080p_8s.mp4",
    _PROJECT_ROOT / "data" / "val_test_10s.mp4",
    _PROJECT_ROOT / "data" / "clip_test.mp4",
    _PROJECT_ROOT / "data" / "test.mp4",
]
_TEST_VIDEO_PATH = None
for _candidate in _TEST_VIDEO_CANDIDATES:
    if _candidate.exists():
        _TEST_VIDEO_PATH = _candidate
        break


# ── Helpers para simular ffprobe ─────────────────────────────────────────

def _make_fake_subprocess_run(stdout: str = "", returncode: int = 0, stderr: str = ""):
    """Factory de mock para subprocess.run."""

    def _fake_run(*args, **kwargs):
        result = mock.MagicMock()
        result.returncode = returncode
        result.stdout = stdout
        result.stderr = stderr
        return result

    return _fake_run


def _ffprobe_output(width=1920, height=1080, duration="8.0", fps_str="30/1",
                    codec="h264", size_bytes="10485760", bitrate="5000000",
                    codec_type="video", **stream_extra):
    """Genera un JSON de ffprobe sintético. stream_extra: campos adicionales
    del stream de video (pix_fmt, color_transfer, color_primaries...)."""
    return json.dumps({
        "streams": [
            {
                "codec_type": codec_type,
                "width": width,
                "height": height,
                "duration": duration,
                "avg_frame_rate": fps_str,
                "r_frame_rate": fps_str,
                "codec_name": codec,
                **stream_extra,
            }
        ],
        "format": {
            "duration": duration,
            "size": size_bytes,
            "bit_rate": bitrate,
        },
    })


# ═══════════════════════════════════════════════════════════════════════════════
#  Tests: HDR (detección y cadena de filtros)
# ═══════════════════════════════════════════════════════════════════════════════

class TestHDR(unittest.TestCase):
    """Detección de HDR y decisión tonemap/escala (el caso real: scouting de
    teléfono en HEVC 10-bit HDR10 que OpenCV decodifica lavado)."""

    def _info(self, **stream_extra):
        with mock.patch("video_preprocessor.shutil.which",
                        return_value="/usr/bin/ffprobe"), \
             mock.patch("video_preprocessor.subprocess.run",
                        return_value=mock.MagicMock(
                            returncode=0, stderr="",
                            stdout=_ffprobe_output(**stream_extra))), \
             mock.patch.object(Path, "exists", return_value=True):
            return vp.get_video_info(Path("/fake/video.mp4"))

    def test_hdr10_pq(self):
        """El formato de los videos reales del ISSSTE (2026-07-05)."""
        info = self._info(codec="hevc", pix_fmt="yuv420p10le",
                          color_transfer="smpte2084", color_primaries="bt2020")
        self.assertTrue(info["is_hdr"])
        self.assertEqual(vp._preprocess_reasons(info), ["hdr"])
        self.assertIn("tonemap", vp._build_filter_chain(info))
        self.assertNotIn("scale=3840", vp._build_filter_chain(info))

    def test_hlg(self):
        info = self._info(color_transfer="arib-std-b67")
        self.assertTrue(info["is_hdr"])

    def test_bt2020_10bit_sin_transfer(self):
        """Fallback: sin metadata de transferencia pero BT.2020 + 10 bits."""
        info = self._info(pix_fmt="yuv420p10le", color_primaries="bt2020")
        self.assertTrue(info["is_hdr"])

    def test_sdr_no_marca_hdr(self):
        info = self._info(pix_fmt="yuv420p", color_transfer="bt709")
        self.assertFalse(info["is_hdr"])
        self.assertEqual(vp._preprocess_reasons(info), [])
        self.assertEqual(vp._build_filter_chain(info), "")

    def test_10bit_sin_bt2020_no_es_hdr(self):
        """10 bits solos (p.ej. grabación pro SDR) NO disparan tonemap."""
        info = self._info(pix_fmt="yuv420p10le")
        self.assertFalse(info["is_hdr"])

    def test_hdr_y_8k_combina_filtros(self):
        info = self._info(width=7680, height=4320,
                          color_transfer="smpte2084")
        self.assertEqual(vp._preprocess_reasons(info), ["hdr", "escala"])
        chain = vp._build_filter_chain(info)
        self.assertIn("tonemap", chain)
        self.assertIn("zscale=w=3840:h=-2:f=spline36:t=linear:npl=100", chain)
        # Escala fusionada en luz lineal PRIMERO (sin buffer 4K/8K float32), tonemap después
        self.assertLess(chain.index("w=3840:h=-2"), chain.index("tonemap"))


# ═══════════════════════════════════════════════════════════════════════════════
#  Tests: get_video_info
# ═══════════════════════════════════════════════════════════════════════════════

class TestGetVideoInfo(unittest.TestCase):
    """Pruebas unitarias para get_video_info usando subprocess mockeado."""

    def test_video_no_existe_lanza_error(self):
        """get_video_info debe lanzar FileNotFoundError si el path no existe."""
        fake_path = Path("/tmp/no_existe_12345.mp4")
        with self.assertRaises(FileNotFoundError):
            vp.get_video_info(fake_path)

    @mock.patch("video_preprocessor.shutil.which", return_value="/usr/bin/ffprobe")
    @mock.patch("video_preprocessor.subprocess.run")
    def test_extrae_metadatos_1080p(self, mock_run, mock_which):
        """get_video_info debe extraer width, height, duration, fps, codec, size, bitrate."""
        mock_run.return_value = mock.MagicMock(
            returncode=0,
            stdout=_ffprobe_output(width=1920, height=1080, duration="8.0",
                                   fps_str="30/1", codec="h264",
                                   size_bytes="10485760", bitrate="5000000"),
            stderr="",
        )
        # Necesitamos que el archivo exista
        with mock.patch.object(Path, "exists", return_value=True):
            info = vp.get_video_info(Path("/fake/video.mp4"))

        self.assertEqual(info["width"], 1920)
        self.assertEqual(info["height"], 1080)
        self.assertEqual(info["duration"], 8.0)
        self.assertEqual(info["fps"], 30.0)
        self.assertEqual(info["codec"], "h264")
        self.assertAlmostEqual(info["size_mb"], 10.0, places=1)
        self.assertEqual(info["bitrate"], 5000000)

    @mock.patch("video_preprocessor.shutil.which", return_value="/usr/bin/ffprobe")
    @mock.patch("video_preprocessor.subprocess.run")
    def test_extrae_4k(self, mock_run, mock_which):
        """get_video_info con resolución 4K (3840x2160)."""
        mock_run.return_value = mock.MagicMock(
            returncode=0,
            stdout=_ffprobe_output(width=3840, height=2160, duration="120.5"),
            stderr="",
        )
        with mock.patch.object(Path, "exists", return_value=True):
            info = vp.get_video_info(Path("/fake/4k_video.mp4"))

        self.assertEqual(info["width"], 3840)
        self.assertEqual(info["height"], 2160)
        self.assertEqual(info["duration"], 120.5)

    @mock.patch("video_preprocessor.shutil.which", return_value="/usr/bin/ffprobe")
    @mock.patch("video_preprocessor.subprocess.run")
    def test_8k(self, mock_run, mock_which):
        """get_video_info con resolución 8K (7680x4320)."""
        mock_run.return_value = mock.MagicMock(
            returncode=0,
            stdout=_ffprobe_output(width=7680, height=4320, duration="60.0"),
            stderr="",
        )
        with mock.patch.object(Path, "exists", return_value=True):
            info = vp.get_video_info(Path("/fake/8k_video.mp4"))

        self.assertEqual(info["width"], 7680)
        self.assertEqual(info["height"], 4320)

    @mock.patch("video_preprocessor.shutil.which", return_value="/usr/bin/ffprobe")
    @mock.patch("video_preprocessor.subprocess.run")
    def test_fps_fraccionario(self, mock_run, mock_which):
        """get_video_info debe parsear FPS fraccionarios (30000/1001 → ~29.97)."""
        mock_run.return_value = mock.MagicMock(
            returncode=0,
            stdout=_ffprobe_output(fps_str="30000/1001"),
            stderr="",
        )
        with mock.patch.object(Path, "exists", return_value=True):
            info = vp.get_video_info(Path("/fake/ntsc.mp4"))

        self.assertAlmostEqual(info["fps"], 29.97, places=1)

    @mock.patch("video_preprocessor.shutil.which", return_value="/usr/bin/ffprobe")
    @mock.patch("video_preprocessor.subprocess.run")
    def test_fps_invalido_usa_fallback(self, mock_run, mock_which):
        """get_video_info debe usar _FALLBACK_FPS si el FPS es 0 o inválido."""
        mock_run.return_value = mock.MagicMock(
            returncode=0,
            stdout=_ffprobe_output(fps_str="0/0"),
            stderr="",
        )
        with mock.patch.object(Path, "exists", return_value=True):
            info = vp.get_video_info(Path("/fake/badfps.mp4"))

        self.assertIsNotNone(info["fps"])
        self.assertGreater(info["fps"], 0)

    @mock.patch("video_preprocessor.shutil.which", return_value="/usr/bin/ffprobe")
    @mock.patch("video_preprocessor.subprocess.run")
    def test_duration_desde_container(self, mock_run, mock_which):
        """get_video_info debe usar duration del container si el stream no la tiene."""
        probe = {
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1280,
                    "height": 720,
                    # sin duration en el stream
                    "avg_frame_rate": "25/1",
                }
            ],
            "format": {
                "duration": "15.0",
                "size": "5242880",
                "bit_rate": "2000000",
            },
        }
        mock_run.return_value = mock.MagicMock(
            returncode=0,
            stdout=json.dumps(probe),
            stderr="",
        )
        with mock.patch.object(Path, "exists", return_value=True):
            info = vp.get_video_info(Path("/fake/nodur.mp4"))

        self.assertEqual(info["duration"], 15.0)

    @mock.patch("video_preprocessor.shutil.which", return_value="/usr/bin/ffprobe")
    @mock.patch("video_preprocessor.subprocess.run")
    def test_sin_stream_video_lanza_error(self, mock_run, mock_which):
        """get_video_info debe lanzar RuntimeError si no hay stream de video."""
        probe = {
            "streams": [
                {"codec_type": "audio", "codec_name": "aac"}
            ],
            "format": {"duration": "5.0", "size": "100000"},
        }
        mock_run.return_value = mock.MagicMock(
            returncode=0,
            stdout=json.dumps(probe),
            stderr="",
        )
        with mock.patch.object(Path, "exists", return_value=True):
            with self.assertRaises(RuntimeError) as cm:
                vp.get_video_info(Path("/fake/audio_only.mp4"))
            self.assertIn("stream de video", str(cm.exception).lower())

    def test_ffprobe_no_instalado_lanza_error_claro(self):
        """Si ffprobe no está en el PATH, el error debe incluir instrucciones de instalación."""
        with mock.patch("video_preprocessor.shutil.which", return_value=None):
            with mock.patch.object(Path, "exists", return_value=True):
                with self.assertRaises(RuntimeError) as cm:
                    vp.get_video_info(Path("/fake/v.mp4"))
                msg = str(cm.exception).lower()
                self.assertIn("ffprobe", msg)
                self.assertIn("instal", msg)  # "instala" o "install"


# ═══════════════════════════════════════════════════════════════════════════════
#  Tests: needs_preprocessing
# ═══════════════════════════════════════════════════════════════════════════════

class TestNeedsPreprocessing(unittest.TestCase):
    """Verifica que needs_preprocessing detecte correctamente videos > 4K."""

    def _mock_info(self, width):
        """Helper: mockea get_video_info para que retorne un width específico."""

        def _fake_get_info(path):
            return {
                "width": width,
                "height": 2160,
                "duration": 10.0,
                "fps": 30.0,
                "codec": "h264",
                "size_mb": 100.0,
                "bitrate": None,
            }

        return _fake_get_info

    @mock.patch("video_preprocessor.get_video_info")
    def test_1080p_no_necesita(self, mock_get_info):
        """1080p (width=1920) NO necesita pre-procesamiento."""
        mock_get_info.side_effect = self._mock_info(1920)
        self.assertFalse(vp.needs_preprocessing(Path("/fake/1080p.mp4")))

    @mock.patch("video_preprocessor.get_video_info")
    def test_4k_no_necesita(self, mock_get_info):
        """4K (width=3840) NO necesita pre-procesamiento."""
        mock_get_info.side_effect = self._mock_info(3840)
        self.assertFalse(vp.needs_preprocessing(Path("/fake/4k.mp4")))

    @mock.patch("video_preprocessor.get_video_info")
    def test_6k_si_necesita(self, mock_get_info):
        """6K (width=6144) SÍ necesita pre-procesamiento."""
        mock_get_info.side_effect = self._mock_info(6144)
        self.assertTrue(vp.needs_preprocessing(Path("/fake/6k.mp4")))

    @mock.patch("video_preprocessor.get_video_info")
    def test_8k_si_necesita(self, mock_get_info):
        """8K (width=7680) SÍ necesita pre-procesamiento."""
        mock_get_info.side_effect = self._mock_info(7680)
        self.assertTrue(vp.needs_preprocessing(Path("/fake/8k.mp4")))

    @mock.patch("video_preprocessor.get_video_info")
    def test_3841_si_necesita(self, mock_get_info):
        """3841 px (>3840) SÍ necesita pre-procesamiento."""
        mock_get_info.side_effect = self._mock_info(3841)
        self.assertTrue(vp.needs_preprocessing(Path("/fake/3841.mp4")))

    @mock.patch("video_preprocessor.get_video_info")
    def test_width_none_no_necesita(self, mock_get_info):
        """Si width es None, asume que NO necesita pre-procesamiento (safe default)."""
        mock_get_info.side_effect = self._mock_info(None)
        self.assertFalse(vp.needs_preprocessing(Path("/fake/unknown.mp4")))


# ═══════════════════════════════════════════════════════════════════════════════
#  Tests: get_optimal_imgsz
# ═══════════════════════════════════════════════════════════════════════════════

class TestGetOptimalImgsz(unittest.TestCase):
    """Verifica que get_optimal_imgsz devuelva el valor correcto por rango."""

    def test_sd_640(self):
        """width <= 1920 → 640."""
        self.assertEqual(vp.get_optimal_imgsz(720), 640)
        self.assertEqual(vp.get_optimal_imgsz(1280), 640)
        self.assertEqual(vp.get_optimal_imgsz(1920), 640)

    def test_2k_a_4k_1280(self):
        """1920 < width <= 3840 → 1280."""
        self.assertEqual(vp.get_optimal_imgsz(1921), 1280)
        self.assertEqual(vp.get_optimal_imgsz(2560), 1280)
        self.assertEqual(vp.get_optimal_imgsz(3840), 1280)

    def test_mayor_a_4k_1280(self):
        """width > 3840 → 1280 (nunca procesa 8K directo)."""
        self.assertEqual(vp.get_optimal_imgsz(3841), 1280)
        self.assertEqual(vp.get_optimal_imgsz(6144), 1280)
        self.assertEqual(vp.get_optimal_imgsz(7680), 1280)

    def test_borde_1920(self):
        """El corte en 1920 es inclusivo para 640."""
        self.assertEqual(vp.get_optimal_imgsz(1920), 640)
        self.assertEqual(vp.get_optimal_imgsz(1921), 1280)

    def test_borde_3840(self):
        """El corte en 3840 es inclusivo para 1280."""
        self.assertEqual(vp.get_optimal_imgsz(3840), 1280)
        # 3841 → sigue siendo 1280, no hay rango superior diferente
        self.assertEqual(vp.get_optimal_imgsz(3841), 1280)


# ═══════════════════════════════════════════════════════════════════════════════
#  Tests: preprocess_video (ffmpeg mock)
# ═══════════════════════════════════════════════════════════════════════════════

class TestPreprocessVideo(unittest.TestCase):
    """Pruebas para preprocess_video con ffmpeg mockeado."""

    def setUp(self):
        self.video_path = Path("/fake/original.mp4")
        self.expected_output = Path("/fake/original_clara.mp4")

    @mock.patch("video_preprocessor.get_video_info")
    @mock.patch("video_preprocessor.shutil.which")
    def test_video_ya_procesado_se_skippea(self, mock_which, mock_get_info):
        """Si _clara.mp4 ya existe con misma duración, se salta el re-proceso."""
        # get_video_info se llama 2 veces: una para el original, otra para el _clara
        mock_get_info.side_effect = [
            # Info del original
            {"width": 7680, "height": 4320, "duration": 60.0, "fps": 30.0,
             "codec": "h264", "size_mb": 500.0, "bitrate": 50000000},
            # Info del _clara.mp4 ya existente (misma duración)
            {"width": 3840, "height": 2160, "duration": 60.0, "fps": 30.0,
             "codec": "h264", "size_mb": 200.0, "bitrate": 20000000},
        ]

        mock_which.return_value = "/usr/bin/ffmpeg"

        with mock.patch.object(Path, "exists", return_value=True):
            result = vp.preprocess_video(self.video_path)

        # Debe retornar el path del _clara ya existente
        self.assertEqual(result, self.expected_output)

    @mock.patch("video_preprocessor.subprocess.Popen")
    @mock.patch("video_preprocessor.shutil.disk_usage")
    @mock.patch("video_preprocessor.get_video_info")
    @mock.patch("video_preprocessor.shutil.which")
    def test_escalado_8k_a_4k(self, mock_which, mock_get_info,
                                mock_disk, mock_popen):
        """Escalar 8K a 4K debe llamar a ffmpeg con scale=3840:-2."""
        # get_video_info es llamado 3 veces:
        #   1) para el original (8K)
        #   2) chequeo de _clara.mp4 existente (duración distinta → no skippea)
        #   3) verificación post-ffmpeg del output (4K)
        mock_get_info.side_effect = [
            # Info del original (8K)
            {"width": 7680, "height": 4320, "duration": 10.0, "fps": 30.0,
             "codec": "h264", "size_mb": 100.0, "bitrate": 50000000},
            # Info del _clara.mp4 existente (duración distinta: 9.0 ≠ 10.0 → no skippea)
            {"width": 3840, "height": 2160, "duration": 9.0, "fps": 30.0,
             "codec": "h264", "size_mb": 50.0, "bitrate": 20000000},
            # Info post-ffmpeg (4K)
            {"width": 3840, "height": 2160, "duration": 10.0, "fps": 30.0,
             "codec": "h264", "size_mb": 50.0, "bitrate": 20000000},
        ]

        mock_which.return_value = "/usr/bin/ffmpeg"
        mock_disk.return_value = mock.MagicMock(free=10 * 1024 * 1024 * 1024)  # 10 GB libres

        # Mock Popen
        mock_process = mock.MagicMock()
        mock_process.returncode = 0
        mock_process.stdout = []  # iterable vacío (sin líneas de progreso)
        mock_process.stderr = mock.MagicMock()
        mock_popen.return_value = mock_process

        # Path.exists y Path.stat deben retornar valores válidos para que
        # el chequeo post-ffmpeg (output_path.exists() y .stat().st_size) pase.
        with mock.patch.object(Path, "exists", return_value=True), \
             mock.patch.object(Path, "stat", return_value=mock.MagicMock(st_size=1000000)):
            result = vp.preprocess_video(self.video_path)

        self.assertEqual(result, self.expected_output)

        # Verificar que ffmpeg fue llamado con los flags correctos
        args = mock_popen.call_args[0][0]
        self.assertIn("scale=3840:-2", " ".join(args))
        self.assertIn("libx264", args)
        self.assertIn("_clara.mp4", args[-1])

    @mock.patch("video_preprocessor.shutil.which")
    def test_ffmpeg_no_instalado_lanza_error_claro(self, mock_which):
        """Si ffmpeg no está en PATH, error claro con instrucciones."""
        mock_which.return_value = None

        with mock.patch("video_preprocessor.get_video_info") as mock_info:
            mock_info.return_value = {
                "width": 7680, "height": 4320, "duration": 10.0,
                "fps": 30.0, "codec": "h264", "size_mb": 100.0, "bitrate": None,
            }
            # output_path no existe → Path.exists() retorna False,
            # asi que preprocess_video NO entra al bloque de skip
            # y llega a la comprobación de ffmpeg.
            with self.assertRaises(RuntimeError) as cm:
                vp.preprocess_video(self.video_path)
            msg = str(cm.exception).lower()
            self.assertIn("ffmpeg", msg)
            self.assertIn("instal", msg)


# ═══════════════════════════════════════════════════════════════════════════════
#  Tests: prepare_for_clara (orquestación)
# ═══════════════════════════════════════════════════════════════════════════════

class TestPrepareForClara(unittest.TestCase):
    """Pruebas de integración para prepare_for_clara."""

    @mock.patch("video_preprocessor.preprocess_video")
    @mock.patch("video_preprocessor.get_video_info")
    def test_video_4k_sin_escalado(self, mock_get_info, mock_preprocess):
        """Video 4K no debe ser escalado; imgsz debe ser 1280."""
        mock_get_info.return_value = {
            "width": 3840, "height": 2160, "duration": 60.0, "fps": 30.0,
            "codec": "h264", "size_mb": 200.0, "bitrate": None,
        }

        with mock.patch.object(Path, "exists", return_value=True):
            result = vp.prepare_for_clara(Path("/fake/4k.mp4"))

        # No debe llamar a preprocess_video
        mock_preprocess.assert_not_called()

        self.assertEqual(result["imgsz"], 1280)
        self.assertFalse(result["was_processed"])
        self.assertEqual(result["processed_path"], Path("/fake/4k.mp4"))
        self.assertEqual(result["original_info"]["width"], 3840)

    @mock.patch("video_preprocessor.preprocess_video")
    @mock.patch("video_preprocessor.get_video_info")
    def test_video_1080p_imgsz_640(self, mock_get_info, mock_preprocess):
        """Video 1080p → imgsz 640, sin escalado."""
        mock_get_info.return_value = {
            "width": 1920, "height": 1080, "duration": 30.0, "fps": 30.0,
            "codec": "h264", "size_mb": 50.0, "bitrate": None,
        }

        with mock.patch.object(Path, "exists", return_value=True):
            result = vp.prepare_for_clara(Path("/fake/1080p.mp4"))

        self.assertEqual(result["imgsz"], 640)
        self.assertFalse(result["was_processed"])

    @mock.patch("video_preprocessor.preprocess_video")
    @mock.patch("video_preprocessor.get_video_info")
    def test_video_8k_se_escala(self, mock_get_info, mock_preprocess):
        """Video 8K debe disparar el escalado y devolver imgsz=1280."""
        # get_video_info es llamado 3 veces:
        #   1) inicial en prepare_for_clara (8K)
        #   2) dentro de needs_preprocessing (8K)
        #   3) después de preprocesar, para recalcular imgsz (4K)
        mock_get_info.side_effect = [
            # Original (8K)
            {"width": 7680, "height": 4320, "duration": 10.0, "fps": 30.0,
             "codec": "h264", "size_mb": 500.0, "bitrate": None},
            # needs_preprocessing → 8K
            {"width": 7680, "height": 4320, "duration": 10.0, "fps": 30.0,
             "codec": "h264", "size_mb": 500.0, "bitrate": None},
            # Después del escalado (4K)
            {"width": 3840, "height": 2160, "duration": 10.0, "fps": 30.0,
             "codec": "h264", "size_mb": 200.0, "bitrate": None},
        ]

        processed_path = Path("/fake/8k_clara.mp4")
        mock_preprocess.return_value = processed_path

        with mock.patch.object(Path, "exists", return_value=True):
            result = vp.prepare_for_clara(Path("/fake/8k.mp4"))

        mock_preprocess.assert_called_once()
        self.assertEqual(result["processed_path"], processed_path)
        self.assertEqual(result["imgsz"], 1280)
        self.assertTrue(result["was_processed"])

    @mock.patch("video_preprocessor.preprocess_video")
    @mock.patch("video_preprocessor.get_video_info")
    def test_skip_preprocess_omite_escalado(self, mock_get_info, mock_preprocess):
        """Con skip_preprocess=True, no se escala aunque el video sea 8K."""
        mock_get_info.return_value = {
            "width": 7680, "height": 4320, "duration": 10.0, "fps": 30.0,
            "codec": "h264", "size_mb": 500.0, "bitrate": None,
        }

        with mock.patch.object(Path, "exists", return_value=True):
            result = vp.prepare_for_clara(Path("/fake/8k.mp4"), skip_preprocess=True)

        mock_preprocess.assert_not_called()
        self.assertFalse(result["was_processed"])
        # imgsz sigue siendo 1280 porque el width original > 1920
        self.assertEqual(result["imgsz"], 1280)


# ═══════════════════════════════════════════════════════════════════════════════
#  Tests: Etapa 4 — >50 GB en GCP (recorte, NVENC, max-height, faststart, timeout)
# ═══════════════════════════════════════════════════════════════════════════════

class TestGCPBatchPreprocessor(unittest.TestCase):
    """Cubre las opciones para videos >50 GB en GCP sin depender de GPU/ffmpeg reales."""

    def _run_preprocess(self, orig_info, **kwargs):
        out_info = {
            "width": orig_info.get("width", 1920),
            "height": kwargs.get("max_height") or orig_info.get("height", 1080),
            "duration": orig_info.get("duration", 600.0),
            "fps": orig_info.get("fps", 60.0),
            "codec": "h264",
            "size_mb": 500.0,
            "bitrate": 12000000,
        }
        mock_proc = mock.MagicMock()
        mock_proc.returncode = 0
        mock_proc.stdout = []
        with mock.patch("video_preprocessor.get_video_info",
                        side_effect=[orig_info, out_info]), \
             mock.patch("video_preprocessor.shutil.which",
                        return_value="/usr/bin/ffmpeg"), \
             mock.patch("video_preprocessor.shutil.disk_usage",
                        return_value=mock.MagicMock(free=200 * 1024**3)), \
             mock.patch("video_preprocessor.subprocess.Popen",
                        return_value=mock_proc) as mock_popen, \
             mock.patch.object(Path, "exists", side_effect=[False, True]), \
             mock.patch.object(Path, "stat",
                               return_value=mock.MagicMock(st_size=5_000_000)):
            out = vp.preprocess_video(Path("/fake/match_50gb.mp4"), **kwargs)
        cmd = mock_popen.call_args[0][0]
        return out, cmd, mock_proc

    def test_recorte_ss_antes_de_i_y_duracion_exacta(self):
        info = {"width": 1920, "height": 1080, "duration": 3600.0, "fps": 60.0,
                "codec": "h264", "size_mb": 50000.0, "bitrate": None, "is_hdr": False}
        with mock.patch("video_preprocessor._has_nvidia_cuda", return_value=False):
            out, cmd, _ = self._run_preprocess(info, start_s=300.0, end_s=1200.0)
        self.assertEqual(out.name, "match_50gb_t300_1200_clara.mp4")
        self.assertIn("-ss", cmd)
        self.assertIn("-i", cmd)
        self.assertLess(cmd.index("-ss"), cmd.index("-i"))
        self.assertEqual(cmd[cmd.index("-ss") + 1], "300")
        self.assertIn("-t", cmd)
        self.assertEqual(cmd[cmd.index("-t") + 1], "900")

    def test_recorte_invalido_lanza_value_error(self):
        with self.assertRaises(ValueError):
            vp.preprocess_video(Path("/fake/v.mp4"), start_s=-5)
        with self.assertRaises(ValueError):
            vp.preprocess_video(Path("/fake/v.mp4"), start_s=200, end_s=100)

    def test_encoder_auto_usa_h264_nvenc_con_gpu_nvidia(self):
        info = {"width": 3840, "height": 2160, "duration": 120.0, "fps": 60.0,
                "codec": "hevc", "size_mb": 2000.0, "bitrate": None, "is_hdr": True}
        with mock.patch("video_preprocessor._has_nvidia_cuda", return_value=True), \
             mock.patch("video_preprocessor._ffmpeg_has_nvenc", return_value=True):
            _, cmd, _ = self._run_preprocess(info, encoder="auto")
        self.assertIn("h264_nvenc", cmd)
        self.assertIn("-preset", cmd)
        self.assertEqual(cmd[cmd.index("-preset") + 1], "p4")
        self.assertIn("-cq", cmd)
        self.assertEqual(cmd[cmd.index("-cq") + 1], "20")
        self.assertIn("-rc", cmd)
        self.assertEqual(cmd[cmd.index("-rc") + 1], "vbr")
        self.assertIn("-maxrate", cmd)
        self.assertIn("-bufsize", cmd)
        self.assertNotIn("libx264", cmd)

    def test_encoder_auto_fallback_a_libx264_sin_nvenc(self):
        info = {"width": 3840, "height": 2160, "duration": 120.0, "fps": 60.0,
                "codec": "hevc", "size_mb": 2000.0, "bitrate": None, "is_hdr": True}
        with mock.patch("video_preprocessor._has_nvidia_cuda", return_value=True), \
             mock.patch("video_preprocessor._ffmpeg_has_nvenc", return_value=False):
            _, cmd, _ = self._run_preprocess(info, encoder="auto")
        self.assertIn("libx264", cmd)
        self.assertNotIn("h264_nvenc", cmd)

    def test_max_height_1080_escala_4k_en_una_pasada(self):
        info = {"width": 3840, "height": 2160, "duration": 60.0, "fps": 60.0,
                "codec": "h264", "size_mb": 1000.0, "bitrate": None, "is_hdr": False}
        self.assertEqual(vp._preprocess_reasons(info, max_height=1080), ["escala"])
        self.assertEqual(
            vp._build_filter_chain(info, max_height=1080),
            "scale=-2:1080:flags=lanczos",
        )
        with mock.patch("video_preprocessor._has_nvidia_cuda", return_value=False):
            _, cmd, _ = self._run_preprocess(info, max_height=1080)
        self.assertIn("-vf", cmd)
        self.assertEqual(cmd[cmd.index("-vf") + 1], "scale=-2:1080:flags=lanczos")

    def test_no_faststart_y_timeout_cero(self):
        info = {"width": 3840, "height": 2160, "duration": 3600.0, "fps": 60.0,
                "codec": "hevc", "size_mb": 50000.0, "bitrate": None, "is_hdr": True}
        with mock.patch("video_preprocessor._has_nvidia_cuda", return_value=False):
            _, cmd, mock_proc = self._run_preprocess(
                info, faststart=False, timeout_s=0, workers=1
            )
        self.assertNotIn("-movflags", cmd)
        self.assertNotIn("+faststart", cmd)
        mock_proc.wait.assert_called_once_with(timeout=None)

    def test_check_disk_space_aborta_en_critico_o_strict(self):
        with mock.patch("video_preprocessor.shutil.disk_usage",
                        return_value=mock.MagicMock(free=40 * 1024**3)):
            # Crítico: 40 GB libres < 50 GB entrada → RuntimeError aunque strict_disk=False
            with self.assertRaises(RuntimeError):
                vp._check_disk_space(Path("/fake/big.mp4"), 50 * 1024.0, strict_disk=False)
        with mock.patch("video_preprocessor.shutil.disk_usage",
                        return_value=mock.MagicMock(free=70 * 1024**3)):
            # 70 GB libres >= 50 GB pero < 100 GB (2x): pasa sin strict, aborta con strict
            vp._check_disk_space(Path("/fake/big.mp4"), 50 * 1024.0, strict_disk=False)
            with self.assertRaises(RuntimeError):
                vp._check_disk_space(Path("/fake/big.mp4"), 50 * 1024.0, strict_disk=True)

    @mock.patch("video_preprocessor.preprocess_video")
    @mock.patch("video_preprocessor.get_video_info")
    def test_prepare_for_clara_propaga_desde_hasta_y_max_height(
        self, mock_get_info, mock_preprocess
    ):
        orig = {"width": 3840, "height": 2160, "duration": 1800.0, "fps": 60.0,
                "codec": "h264", "size_mb": 20000.0, "bitrate": None, "is_hdr": False}
        out_info = {"width": 1920, "height": 1080, "duration": 600.0, "fps": 60.0,
                    "codec": "h264", "size_mb": 1000.0, "bitrate": None, "is_hdr": False}
        mock_get_info.side_effect = [orig, out_info]
        mock_preprocess.return_value = Path("/fake/4k_t100_700_clara.mp4")

        res = vp.prepare_for_clara(
            Path("/fake/4k.mp4"), start_s=100.0, end_s=700.0,
            max_height=1080, encoder="nvenc", faststart=False, timeout_s=0,
        )
        mock_preprocess.assert_called_once_with(
            Path("/fake/4k.mp4"),
            start_s=100.0, end_s=700.0, max_height=1080,
            encoder="nvenc", faststart=False, timeout_s=0, strict_disk=False,
        )
        self.assertTrue(res["was_processed"])
        self.assertEqual(res["imgsz"], 640)

    def test_cli_argparser_flags_gcp(self):
        args = vp._build_argparser().parse_args([
            "partido.mp4", "--desde", "120", "--hasta", "1800",
            "--encoder", "nvenc", "--max-height", "1080",
            "--no-faststart", "--timeout", "0", "--strict-disk",
        ])
        self.assertEqual(args.start_s, 120.0)
        self.assertEqual(args.end_s, 1800.0)
        self.assertEqual(args.encoder, "nvenc")
        self.assertEqual(args.max_height, 1080)
        self.assertTrue(args.no_faststart)
        self.assertEqual(args.timeout_s, 0)
        self.assertTrue(args.strict_disk)


# ═══════════════════════════════════════════════════════════════════════════════
#  Tests: Preprocesador v2 (NVDEC/scale_cuda, HDR híbrido, VFR→CFR, stream copy,
#  fallback GPU→CPU, calidad BT.709/AQ/GOP y paralelización por segmentos)
# ═══════════════════════════════════════════════════════════════════════════════

class TestPreprocessorV2AccelerationAndQuality(unittest.TestCase):
    """Cubre las optimizaciones de velocidad y confiabilidad de v2 sin GPU real."""

    def setUp(self):
        vp._clear_capabilities_cache()

    def tearDown(self):
        vp._clear_capabilities_cache()

    def _caps_stock_l4(self, *, libplacebo: bool = False):
        return {
            "hwaccels": frozenset({"cuda", "vulkan"} if libplacebo else {"cuda"}),
            "has_cuda": True,
            "has_vulkan": libplacebo,
            "has_scale_cuda": True,
            "has_libplacebo": libplacebo,
            "has_zscale": True,
            "has_tonemap": True,
            "has_hwdownload": True,
            "has_nvenc": True,
            "has_libx264": True,
        }

    def test_vfr_detection_distingue_vfr_real_de_ntsc_cfr(self):
        """Diferencia >1 % activa is_vfr; NTSC 30000/1001 vs 30/1 (0.1 %) NO."""
        probe_vfr = json.dumps({
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "duration": "60.0",
                    "avg_frame_rate": "57200/1000",
                    "r_frame_rate": "60/1",
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                },
            ],
            "format": {"duration": "60.0", "size": "104857600", "bit_rate": "12000000"},
        })
        probe_ntsc = json.dumps({
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "duration": "60.0",
                    "avg_frame_rate": "30000/1001",
                    "r_frame_rate": "30/1",
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                }
            ],
            "format": {"duration": "60.0", "size": "52428800", "bit_rate": "6000000"},
        })
        with mock.patch("video_preprocessor.shutil.which", return_value="/usr/bin/ffprobe"), \
             mock.patch.object(Path, "exists", return_value=True):
            with mock.patch("video_preprocessor.subprocess.run",
                            return_value=mock.MagicMock(returncode=0, stderr="", stdout=probe_vfr)):
                info_vfr = vp.get_video_info(Path("/fake/vfr.mp4"))
            with mock.patch("video_preprocessor.subprocess.run",
                            return_value=mock.MagicMock(returncode=0, stderr="", stdout=probe_ntsc)):
                info_ntsc = vp.get_video_info(Path("/fake/ntsc.mp4"))

        self.assertTrue(info_vfr["is_vfr"])
        self.assertAlmostEqual(info_vfr["r_fps"], 60.0, places=2)
        self.assertTrue(info_vfr["has_audio"])
        self.assertEqual(info_vfr["audio_codec"], "aac")
        self.assertEqual(vp._preprocess_reasons(info_vfr), ["vfr"])
        self.assertEqual(vp._preprocess_reasons(info_vfr, fix_vfr=False), [])

        self.assertFalse(info_ntsc["is_vfr"])
        self.assertFalse(info_ntsc["has_audio"])
        self.assertIsNone(info_ntsc["audio_codec"])
        self.assertEqual(vp._preprocess_reasons(info_ntsc), [])

    def test_rotation_y_pix_fmt_no_estandar_se_detectan(self):
        probe_rot = json.dumps({
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "duration": "10.0",
                    "avg_frame_rate": "60/1",
                    "r_frame_rate": "60/1",
                    "codec_name": "hevc",
                    "pix_fmt": "yuv420p10le",
                    "side_data_list": [{"rotation": -90}],
                }
            ],
            "format": {"duration": "10.0", "size": "10485760"},
        })
        with mock.patch("video_preprocessor.shutil.which", return_value="/usr/bin/ffprobe"), \
             mock.patch("video_preprocessor.subprocess.run",
                        return_value=mock.MagicMock(returncode=0, stderr="", stdout=probe_rot)), \
             mock.patch.object(Path, "exists", return_value=True):
            info = vp.get_video_info(Path("/fake/rot.mp4"))
        self.assertEqual(info["rotation"], 270)
        self.assertTrue(info["is_nonstandard_pix_fmt"])
        self.assertEqual(vp._preprocess_reasons(info), ["pix_fmt", "rotacion"])

    def test_tier0_stream_copy_en_recorte_sdr_cfr_y_opt_out(self):
        info = {
            "width": 1920, "height": 1080, "duration": 1800.0, "fps": 60.0,
            "r_fps": 60.0, "is_vfr": False, "codec": "h264", "pix_fmt": "yuv420p",
            "is_hdr": False, "has_audio": True, "audio_codec": "aac", "rotation": 0,
        }
        tiers_copy = vp._plan_transcode_tiers(
            info, ["recorte"], preferred_codec="h264_nvenc",
            caps=self._caps_stock_l4(), allow_stream_copy=True,
        )
        self.assertEqual(tiers_copy[0].name, "stream_copy")
        self.assertTrue(tiers_copy[0].stream_copy)

        cmd = vp._build_ffmpeg_cmd(
            "/usr/bin/ffmpeg", Path("in.mp4"), Path("out.mp4"),
            tiers_copy[0].vf_chain, tiers_copy[0].codec,
            start_s=60.0, end_s=120.0, stream_copy=True,
            has_audio=True, audio_codec="aac",
        )
        self.assertIn("-c:v", cmd)
        self.assertEqual(cmd[cmd.index("-c:v") + 1], "copy")
        self.assertEqual(cmd[cmd.index("-c:a") + 1], "copy")
        self.assertIn("-avoid_negative_ts", cmd)
        self.assertNotIn("-vf", cmd)

        # Opt-out (--no-stream-copy) desactiva Tier 0 y usa NVDEC zero-copy
        tiers_acc = vp._plan_transcode_tiers(
            info, ["recorte"], preferred_codec="h264_nvenc",
            caps=self._caps_stock_l4(), allow_stream_copy=False,
        )
        self.assertEqual(tiers_acc[0].name, "gpu_zerocopy_sdr")

    def test_tier1_gpu_zerocopy_sdr_y_calidad_nvenc(self):
        info = {
            "width": 3840, "height": 2160, "duration": 120.0, "fps": 60.0,
            "r_fps": 60.0, "is_vfr": False, "codec": "hevc", "pix_fmt": "yuv420p",
            "is_hdr": False, "has_audio": True, "audio_codec": "aac", "rotation": 0,
        }
        tiers = vp._plan_transcode_tiers(
            info, ["escala"], max_height=1080, preferred_codec="h264_nvenc",
            caps=self._caps_stock_l4(), nvenc_gpu=1,
        )
        self.assertEqual(
            [t.name for t in tiers],
            ["gpu_zerocopy_sdr", "cpu_vf_nvenc", "cpu_x264"],
        )
        t0 = tiers[0]
        self.assertTrue(t0.hw_output_frames)
        self.assertEqual(
            t0.hwaccel_args,
            ("-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-hwaccel_device", "1"),
        )
        self.assertIn("scale_cuda=w=-2:h=1080:format=nv12:interp_algo=lanczos", t0.vf_chain)

        cmd = vp._build_ffmpeg_cmd(
            "/usr/bin/ffmpeg", Path("4k.mp4"), Path("4k_clara.mp4"),
            t0.vf_chain, t0.codec, output_height=1080, nvenc_gpu=1,
            hwaccel_args=t0.hwaccel_args, hw_output_frames=t0.hw_output_frames,
            audio_codec="aac", has_audio=True, target_fps=60.0, force_cfr=True,
        )
        # -hwaccel va antes de -i; VRAM zero-copy omite -pix_fmt yuv420p
        self.assertLess(cmd.index("-hwaccel"), cmd.index("-i"))
        self.assertNotIn("-pix_fmt", cmd)
        # Calidad NVENC + BT.709 + GOP <= 2s + CFR + audio stream copy
        self.assertIn("-spatial-aq", cmd)
        self.assertEqual(cmd[cmd.index("-spatial-aq") + 1], "1")
        self.assertEqual(cmd[cmd.index("-aq-strength") + 1], "8")
        self.assertEqual(cmd[cmd.index("-rc-lookahead") + 1], "20")
        self.assertEqual(cmd[cmd.index("-tune") + 1], "hq")
        self.assertEqual(cmd[cmd.index("-g") + 1], "120")
        self.assertEqual(cmd[cmd.index("-bf") + 1], "2")
        self.assertEqual(cmd[cmd.index("-colorspace") + 1], "bt709")
        self.assertEqual(cmd[cmd.index("-color_primaries") + 1], "bt709")
        self.assertEqual(cmd[cmd.index("-color_trc") + 1], "bt709")
        self.assertEqual(cmd[cmd.index("-color_range") + 1], "tv")
        self.assertEqual(cmd[cmd.index("-fps_mode") + 1], "cfr")
        self.assertEqual(cmd[cmd.index("-r") + 1], "60")
        self.assertEqual(cmd[cmd.index("-c:a") + 1], "copy")

    def test_tier2_gpu_hybrid_hdr_stock_y_tier1_libplacebo(self):
        info_hdr_4k = {
            "width": 3840, "height": 2160, "duration": 120.0, "fps": 60.0,
            "codec": "hevc", "pix_fmt": "yuv420p10le",
            "color_transfer": "smpte2084", "color_primaries": "bt2020",
            "is_hdr": True, "has_audio": True, "audio_codec": "opus", "rotation": 0,
        }
        # Stock Ubuntu 24.04 (sin libplacebo): Tier 2 híbrido 10-bit
        tiers_stock = vp._plan_transcode_tiers(
            info_hdr_4k, ["hdr", "escala"], max_height=1080,
            preferred_codec="h264_nvenc", caps=self._caps_stock_l4(libplacebo=False),
        )
        self.assertEqual(
            [t.name for t in tiers_stock],
            ["gpu_hybrid_hdr", "cpu_vf_nvenc", "cpu_linear_hdr"],
        )
        vf_hyb = tiers_stock[0].vf_chain
        self.assertIn("scale_cuda=w=-2:h=1080:format=p010le:interp_algo=lanczos", vf_hyb)
        self.assertIn("hwdownload,format=p010le", vf_hyb)
        self.assertIn("tonemap=hable:desat=0", vf_hyb)
        self.assertLess(vf_hyb.index("scale_cuda"), vf_hyb.index("tonemap"))

        # Audio no-AAC (opus) se transcodifica a AAC 128k; sin audio emite -an
        cmd_opus = vp._build_ffmpeg_cmd(
            "/usr/bin/ffmpeg", Path("h.mp4"), Path("h_clara.mp4"),
            vf_hyb, "h264_nvenc", audio_codec="opus", has_audio=True,
        )
        self.assertEqual(cmd_opus[cmd_opus.index("-c:a") + 1], "aac")
        cmd_noaudio = vp._build_ffmpeg_cmd(
            "/usr/bin/ffmpeg", Path("h.mp4"), Path("h_clara.mp4"),
            vf_hyb, "h264_nvenc", audio_codec=None, has_audio=False,
        )
        self.assertIn("-an", cmd_noaudio)
        self.assertNotIn("-c:a", cmd_noaudio)

        # Con libplacebo + vulkan disponibles: Tier 1-HDR precede al híbrido
        tiers_lp = vp._plan_transcode_tiers(
            info_hdr_4k, ["hdr", "escala"], max_height=1080,
            preferred_codec="h264_nvenc", caps=self._caps_stock_l4(libplacebo=True),
        )
        self.assertEqual(
            [t.name for t in tiers_lp],
            ["gpu_zerocopy_hdr", "gpu_hybrid_hdr", "cpu_vf_nvenc", "cpu_linear_hdr"],
        )
        self.assertIn("libplacebo=w=-2:h=1080", tiers_lp[0].vf_chain)
        self.assertIn("tonemapping=hable", tiers_lp[0].vf_chain)

    def test_nvdec_rechaza_h264_10bit_y_422(self):
        self.assertTrue(vp._is_nvdec_compatible("hevc", "yuv420p10le"))
        self.assertTrue(vp._is_nvdec_compatible("h264", "yuv420p"))
        self.assertFalse(vp._is_nvdec_compatible("h264", "yuv420p10le"))
        self.assertFalse(vp._is_nvdec_compatible("hevc", "yuv422p10le"))
        self.assertFalse(vp._is_nvdec_compatible("prores", "yuv422p10le"))

    def test_fallback_automatico_gpu_fallido_a_cpu(self):
        """Si el tier GPU falla en runtime, reintenta automáticamente en el siguiente tier."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "clip4k.mp4"
            src.write_bytes(b"fake-video")
            out_expected = Path(tmp) / "clip4k_clara.mp4"

            orig_info = {
                "width": 3840, "height": 2160, "duration": 60.0, "fps": 60.0,
                "r_fps": 60.0, "is_vfr": False, "codec": "hevc",
                "pix_fmt": "yuv420p", "size_mb": 200.0, "bitrate": None,
                "is_hdr": False, "has_audio": True, "audio_codec": "aac", "rotation": 0,
            }
            out_info = dict(orig_info, width=1920, height=1080, codec="h264", size_mb=80.0)

            seen_cmds: list[list[str]] = []

            def _fake_popen(cmd, **kwargs):
                seen_cmds.append(cmd)
                proc = mock.MagicMock()
                if len(seen_cmds) == 1:
                    # 1er intento (gpu_zerocopy_sdr) falla por driver/NVDEC
                    proc.returncode = 1
                    proc.stdout = ["Cannot load libnvcuvid.so.1\n"]
                else:
                    # 2do intento (cpu_vf_nvenc) triunfa y escribe el archivo
                    Path(cmd[-1]).write_bytes(b"valid-mp4-bytes")
                    proc.returncode = 0
                    proc.stdout = []
                return proc

            with mock.patch("video_preprocessor.get_video_info", side_effect=[orig_info, out_info]), \
                 mock.patch("video_preprocessor.shutil.which", return_value="/usr/bin/ffmpeg"), \
                 mock.patch("video_preprocessor.shutil.disk_usage",
                            return_value=mock.MagicMock(free=100 * 1024**3)), \
                 mock.patch("video_preprocessor._has_nvidia_cuda", return_value=True), \
                 mock.patch("video_preprocessor._nvidia_gpu_count", return_value=1), \
                 mock.patch("video_preprocessor._ffmpeg_has_nvenc", return_value=True), \
                 mock.patch("video_preprocessor._probe_ffmpeg_capabilities",
                            return_value=self._caps_stock_l4()), \
                 mock.patch("video_preprocessor.subprocess.Popen", side_effect=_fake_popen):
                res = vp.preprocess_video(src, max_height=1080, encoder="auto", workers=1)

            self.assertEqual(res, out_expected)
            self.assertEqual(len(seen_cmds), 2)
            self.assertIn("-hwaccel", seen_cmds[0])
            self.assertNotIn("-hwaccel", seen_cmds[1])
            self.assertIn("h264_nvenc", seen_cmds[1])

    def test_resolve_workers_matriz_y_validacion(self):
        self.assertEqual(vp._resolve_workers("auto", 120.0, "h264_nvenc", gpu_count=1), 1)
        self.assertEqual(vp._resolve_workers("auto", 600.0, "h264_nvenc", gpu_count=1), 2)
        self.assertEqual(vp._resolve_workers("auto", 600.0, "h264_nvenc", gpu_count=2), 4)
        self.assertEqual(
            vp._resolve_workers("auto", 600.0, "copy", allow_parallel=False), 1
        )
        with mock.patch("video_preprocessor.os.cpu_count", return_value=32):
            self.assertEqual(vp._resolve_workers("auto", 600.0, "libx264"), 4)
        with mock.patch("video_preprocessor.os.cpu_count", return_value=16):
            self.assertEqual(vp._resolve_workers("auto", 600.0, "libx264"), 2)
        with mock.patch("video_preprocessor.os.cpu_count", return_value=12):
            self.assertEqual(vp._resolve_workers("auto", 600.0, "libx264"), 1)
        with self.assertRaises(ValueError):
            vp._resolve_workers("0", 600.0, "libx264")
        with self.assertRaises(ValueError):
            vp._resolve_workers(99, 600.0, "libx264")

    def test_paralelizacion_workers_2_divide_concatena_y_limpia(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "partido_largo.mp4"
            src.write_bytes(b"raw")
            orig_info = {
                "width": 3840, "height": 2160, "duration": 600.0, "fps": 60.0,
                "r_fps": 60.0, "is_vfr": False, "codec": "hevc",
                "pix_fmt": "yuv420p", "size_mb": 400.0, "bitrate": None,
                "is_hdr": False, "has_audio": True, "audio_codec": "aac", "rotation": 0,
            }
            out_info = dict(orig_info, width=1920, height=1080, codec="h264", size_mb=150.0)
            seen_cmds: list[list[str]] = []

            def _fake_popen(cmd, **kwargs):
                seen_cmds.append(cmd)
                Path(cmd[-1]).write_bytes(b"chunk-or-final-mp4")
                proc = mock.MagicMock()
                proc.returncode = 0
                proc.stdout = []
                return proc

            with mock.patch("video_preprocessor.get_video_info", side_effect=[orig_info, out_info]), \
                 mock.patch("video_preprocessor.shutil.which", return_value="/usr/bin/ffmpeg"), \
                 mock.patch("video_preprocessor.shutil.disk_usage",
                            return_value=mock.MagicMock(free=200 * 1024**3)), \
                 mock.patch("video_preprocessor._has_nvidia_cuda", return_value=True), \
                 mock.patch("video_preprocessor._nvidia_gpu_count", return_value=2), \
                 mock.patch("video_preprocessor._ffmpeg_has_nvenc", return_value=True), \
                 mock.patch("video_preprocessor._probe_ffmpeg_capabilities",
                            return_value=self._caps_stock_l4()), \
                 mock.patch("video_preprocessor.subprocess.Popen", side_effect=_fake_popen):
                out = vp.preprocess_video(src, max_height=1080, encoder="auto", workers=2)

            self.assertEqual(out, Path(tmp) / "partido_largo_clara.mp4")
            self.assertTrue(out.exists())
            # 2 chunks + 1 concat = 3 llamadas ffmpeg
            self.assertEqual(len(seen_cmds), 3)
            concat_cmd = seen_cmds[-1]
            self.assertIn("concat", concat_cmd)
            self.assertEqual(concat_cmd[concat_cmd.index("-c") + 1], "copy")

            chunk_cmds = seen_cmds[:2]
            gpus_used = {c[c.index("-gpu") + 1] for c in chunk_cmds}
            self.assertEqual(gpus_used, {"0", "1"})
            for c in chunk_cmds:
                self.assertIn("-video_track_timescale", c)
                self.assertIn("90000", c)

            # Directorio temporal .clara_chunks_* debe haber sido eliminado
            leftovers = list(Path(tmp).glob(".clara_chunks_*"))
            self.assertEqual(leftovers, [])

    def test_cli_argparser_flags_v2_y_startup_clara(self):
        args = vp._build_argparser().parse_args([
            "partido.mp4", "--workers", "2", "--no-fix-vfr", "--no-stream-copy",
        ])
        self.assertEqual(args.workers, "2")
        self.assertTrue(args.no_fix_vfr)
        self.assertTrue(args.no_stream_copy)

        startup_txt = (_PROJECT_ROOT / "scripts" / "gcp" / "startup_clara.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("--workers", startup_txt)
        self.assertIn("PREPROC_WORKERS", startup_txt)
        self.assertIn("BENCHMARK_PREPROC", startup_txt)

        bench_sh = _PROJECT_ROOT / "scripts" / "gcp" / "run_bench_preproc_l4.sh"
        self.assertNotIn(b"\r\n", bench_sh.read_bytes())
        bench_txt = bench_sh.read_text(encoding="utf-8")
        for tok in ("--comprobar", "--ejecutar", "--resultado", "BENCHMARK_PREPROC=1", "benchmark_preproc_l4.py"):
            self.assertIn(tok, bench_txt)

        from scripts.gcp import benchmark_preproc_l4 as bp
        v1_cmd = bp._build_v1_cmd(
            "/usr/bin/ffmpeg", Path("in.mp4"), Path("out.mp4"),
            is_hdr=True, scale_1080=True, codec="h264_nvenc",
        )
        self.assertIn("h264_nvenc", v1_cmd)
        self.assertNotIn("-hwaccel", v1_cmd)
        self.assertIn("tonemap=hable:desat=0", " ".join(v1_cmd))

    def test_exact_trim_between_keyframes_and_cache(self):
        import shutil
        import subprocess
        import tempfile
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            self.skipTest("Falta ffmpeg o ffprobe")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "match.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "color=black:s=160x90:r=30:d=6,drawbox=color=white:t=fill:enable='gte(t,3)'",
                "-c:v", "libx264", "-threads", "2", "-g", "120", "-sc_threshold", "0",
                "-bf", "0", str(src),
            ], check=True, timeout=30)
            stats = {}
            args = dict(start_s=3, end_s=5, encoder="cpu", workers=1, stats=stats)
            out = vp.preprocess_video(src, **args)
            self.assertNotEqual(stats["used_tier"], "stream_copy")
            info = vp.get_video_info(out)
            self.assertEqual(info["frame_count"], 60)
            self.assertAlmostEqual(info["duration"], 2.0, places=2)
            first = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(out), "-frames:v", "1",
                "-vf", "scale=1:1", "-pix_fmt", "gray", "-f", "rawvideo", "-",
            ], timeout=30)
            self.assertGreater(first[0], 240)
            self.assertEqual(vp.preprocess_video(src, **args), out)
            self.assertEqual(stats["used_tier"], "cache")
            for bad in (dict(frame_count=65), dict(start_time=.2), dict(duration=2.2)):
                self.assertFalse(vp._matches_trim({**info, **bad}, 2., 30))

    def test_integracion_sintetica_real_hdr_y_chunks_si_hay_ffmpeg(self):
        """Prueba real con ffmpeg/ffprobe sintético: HDR→SDR 720p→360p + concat 2 workers."""
        import shutil
        import subprocess
        import tempfile
        ffmpeg_bin = shutil.which("ffmpeg")
        ffprobe_bin = shutil.which("ffprobe")
        if not ffmpeg_bin or not ffprobe_bin:
            self.skipTest("ffmpeg/ffprobe no disponibles en PATH.")

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Sintético HDR10 1280x720 -> preprocesado CPU a 360p SDR BT.709
            hdr_src = Path(tmp) / "synth_hdr.mp4"
            gen_hdr = subprocess.run(
                [
                    ffmpeg_bin, "-y", "-v", "error",
                    "-f", "lavfi",
                    "-i", (
                        "testsrc2=size=640x360:rate=30:duration=1.5,"
                        "format=yuv420p10le,"
                        "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc"
                    ),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p10le",
                    "-color_primaries", "bt2020", "-color_trc", "smpte2084",
                    "-colorspace", "bt2020nc",
                    str(hdr_src),
                ],
                capture_output=True, text=True, timeout=60,
            )
            if gen_hdr.returncode != 0:
                self.skipTest(f"libx264 10-bit no disponible para generar HDR sintético: {gen_hdr.stderr}")

            hdr_out = vp.preprocess_video(
                hdr_src, max_height=240, encoder="cpu", workers=1, faststart=True
            )
            out_info = vp.get_video_info(hdr_out)
            self.assertFalse(out_info["is_hdr"])
            self.assertEqual(out_info["height"], 240)
            self.assertEqual(out_info["color_primaries"], "bt709")
            self.assertEqual(out_info["pix_fmt"], "yuv420p")

            # 2) Sintético SDR 12s con audio AAC -> preprocesado paralelo con workers=2
            sdr_src = Path(tmp) / "synth_12s.mp4"
            gen_sdr = subprocess.run(
                [
                    ffmpeg_bin, "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=12",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "64k",
                    str(sdr_src),
                ],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(gen_sdr.returncode, 0, gen_sdr.stderr)
            par_out = vp.preprocess_video(
                sdr_src, max_height=240, encoder="cpu", preset="ultrafast",
                workers=2, faststart=True,
            )
            par_info = vp.get_video_info(par_out)
            self.assertEqual(par_info["height"], 240)
            self.assertTrue(par_info["has_audio"])
            self.assertAlmostEqual(par_info["duration"], 12.0, delta=0.6)
            self.assertEqual(list(Path(tmp).glob(".clara_chunks_*")), [])


# ═══════════════════════════════════════════════════════════════════════════════
#  Test de integración con ffprobe real (si está instalado y hay video)
# ═══════════════════════════════════════════════════════════════════════════════

@unittest.skipIf(
    _TEST_VIDEO_PATH is None,
    "No se encontró un video de prueba en data/ (val_1080p_8s.mp4, etc.)",
)
class TestGetVideoInfoIntegration(unittest.TestCase):
    """Test de integración con ffprobe real sobre un video del proyecto."""

    def test_get_video_info_video_real(self):
        """get_video_info debe extraer metadatos correctos de un video real."""
        try:
            info = vp.get_video_info(_TEST_VIDEO_PATH)
        except RuntimeError as e:
            if "ffprobe" in str(e).lower():
                self.skipTest("ffprobe no está instalado en este entorno.")
            raise

        # Verificar que los campos esenciales están presentes
        self.assertIsNotNone(info["width"])
        self.assertIsNotNone(info["height"])
        self.assertGreater(info["width"], 0)
        self.assertGreater(info["height"], 0)

        # La duración debe ser un float positivo
        self.assertIsNotNone(info["duration"])
        self.assertGreater(info["duration"], 0)

        # El FPS debe ser razonable (entre 1 y 120)
        self.assertIsNotNone(info["fps"])
        self.assertGreater(info["fps"], 0)
        self.assertLess(info["fps"], 121)

        # El codec debe ser un string no vacío
        self.assertIsNotNone(info["codec"])
        self.assertIsInstance(info["codec"], str)
        self.assertGreater(len(info["codec"]), 0)

        # El tamaño debe ser positivo
        self.assertIsNotNone(info["size_mb"])
        self.assertGreater(info["size_mb"], 0)

        print(f"\n    Video: {_TEST_VIDEO_PATH.name}")
        print(f"    Resolución: {info['width']}x{info['height']}")
        print(f"    Duración: {info['duration']}s")
        print(f"    FPS: {info['fps']}")
        print(f"    Codec: {info['codec']}")
        print(f"    Tamaño: {info['size_mb']:.1f} MB")


# ══════════════════════════════════════════════════════════════════════════════
#  Runner
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    unittest.main(verbosity=2)
