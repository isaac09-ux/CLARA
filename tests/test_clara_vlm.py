"""Tests del envío de datos a Gemini (clara_vlm.py) — sin red.

Blindan construir_contents: el control de muestreo (fps/desde/hasta) usa
VideoMetadata del SDK real (google-genai está en requirements); sin opciones
el contents queda como [File, prompt] (la forma simple que el SDK convierte).
Se saltan si google-genai no está instalado.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

try:
    from google.genai import types  # noqa: F401
    import clara_vlm as cv
    HAVE_GENAI = True
except (ImportError, SystemExit):
    HAVE_GENAI = False


@unittest.skipUnless(HAVE_GENAI, "google-genai no instalado")
class TestConstruirContents(unittest.TestCase):
    class FakeFile:
        uri = "https://generativelanguage.googleapis.com/v1beta/files/abc"
        mime_type = "video/mp4"

    def test_sin_opciones_pasa_el_file_directo(self):
        contents = cv.construir_contents(self.FakeFile, "prompt")
        self.assertEqual(len(contents), 2)
        self.assertIs(contents[0], self.FakeFile)
        self.assertEqual(contents[1], "prompt")

    def test_fps_construye_part_con_video_metadata(self):
        contents = cv.construir_contents(self.FakeFile, "prompt", fps=5)
        parte = contents[0]
        self.assertEqual(parte.video_metadata.fps, 5.0)
        self.assertEqual(parte.file_data.file_uri, self.FakeFile.uri)
        self.assertEqual(parte.file_data.mime_type, "video/mp4")
        # el video va ANTES del texto (recomendación de Google)
        self.assertEqual(contents[1], "prompt")

    def test_offsets_en_segundos(self):
        contents = cv.construir_contents(self.FakeFile, "p", desde=3, hasta=45)
        vm = contents[0].video_metadata
        self.assertEqual(vm.start_offset, "3s")
        self.assertEqual(vm.end_offset, "45s")
        self.assertIsNone(vm.fps)


if __name__ == "__main__":
    unittest.main()
