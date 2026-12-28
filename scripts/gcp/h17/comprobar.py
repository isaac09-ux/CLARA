"""Comprobar el orden de pose y balón sin cargar modelos ni reservar una L4."""
import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import get_ident
import time
from types import SimpleNamespace


def main(root):
    tree = ast.parse((root / "src" / "clara.py").read_text())
    ordered = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "_ordered_inference")
    ns = dict(time=time, ThreadPoolExecutor=ThreadPoolExecutor, deque=deque)
    exec(compile(ast.Module(body=[ordered], type_ignores=[]), "ensayo", "exec"), ns)

    def exercise(n, batch, fail=""):
        frames = iter(SimpleNamespace(i=i) for i in range(n))
        pose_threads, ball_threads, flushed = set(), set(), []

        def pose(images):
            pose_threads.add(get_ident())
            if fail == "pose" and images[0].i == 8:
                raise RuntimeError(fail)
            return [SimpleNamespace(orig_img=im) for im in images], 0.0

        def ball(image, index):
            ball_threads.add(get_ident())
            if fail == "balón" and index == 8:
                raise RuntimeError(fail)
            return index, image.i

        stream = ns["_ordered_inference"](SimpleNamespace(get=frames.__next__), n, batch,
                                          pose, ball, 1, flush_ball=lambda: flushed.append(get_ident()))
        total = 0
        try:
            for i, image, tracked, future, *_ in stream:
                if i != total or tracked.orig_img is not image or future.result() != (i, i):
                    raise RuntimeError("Pose y balón fuera de orden")
                total += 1
        finally:
            stream.close()
        if total != n or len(pose_threads) != 1 or ball_threads != set(flushed) or len(flushed) != 1:
            raise RuntimeError("Cuadros incompletos o vaciado incorrecto de V4c")

    for count, batch in ((1, 1), (7, 8), (17, 8), (1800, 1)):
        exercise(count, batch)
    for fail in ("pose", "balón"):
        try:
            exercise(25, 8, fail)
        except RuntimeError as err:
            if str(err) != fail:
                raise
        else:
            raise RuntimeError("Se ocultó un error en " + fail)
    print("OK. Orden de pose y balón, lote final, vaciado y propagación de fallos.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
