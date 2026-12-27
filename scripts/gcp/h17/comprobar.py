"""Control sintético del orden. Usa las funciones del archivo parcheado sin importar Torch."""
import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Event, get_ident
import time
from types import SimpleNamespace


def scheduler(root):
    code = (root / "src" / "clara.py").read_text()
    tree = ast.parse(code)
    funcs = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    run = funcs["run"]
    names = {"_predict_tpu", "_associate_tpu", "_consume_tpu"}
    parts = [f for f in run.body if isinstance(f, ast.FunctionDef) and f.name in names]
    factory = ast.parse("""
def stages(person_model):
    tracker_check = None
    _save_pose = lambda results: None
    _yolo_kw = {"conf": .1}
    _pose_s = _assoc_s = _overlap_s = _last_assoc_begin = _last_assoc_end = 0.0
    return _predict_tpu, _consume_tpu
""").body[0]
    factory.body[-1:-1] = parts
    module = ast.Module(body=[funcs["_ordered_inference"], factory], type_ignores=[])
    ns = dict(time=time, ThreadPoolExecutor=ThreadPoolExecutor, deque=deque)
    exec(compile(ast.fix_missing_locations(module), "ensayo", "exec"), ns)
    return ns["_ordered_inference"], ns["stages"]


class Preds(list):
    device = SimpleNamespace(type="cpu")


class Adapter:
    batch_size = 8

    def __init__(self, overlap=False, fail=""):
        self.first, self.second = Event(), Event()
        self.pose_ids, self.track_ids, self.ids = set(), set(), []
        self.overlap, self.fail = overlap, fail

    def _preprocess_chunk_fixed_shape(self, images):
        return [x.i for x in images]

    def _execute_static_forward(self, batch):
        self.pose_ids.add(get_ident())
        if self.fail == "pose" and batch[0] == 8:
            raise RuntimeError(self.fail)
        if self.overlap and batch[0] == 8:
            if not self.first.wait(3):
                raise RuntimeError("La CPU no inició el lote anterior")
            self.second.set()
        return Preds(batch + [-1]*(8-len(batch))), True

    def _postprocess_and_track_chunk(self, predictions, images, conf, *, coords_scaled_on_tpu):
        self.track_ids.add(get_ident())
        if self.overlap and predictions[0] == 0:
            self.first.set()
            if not self.second.wait(3):
                raise RuntimeError("La TPU esperó al fin de la asociación")
        if self.fail == "tracker" and predictions[0] == 8:
            raise RuntimeError(self.fail)
        if predictions != [x.i for x in images] or not coords_scaled_on_tpu or conf != .1:
            raise RuntimeError("Se cruzaron predicciones")
        self.ids.extend(predictions)
        return [SimpleNamespace(orig_img=x) for x in images]


def main(root):
    ordered, stages = scheduler(root)

    def exercise(n, fail=""):
        model = Adapter(n > 8 and not fail, fail)
        predict, consume = stages(model)
        frames = iter(SimpleNamespace(i=i) for i in range(n))
        stream = ordered(SimpleNamespace(get=frames.__next__), n, 8, predict, None, 1, finish_track=consume)
        ids = [i for i, *_ in stream]
        if ids != list(range(n)) or model.ids != ids:
            raise RuntimeError("Cuadros repetidos, omitidos o reordenados")
        if len(model.pose_ids) != 1 or len(model.track_ids) != 1 or model.pose_ids == model.track_ids:
            raise RuntimeError("No se mantuvo un hilo por etapa")

    for n in (1, 7, 8, 9, 17, 1800, 1803):
        exercise(n)
    for fail in ("pose", "tracker"):
        try:
            exercise(25, fail)
        except RuntimeError as err:
            if str(err) != fail:
                raise
        else:
            raise RuntimeError("Se ocultó un error en " + fail)
    try:
        next(ordered(None, 1, 8, None, object(), 1, finish_track=object()))
    except ValueError:
        pass
    else:
        raise RuntimeError("Se reutilizó un worker ocupado")
    print("OK. Solapamiento, orden, lote final, propagación de fallos y exclusión de balón local.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
