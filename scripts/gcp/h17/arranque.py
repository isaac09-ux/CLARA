"""Mide eventos reales de Docker por capa o importa la imagen local de H17."""
import errno
import fcntl
import json
import os
from pathlib import Path
import pty
import re
import struct
import subprocess
import sys
import termios
import time

STATUS = re.compile(r"([a-f0-9]{12,64}):\s+(Downloading|Extracting|Download complete|"
                    r"Pull complete|Verifying Checksum|Already exists)")


def active_seconds(spans):
    """Unión de intervalos de la misma etapa. Las etapas sí pueden solaparse."""
    if not spans:
        return None
    total = end = 0.0
    for start, stop in sorted(spans):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return round(total, 3)


class Pull:
    def __init__(self):
        self.running = {}
        self.intervals = {"Downloading": [], "Extracting": []}

    def line(self, line, now):
        for layer, state in STATUS.findall(line):
            if layer in self.running:
                prev, start = self.running[layer]
                if prev == state:
                    continue
                self.intervals[prev].append((start, now))
                del self.running[layer]
            if state in self.intervals:
                self.running[layer] = (state, now)
            else:
                print(layer, state, flush=True)

    def report(self):
        def elapsed(kind):
            if any(item[0] == kind for item in self.running.values()):
                return None
            return active_seconds(self.intervals[kind])
        return dict(origen="registro", descarga_s=elapsed("Downloading"),
                    descompresion_s=elapsed("Extracting"), carga_local_s=None)


def pull(image):
    # Sin TTY Docker suele ocultar los sucesos intermedios. No registrar tokens
    # ni acceder al socket del motor fuera de su cliente oficial.
    meter = Pull()
    master, slave = pty.openpty()
    last = ""
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 180, 0, 0))
        with subprocess.Popen(["docker", "pull", image], stdout=slave, stderr=slave) as process:
            os.close(slave)
            slave = None
            tail = b""
            while True:
                try:
                    data = os.read(master, 65536)
                except OSError as exc:
                    if exc.errno != errno.EIO:
                        raise
                    data = b""
                if not data:
                    meter.line(tail.decode(errors="replace"), time.monotonic())
                    break
                lines = re.split(b"[\r\n]", tail + data)
                tail = lines.pop()
                for raw in lines:
                    line = raw.decode(errors="replace")
                    if line.strip():
                        last = line
                    if "error" in line.lower() or "denied" in line.lower():
                        print(line, file=sys.stderr)
                    meter.line(line, time.monotonic())
            if process.wait():
                raise RuntimeError(f"Falló docker pull de {image}. {last}")
    finally:
        os.close(master)
        if slave is not None:
            os.close(slave)
    return meter.report(), image


def preload(image, folder):
    # Tras docker load no siempre existe RepoDigest. Requerir el ID de
    # configuración del manifiesto fijado antes de ejecutar por ID local.
    if (folder / "digest").read_text().strip() != image:
        raise ValueError("La precarga pertenece a otra imagen")
    manifest = json.loads(subprocess.check_output(["docker", "manifest", "inspect", image]))
    expected = manifest["config"]["digest"]
    if not re.fullmatch("sha256:[a-f0-9]{64}", expected):
        raise ValueError("Manifiesto inválido")
    start = time.monotonic()
    subprocess.run(["docker", "load", "-i", str(folder / "runtime.tar")], check=True)
    elapsed = time.monotonic() - start
    found = subprocess.check_output(["docker", "image", "inspect", "--format={{.Id}}", expected], text=True)
    if found.strip() != expected:
        raise ValueError("La imagen local no coincide con Artifact Registry")
    # Docker puede importar blobs comprimidos. No atribuir todo load a descompresión.
    return dict(origen="disco", descarga_s=0.0, descompresion_s=None,
                carga_local_s=round(elapsed, 3)), expected


if __name__ == "__main__":
    image, scratch, path = sys.argv[1:]
    start = time.monotonic()
    info, actual = preload(image, Path(path)) if path else pull(image)
    info.update(imagen=image, total_imagen_s=round(time.monotonic() - start, 3))
    print(json.dumps(info))
    Path(scratch, "ejecutable").write_text(actual)
    Path(scratch, "arranque.json").write_text(json.dumps(info))
