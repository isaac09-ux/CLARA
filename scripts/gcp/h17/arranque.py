"""Mide eventos reales de Docker por capa o importa la imagen local de H17."""
import base64
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

try:
    import fcntl
    import pty
    import termios
except ImportError:
    fcntl = pty = termios = None

STATUS = re.compile(r"([a-f0-9]{12,64}):\s+(Downloading|Extracting|Download complete|"
                    r"Pull complete|Verifying Checksum|Already exists)")
DIGEST = re.compile(r"sha256:[a-f0-9]{64}")
OFFLINE_TAG = "clara-h17:offline"
MAX_CONFIG_BYTES = 10 * 1024 * 1024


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


class _StripCrossHostAuth(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise ValueError("Redirección sin HTTPS al verificar la imagen")
        next_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if next_req is not None:
            if urllib.parse.urlsplit(req.full_url).netloc != urllib.parse.urlsplit(next_req.full_url).netloc:
                next_req.remove_header("Authorization")
        return next_req


def _resolve_manifest(image):
    repo_ref, sep, manifest_digest = image.rpartition("@")
    if not sep or not repo_ref or not DIGEST.fullmatch(manifest_digest):
        raise ValueError("Referencia de imagen sin digest")
    manifest = json.loads(subprocess.check_output(["docker", "manifest", "inspect", image]))
    if "config" not in manifest and isinstance(manifest.get("manifests"), list):
        amd64 = next(
            (m.get("digest", "") for m in manifest["manifests"]
             if (m.get("platform") or {}).get("os") == "linux"
             and (m.get("platform") or {}).get("architecture") == "amd64"),
            "",
        )
        if not DIGEST.fullmatch(amd64):
            raise ValueError("Manifiesto multiplataforma sin variante linux/amd64")
        manifest_digest = amd64
        manifest = json.loads(subprocess.check_output(["docker", "manifest", "inspect", f"{repo_ref}@{amd64}"]))
    expected_config = (manifest.get("config") or {}).get("digest", "")
    if not DIGEST.fullmatch(expected_config):
        raise ValueError("Manifiesto inválido")
    return expected_config, manifest_digest


def _fetch_config_blob(image, expected_config):
    repo_ref = image.rpartition("@")[0]
    host, sep, repo = repo_ref.partition("/")
    if not sep or not re.fullmatch(r"[a-z0-9-]+-docker\.pkg\.dev", host) or not repo:
        raise ValueError("Referencia de imagen inválida")
    oauth_token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    if not oauth_token:
        raise RuntimeError("No se obtuvo token de gcloud para verificar el config de la imagen")
    opener = urllib.request.build_opener(_StripCrossHostAuth())
    blob_url = f"https://{host}/v2/{repo}/blobs/{expected_config}"

    def fetch(url, auth):
        req = urllib.request.Request(url, headers={"Authorization": auth})
        with opener.open(req, timeout=30) as resp:
            data = resp.read(MAX_CONFIG_BYTES + 1)
            if len(data) > MAX_CONFIG_BYTES:
                raise ValueError("Config de imagen demasiado grande")
            return data

    try:
        return fetch(blob_url, f"Bearer {oauth_token}")
    except urllib.error.HTTPError as err:
        try:
            if err.code != 401:
                raise
            challenge = err.headers.get("WWW-Authenticate", "") if err.headers else ""
            if not challenge.lower().startswith("bearer "):
                raise
        finally:
            err.close()
        params = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
        realm = params.get("realm", "")
        parsed = urllib.parse.urlsplit(realm)
        if parsed.scheme != "https" or parsed.netloc.lower() != host.lower():
            raise ValueError(f"Realm de autenticación inesperado: {realm!r}")
        query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        for key in ("service", "scope"):
            if params.get(key):
                query.append((key, params[key]))
        token_url = urllib.parse.urlunsplit((
            parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(query), "",
        ))
        basic = base64.b64encode(f"oauth2accesstoken:{oauth_token}".encode("ascii")).decode("ascii")
        token_body = json.loads(fetch(token_url, f"Basic {basic}"))
        reg_token = token_body.get("token") or token_body.get("access_token")
        if not reg_token:
            raise ValueError("El registro no devolvió token Bearer")
        return fetch(blob_url, f"Bearer {reg_token}")


def _local_config(folder, digest):
    # docker save usa tar sin comprimir. Saltar capas por seek, sin extraer
    # archivos del disco ni copiar varios GiB para consultar un JSON.
    sidecar = folder / "config.json"
    if sidecar.is_file():
        with sidecar.open("rb") as stream:
            return stream.read(MAX_CONFIG_BYTES + 1)
    archive = folder / "runtime.tar"
    if not archive.is_file():
        return None
    key = digest.split(":", 1)[1]
    with tarfile.open(archive, mode="r:") as tar:
        for member in tar:
            if member.name.removeprefix("./") not in (key + ".json", "blobs/sha256/" + key):
                continue
            if not member.isfile() or member.size > MAX_CONFIG_BYTES:
                raise ValueError("Config de precarga inválido")
            with tar.extractfile(member) as stream:
                return stream.read(MAX_CONFIG_BYTES + 1)
    return None


def _verify_config_match(local, raw_config, expected_config):
    if "sha256:" + hashlib.sha256(raw_config).hexdigest() != expected_config:
        raise ValueError("El config descargado no coincide con el manifiesto")
    remote = json.loads(raw_config)
    remote_rootfs = remote.get("rootfs") or {}
    diff_ids = remote_rootfs.get("diff_ids")
    if (remote_rootfs.get("type") != "layers"
            or not isinstance(diff_ids, list)
            or not diff_ids
            or not all(isinstance(d, str) and DIGEST.fullmatch(d) for d in diff_ids)):
        raise ValueError("Config remoto sin capas válidas")
    local_rootfs = local.get("RootFS") or {}
    if local_rootfs.get("Type") != "layers" or local_rootfs.get("Layers") != diff_ids:
        raise ValueError("La imagen local no coincide con Artifact Registry (capas)")
    remote_cfg = remote.get("config") or {}
    local_cfg = local.get("Config") or {}
    for list_key in ("Entrypoint", "Cmd", "Env"):
        if list(local_cfg.get(list_key) or []) != list(remote_cfg.get(list_key) or []):
            raise ValueError(f"La imagen local no coincide con Artifact Registry ({list_key})")
    for key in ("Volumes", "Healthcheck"):
        if (local_cfg.get(key) or {}) != (remote_cfg.get(key) or {}):
            raise ValueError(f"La imagen local no coincide con Artifact Registry ({key})")
    for str_key in ("WorkingDir", "User"):
        if (local_cfg.get(str_key) or "") != (remote_cfg.get(str_key) or ""):
            raise ValueError(f"La imagen local no coincide con Artifact Registry ({str_key})")


def preload(image, folder):
    # En Docker clásico .Id es el digest del config; con containerd image store
    # (predeterminado en Docker 29+) .Id es el digest del manifiesto/índice OCI.
    # Inspeccionar la etiqueta cargada y verificar identidad por ID o por
    # RootFS.Layers + Config frente al blob de configuración fijado en el registro.
    if (folder / "digest").read_text().strip() != image:
        raise ValueError("La precarga pertenece a otra imagen")
    expected_config, manifest_digest = _resolve_manifest(image)
    start = time.monotonic()
    subprocess.run(["docker", "load", "-i", str(folder / "runtime.tar")], check=True)
    elapsed = time.monotonic() - start
    inspected = json.loads(subprocess.check_output(["docker", "image", "inspect", OFFLINE_TAG]))
    if not isinstance(inspected, list) or not inspected:
        raise ValueError(f"No se encontró {OFFLINE_TAG} tras docker load")
    local = inspected[0]
    local_id = str(local.get("Id", "")).strip()
    if not DIGEST.fullmatch(local_id):
        raise ValueError("ID local inválido tras docker load")
    verification = "id"
    if local_id not in (expected_config, manifest_digest):
        raw_config = _local_config(folder, expected_config)
        verification = "config_local"
        if raw_config is None:
            raw_config = _fetch_config_blob(image, expected_config)
            verification = "config_registro"
        _verify_config_match(local, raw_config, expected_config)
    try:
        checked = subprocess.check_output(
            ["docker", "image", "inspect", "--format={{.Id}}", local_id], text=True
        ).strip()
    except subprocess.CalledProcessError:
        # Algunos motores sólo resuelven el nombre tras docker load.
        current = json.loads(subprocess.check_output(["docker", "image", "inspect", OFFLINE_TAG]))
        if len(current) != 1 or current[0].get("Id") != local_id:
            raise ValueError("La etiqueta local cambió tras validar la imagen")
        executable = OFFLINE_TAG
    else:
        if checked != local_id:
            raise ValueError("Docker devolvió un ID contradictorio para la precarga")
        executable = local_id
    # Docker puede importar blobs comprimidos. No atribuir todo load a descompresión.
    return dict(origen="disco", verificacion=verification, descarga_s=0.0, descompresion_s=None,
                carga_local_s=round(elapsed, 3)), executable


if __name__ == "__main__":
    image, scratch, path = sys.argv[1:]
    start = time.monotonic()
    info, actual = preload(image, Path(path)) if path else pull(image)
    info.update(imagen=image, total_imagen_s=round(time.monotonic() - start, 3))
    print(json.dumps(info))
    Path(scratch, "ejecutable").write_text(actual)
    Path(scratch, "arranque.json").write_text(json.dumps(info))
