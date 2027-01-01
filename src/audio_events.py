#!/usr/bin/env python3
"""
audio_events.py — Detección de eventos por AUDIO para CLARA (voleibol).

Por qué AUDIO: CLARA analiza footage 720p desde tribuna, con jugadoras a ~38px.
A esa resolución el detector VISUAL del balón y de poses sufre muchísimo. El
audio, en cambio, es INMUNE a la resolución: el silbato del árbitro y el "pock"
del golpe al balón suenan igual de claros a 38px que a 380px. Por eso este
post-procesador es el win más barato — canibaliza dos señales acústicas que el
pipeline visual no puede dar gratis:

  1. SILBATO del árbitro → delimita inicio/fin de cada rally.
     Vía PANNs (panns_inference, Apache-2.0): CNN14 preentrenada en AudioSet
     (527 clases) corriendo en CPU. Buscamos las clases "Whistle"/"Whistling"
     por nombre en el labels csv que trae el paquete.
     Ref: https://github.com/qiuqiangkong/panns_inference

  2. ONSET del golpe al balón → timestamps de contacto (saque/remate/bloqueo
     tienen un ataque impulsivo <1ms) INDEPENDIENTES del detector visual del
     balón. Vía librosa.onset.onset_detect (ISC/BSD).
     NOTA DE LICENCIA: usamos librosa a propósito; NO aubio (GPL).
     Ref: https://librosa.org/

DISEÑO (patrón CLARA, igual que touch_machine.py / temporal_touch_head.py):
post-procesador standalone con DEGRADACIÓN CON GRACIA. Si falta panns_inference,
librosa o ffmpeg, el módulo NO revienta al importar: avisa y devuelve listas
vacías o cae al otro método. Los imports pesados están guardados con flags
`_HAS_PANNS` / `_HAS_LIBROSA`.

Smoke test:
    python src/audio_events.py partido.mp4
    python src/audio_events.py partido.mp4 --fps 30
"""

import os
import sys
import shutil
import tempfile
import subprocess

import numpy as np

VERSION = "0.1"

# PANNs espera audio mono a 32 kHz (así fue entrenada CNN14 en AudioSet).
PANNS_SR = 32000


# ─── Imports pesados guardados: importar el módulo NUNCA debe fallar ─────
# panns_inference arrastra torch; librosa arrastra numba/soundfile. Si no están
# instalados, seguimos vivos con las flags en False y degradamos con gracia.
try:
    import librosa  # noqa: F401
    _HAS_LIBROSA = True
except Exception:
    librosa = None
    _HAS_LIBROSA = False

try:
    import panns_inference  # noqa: F401
    _HAS_PANNS = True
except Exception:
    panns_inference = None
    _HAS_PANNS = False


def _scratch_dir():
    """Devuelve un dir escribible para wav temporales (CLARA_TMP_DIR o tempdir)."""
    override = (os.environ.get("CLARA_TMP_DIR") or "").strip()
    if override:
        try:
            os.makedirs(override, exist_ok=True)
            return override
        except Exception:
            pass
    return tempfile.gettempdir()


def _ffmpeg_bin():
    """Ruta a ffmpeg. PATH primero; si no está (winget NO añade shim al PATH hasta
    reiniciar la shell), busca las ubicaciones típicas de winget/choco en Windows.
    Devuelve la ruta o None."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import glob
    home = os.path.expanduser("~")
    cands = glob.glob(os.path.join(
        home, r"AppData\Local\Microsoft\WinGet\Packages",
        "Gyan.FFmpeg*", "**", "bin", "ffmpeg.exe"), recursive=True)
    cands.append(r"C:\ProgramData\chocolatey\bin\ffmpeg.exe")
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def _have_ffmpeg():
    """True si hay un ffmpeg invocable (PATH o ubicaciones de winget/choco)."""
    return _ffmpeg_bin() is not None


# ─── 1. Extracción de audio ──────────────────────────────────────────────
def extract_audio(video_path, sr=PANNS_SR, max_seconds=None):
    """video → (waveform mono np.float32 en [-1,1], sr) vía ffmpeg.

    Saca un wav temporal mono al sample-rate pedido (PANNs quiere 32 kHz) y lo
    lee de vuelta. Prefiere soundfile (rápido); cae a librosa si está; como
    último recurso parsea el header WAV a mano (sin deps). Si ffmpeg falta,
    lanza RuntimeError con un mensaje claro — el llamador decide si degradar.

    max_seconds: si se da, sólo extrae los primeros N segundos (ffmpeg -t) —
    útil para no cargar horas de audio de un partido completo en una prueba.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"No existe el video: {video_path}")
    if not _have_ffmpeg():
        raise RuntimeError(
            "ffmpeg no está en el PATH; no puedo extraer audio. "
            "Instálalo (https://ffmpeg.org) o pásame un wav ya extraído."
        )

    out_dir = _scratch_dir()
    base = os.path.splitext(os.path.basename(video_path))[0]
    import uuid
    wav_path = os.path.join(
        out_dir, f"_clara_audio_{base}_{sr}_{os.getpid()}_{uuid.uuid4().hex[:8]}.wav"
    )

    # -vn sin video, -ac 1 mono, -ar sr, PCM 16-bit (universalmente legible).
    # -t (si max_seconds) limita la duración extraída.
    cmd = [_ffmpeg_bin(), "-y", "-i", video_path]
    if max_seconds:
        cmd += ["-t", str(float(max_seconds))]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr),
            "-acodec", "pcm_s16le", "-f", "wav", wav_path]
    try:
        subprocess.run(
            cmd, check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        wav, real_sr = _read_wav(wav_path, sr)
        return wav, real_sr
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg falló extrayendo audio de {video_path}: {e}")
    finally:
        try:
            if os.path.exists(wav_path):
                os.remove(wav_path)
        except OSError:
            pass


def _read_wav(wav_path, sr):
    """Lee un wav mono a np.float32. soundfile → librosa → parser manual."""
    # 1) soundfile (lo trae librosa; rápido y robusto)
    try:
        import soundfile as sf
        wav, real_sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if wav.ndim > 1:                      # por si vino estéreo, promediamos
            wav = wav.mean(axis=1).astype(np.float32)
        return np.ascontiguousarray(wav, dtype=np.float32), int(real_sr)
    except Exception:
        pass
    # 2) librosa
    if _HAS_LIBROSA:
        try:
            wav, real_sr = librosa.load(wav_path, sr=sr, mono=True)
            return np.ascontiguousarray(wav, dtype=np.float32), int(real_sr)
        except Exception:
            pass
    # 3) parser manual mínimo de PCM_s16le mono (sin deps externas)
    return _read_wav_pcm16(wav_path)


def _read_wav_pcm16(wav_path):
    """Parser WAV de emergencia: PCM 16-bit. Devuelve (float32, sr)."""
    import wave
    with wave.open(wav_path, "rb") as w:
        n = w.getnframes()
        sr = w.getframerate()
        ch = w.getnchannels()
        raw = w.readframes(n)
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


# ─── 2. Silbatos vía PANNs (CNN14 / AudioSet) ────────────────────────────
_PANNS_TAGGER = None   # cache del modelo (cargarlo es caro)


def _get_panns_tagger():
    """Carga (1 vez) panns_inference.AudioTagging en CPU. None si no se puede."""
    global _PANNS_TAGGER
    if not _HAS_PANNS:
        return None
    if _PANNS_TAGGER is None:
        try:
            import torch
            from panns_inference import AudioTagging
            panns_dev = "cuda" if torch.cuda.is_available() else "cpu"
            _PANNS_TAGGER = AudioTagging(checkpoint_path=None, device=panns_dev)
        except Exception as e:
            print(f"[audio_events] No pude cargar PANNs: {e}", file=sys.stderr)
            _PANNS_TAGGER = None
    return _PANNS_TAGGER


def _whistle_label_indices(tagger):
    """Índices de las clases tipo silbato en las 527 etiquetas de AudioSet.

    Busca por nombre ('whistle'/'whistling') en panns_inference.config.labels.
    Devuelve lista de ints (puede haber varias: 'Whistle', 'Whistling', etc.).
    """
    labels = None
    # panns_inference expone las labels en su config tras importar.
    try:
        from panns_inference import config as _cfg
        labels = getattr(_cfg, "labels", None)
    except Exception:
        labels = None
    if not labels:
        labels = getattr(tagger, "labels", None)
    if not labels:
        return []
    idx = []
    for i, name in enumerate(labels):
        low = str(name).lower()
        # Silbato del ÁRBITRO: 'Whistle' (402) / 'Whistling' (40). Excluimos
        # 'Train whistle' (330) y 'Steam whistle' (403): son tonos de tren/vapor,
        # no el pitido deportivo, y solo inflarían el score con falsos positivos.
        if (("whistle" in low or "whistling" in low)
                and "train" not in low and "steam" not in low):
            idx.append(i)
    return idx


def detect_whistles(wav, sr, threshold=0.3, win_s=1.0, hop_s=0.5, diag=None):
    """Detecta silbatos del árbitro. Devuelve [{t_start, t_end, score}].

    Ventanea el audio en trozos de ~win_s con salto ~hop_s, corre CNN14 en cada
    ventana, toma la prob máxima de las clases 'Whistle'/'Whistling' y umbraliza.
    Las ventanas contiguas que pasan el umbral se agrupan en intervalos.

    diag: si se pasa un dict, se rellena IN-PLACE con {max_score, p95_score,
    n_windows} — el score MÁXIMO de silbato visto aunque NO pase el umbral, para
    diagnosticar '0 silbatos' sin re-procesar (¿no hubo, o el threshold es alto?).

    Degradación con gracia: si falta panns_inference (o no carga), avisa y
    devuelve [] — el rally se delimitará con otra heurística aguas arriba.
    """
    if wav is None or len(wav) == 0:
        return []
    tagger = _get_panns_tagger()
    if tagger is None:
        print(
            "[audio_events] panns_inference no disponible; "
            "sin detección de silbatos (devuelvo []).",
            file=sys.stderr,
        )
        return []

    widx = _whistle_label_indices(tagger)
    if not widx:
        print("[audio_events] No encontré clase 'Whistle' en las labels.",
              file=sys.stderr)
        return []

    scores = _whistle_scores(wav, sr, tagger, widx, win_s, hop_s)
    win = max(1, int(round(win_s * sr)))
    hits = [(t0, t0 + win / sr, sc) for (t0, sc) in scores if sc >= threshold]

    if diag is not None and scores:               # diagnóstico del '0 silbatos'
        arr = np.asarray([sc for _, sc in scores])
        diag["max_score"] = round(float(arr.max()), 4)
        diag["p95_score"] = round(float(np.percentile(arr, 95)), 4)
        diag["n_windows"] = len(arr)
        diag["threshold"] = threshold

    return _merge_intervals(hits)


def _whistle_scores(wav, sr, tagger, widx, win_s=1.0, hop_s=0.5):
    """Corre PANNs por ventanas y devuelve [(t_start, score_whistle)] de TODAS las
    ventanas (sin umbral). Aislado para poder iterar thresholds SIN re-correr CNN14."""
    win = max(1, int(round(win_s * sr)))
    hop = max(1, int(round(hop_s * sr)))
    out = []
    for start in range(0, max(1, len(wav) - win + 1), hop):
        chunk = wav[start:start + win]
        if len(chunk) < win:
            chunk = np.pad(chunk, (0, win - len(chunk)))
        try:
            clipwise, _ = tagger.inference(chunk[None, :].astype(np.float32))
        except Exception as e:
            print(f"[audio_events] inferencia PANNs falló: {e}", file=sys.stderr)
            break
        probs = np.asarray(clipwise)[0]
        out.append((start / sr, float(max(probs[i] for i in widx))))
    return out


def detect_whistles_tone(wav, sr, fmin=1800.0, fmax=4500.0, n_fft=2048,
                         hop_length=512, z_thresh=3.0, flatness_max=0.30,
                         min_dur_s=0.20, freq_std_max=180.0, auto_band=True,
                         auto_band_hz=300.0, auto_band_min_n=4, diag=None):
    """Detecta silbatos por TONO (DSP, sin red) — plan B cuando PANNs/AudioSet no
    reconoce el silbato deportivo (medido: max_score 0.11 sobre footage real con
    silbatos confirmados). Un silbato de árbitro es un tono SOSTENIDO, AGUDO (~2-4kHz)
    y TONAL. Lógica: energía en la banda [fmin,fmax] z-scoreada EN EL TIEMPO (robusto
    al ruido de fondo de gimnasio) + baja planitud espectral (tonal, no banda ancha
    como un golpe) + sostenido >= min_dur_s. Devuelve [{t_start, t_end, score}].

    diag: si es dict, se rellena con max_z y el perfil — para calibrar sin re-bajar.
    """
    if wav is None or len(wav) == 0 or not _HAS_LIBROSA:
        if not _HAS_LIBROSA:
            print("[audio_events] librosa no disponible; sin detector de tono.",
                  file=sys.stderr)
        return []
    S = np.abs(librosa.stft(wav, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any():
        return []
    band_e = S[band].sum(axis=0)
    flat = librosa.feature.spectral_flatness(S=S)[0]
    # baseline ROBUSTO (mediana/MAD): un silbato es un OUTLIER alto y sostenido; con
    # media/std el propio silbato inflaba el baseline y se diluía (medido). La mediana
    # captura el ruido de fondo y el silbato destaca, sin importar su duración relativa.
    mu = np.median(band_e)
    mad = np.median(np.abs(band_e - mu)) + 1e-9
    z = (band_e - mu) / (1.4826 * mad)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop_length)
    is_w = (z >= z_thresh) & (flat <= flatness_max)
    min_frames = max(1, int(round(min_dur_s * sr / hop_length)))
    # frecuencia del pico espectral DENTRO de la banda, por frame (para estabilidad).
    band_idx = np.where(band)[0]
    band_freqs = freqs[band_idx]
    peak_freq = band_freqs[np.argmax(S[band_idx], axis=0)]

    # agrupar runs contiguos de frames-silbato que duren >= min_frames Y cuya FRECUENCIA
    # pico sea ESTABLE (un silbato no se desliza; el chirrido de zapatilla sí).
    out = []
    i, n = 0, len(is_w)
    while i < n:
        if is_w[i]:
            j = i
            while j < n and is_w[j]:
                j += 1
            if j - i >= min_frames:
                f_std = float(peak_freq[i:j].std())
                if f_std <= freq_std_max:          # estable → silbato; inestable → chirrido
                    out.append({"t_start": float(times[i]),
                                "t_end": float(times[min(j, n - 1)]),
                                "score": round(float(z[i:j].max()), 3),
                                "freq_hz": round(float(np.median(peak_freq[i:j])), 0),
                                "freq_std": round(f_std, 1)})
            i = j
        else:
            i += 1

    n_pre = len(out)
    # Post-filtro de CONSISTENCIA (auto-banda): el silbato del árbitro forma un cluster
    # de frecuencia estrecho; otros tonos sostenidos (voces agudas ~2kHz, pitidos, algún
    # chirrido estable) caen lejos. Cuando hay suficientes candidatos, auto-calibramos al
    # cluster dominante (centro = mediana ponderada por estabilidad) y descartamos los
    # outliers de frecuencia. Medido en footage real: 12 candidatos → 8 silbatos
    # consistentes a ~3.5kHz, sin tocar parametros a mano.
    band_center = None
    if auto_band and len(out) >= auto_band_min_n:
        fr = np.array([o["freq_hz"] for o in out])
        fstd = np.array([o["freq_std"] for o in out])
        # centro = cluster MÁS DENSO (moda), NO la media: con distribución bimodal
        # (voces agudas ~2kHz + silbato ~4kHz) la media ponderada cae en el valle
        # vacío entre clusters y descarta TODO (medido en footage real: media 3178Hz
        # → 0 silbatos, cuando el silbato estaba nítido a ~4.1kHz). Mean-shift de un
        # paso: sembramos en el candidato con más vecinos en ±auto_band_hz y refinamos
        # el centro con la media ponderada por estabilidad DENTRO de ese cluster.
        neigh = np.array([int(np.sum(np.abs(fr - f) <= auto_band_hz)) for f in fr])
        seed = fr[int(np.argmax(neigh))]
        in_clust = np.abs(fr - seed) <= auto_band_hz
        band_center = float(np.average(fr[in_clust],
                                       weights=1.0 / (fstd[in_clust] + 10.0)))
        out = [o for o in out if abs(o["freq_hz"] - band_center) <= auto_band_hz]

    if diag is not None:
        diag["max_z"] = round(float(z.max()), 2)
        diag["min_flatness"] = round(float(flat.min()), 4)
        diag["n_pre_autoband"] = n_pre
        diag["n_tone"] = len(out)
        diag["auto_band_center"] = None if band_center is None else round(band_center, 0)
        top = np.argsort(band_e)[-5:][::-1]
        diag["top_band_t"] = [round(float(times[k]), 1) for k in top]
        diag["top_band_z"] = [round(float(z[k]), 2) for k in top]
        diag["top_band_flat"] = [round(float(flat[k]), 3) for k in top]
    return out


def diagnose_audio(wav, sr, fps=None):
    """Diagnóstico EXHAUSTIVO en UNA pasada de PANNs: para silbatos, cuántos saldrían
    a varios thresholds + perfil de score; para golpes, cuántos a varios percentiles.
    Sirve para decidir, con footage real, si '0 silbatos' es real o un umbral alto, y
    para calibrar los umbrales sin re-procesar. Devuelve un dict."""
    out = {"whistle": {}, "hits": {}}
    tagger = _get_panns_tagger()
    if tagger is not None:
        widx = _whistle_label_indices(tagger)
        scores = _whistle_scores(wav, sr, tagger, widx) if widx else []
        if scores:
            arr = np.asarray([s for _, s in scores])
            out["whistle"] = {
                "n_windows": len(arr),
                "max_score": round(float(arr.max()), 4),
                "p99": round(float(np.percentile(arr, 99)), 4),
                "p95": round(float(np.percentile(arr, 95)), 4),
                "por_threshold": {str(th): int((arr >= th).sum())
                                  for th in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5)},
                "top5_t": [round(scores[i][0], 1)
                           for i in np.argsort(arr)[-5:][::-1]],
            }
    if _HAS_LIBROSA:
        env = librosa.onset.onset_strength(y=wav, sr=sr)
        of = librosa.onset.onset_detect(y=wav, sr=sr, onset_envelope=env,
                                        backtrack=True, units="frames")
        st = env[np.clip(of, 0, len(env) - 1)] if len(of) else np.array([])
        out["hits"] = {"n_onsets_total": int(len(of)),
                       "por_percentil": {str(p): int((st >= np.percentile(st, p)).sum())
                                         for p in (80, 85, 88, 92)} if len(st) else {}}
        # Plan B: detector de tono. Reporta el perfil + cuántos silbatos saldrían
        # con varios z_thresh (calibración sin re-bajar).
        tdiag = {}
        tones = detect_whistles_tone(wav, sr, diag=tdiag)
        by_z = {str(zt): len(detect_whistles_tone(wav, sr, z_thresh=zt))
                for zt in (2.0, 2.5, 3.0, 4.0)}
        out["whistle_tone"] = {"n_default": len(tones), "por_z_thresh": by_z,
                               "primeros_t": [round(t["t_start"], 1) for t in tones[:8]],
                               **tdiag}
    return out


def _merge_intervals(hits, max_gap_s=0.6):
    """Agrupa ventanas (t0,t1,score) contiguas/solapadas en intervalos únicos."""
    if not hits:
        return []
    hits = sorted(hits, key=lambda h: h[0])
    out = []
    cur_s, cur_e, cur_sc = hits[0]
    for t0, t1, sc in hits[1:]:
        if t0 <= cur_e + max_gap_s:              # se solapan o casi → fusiona
            cur_e = max(cur_e, t1)
            cur_sc = max(cur_sc, sc)
        else:
            out.append({"t_start": cur_s, "t_end": cur_e, "score": cur_sc})
            cur_s, cur_e, cur_sc = t0, t1, sc
    out.append({"t_start": cur_s, "t_end": cur_e, "score": cur_sc})
    return out


# ─── 3. Golpes al balón vía onsets impulsivos (librosa) ──────────────────
def detect_ball_hits(wav, sr, fps=None, pct_threshold=88.0):
    """Detecta golpes al balón por su ATAQUE impulsivo. [{t, strength, frame}].

    Usa librosa.onset.onset_strength (realza ataques bruscos) + onset_detect con
    backtrack=True (lleva el timestamp al inicio real del ataque). Luego filtra
    por percentil de fuerza para quedarse con los golpes fuertes (saque/remate/
    bloqueo) y descartar el murmullo de fondo de la tribuna.

    frame = round(t*fps) si das fps (para cruzar con el detector visual del
    balón frame-a-frame). Degrada con gracia: sin librosa → avisa y devuelve [].
    """
    if wav is None or len(wav) == 0:
        return []
    if not _HAS_LIBROSA:
        print(
            "[audio_events] librosa no disponible; "
            "sin detección de golpes por onset (devuelvo []).",
            file=sys.stderr,
        )
        return []

    try:
        # Envolvente de onset: deriva positiva del espectrograma → picos = ataques.
        env = librosa.onset.onset_strength(y=wav, sr=sr)
        onset_frames = librosa.onset.onset_detect(
            y=wav, sr=sr,
            onset_envelope=env,
            backtrack=True,         # mueve el marcador al arranque del transitorio
            units="frames",
        )
        if len(onset_frames) == 0:
            return []
        times = librosa.frames_to_time(onset_frames, sr=sr)
        # fuerza de cada onset = valor de la envolvente en ese frame
        strengths = env[np.clip(onset_frames, 0, len(env) - 1)]
    except Exception as e:
        print(f"[audio_events] librosa onset falló: {e}", file=sys.stderr)
        return []

    if len(strengths) == 0:
        return []

    # Filtro por percentil: solo golpes "fuertes" (impulsivos de verdad).
    thr = float(np.percentile(strengths, pct_threshold))
    out = []
    for t, s in zip(times, strengths):
        if float(s) < thr:
            continue
        frame = int(round(float(t) * fps)) if fps else None
        out.append({"t": float(t), "strength": float(s), "frame": frame})
    return out


# ─── 4. Orquestador ──────────────────────────────────────────────────────
def analyze(video_path, fps=None, want_whistles=True, want_hits=True,
            whistle_method="tone"):
    """Orquesta extracción + ambos detectores. {whistles, hits, fps}.

    Cachea el waveform extraído (un solo ffmpeg para los dos detectores). Cada
    etapa degrada con gracia por separado: si una falla, la otra sigue y el
    campo que no se pudo calcular queda en lista vacía.

    whistle_method: 'tone' (default, DSP por banda — MEDIDO: detecta el silbato
    deportivo que PANNs/AudioSet NO reconoce, max_score 0.11 sobre footage real),
    'panns' (CNN14/AudioSet, util para silbatos tipo AudioSet) o 'both' (union).
    """
    result = {"whistles": [], "hits": [], "fps": fps}

    wav, sr = None, PANNS_SR
    try:
        wav, sr = extract_audio(video_path, sr=PANNS_SR)
    except Exception as e:
        print(f"[audio_events] No pude extraer audio: {e}", file=sys.stderr)
        return result   # sin audio no hay nada que detectar

    if want_whistles:
        try:
            wh = []
            if whistle_method in ("tone", "both"):
                wh += detect_whistles_tone(wav, sr)
            if whistle_method in ("panns", "both"):
                wh += detect_whistles(wav, sr)
            result["whistles"] = sorted(wh, key=lambda w: w["t_start"])
        except Exception as e:
            print(f"[audio_events] deteccion de silbato falló: {e}", file=sys.stderr)

    if want_hits:
        try:
            result["hits"] = detect_ball_hits(wav, sr, fps=fps)
        except Exception as e:
            print(f"[audio_events] detect_ball_hits falló: {e}", file=sys.stderr)

    return result


# ─── 5. Rallies desde pares de silbatos ──────────────────────────────────
def rallies_from_whistles(whistles, max_rally_s=120.0):
    """Convierte silbatos en intervalos de rally [{start_t, end_t}].

    Heurística simple: en voleibol el árbitro silba para AUTORIZAR el saque
    (inicio del rally) y vuelve a silbar para señalar el punto (fin). Tomamos
    los silbatos ordenados y emparejamos impar→inicio, par→fin. Si un par queda
    demasiado largo (> max_rally_s) probablemente perdimos un silbato: cerramos
    el rally al inicio del siguiente para no inventar intervalos absurdos.
    """
    if not whistles:
        return []
    # Un instante por silbato: el centro del intervalo detectado.
    ts = sorted((w["t_start"] + w["t_end"]) / 2.0 for w in whistles)

    rallies = []
    i = 0
    while i < len(ts):
        start = ts[i]
        if i + 1 < len(ts):
            end = ts[i + 1]
            if end - start > max_rally_s:        # par sospechosamente largo
                end = start + max_rally_s
                i += 1                            # consumimos solo el de inicio
            else:
                i += 2                            # consumimos el par inicio+fin
        else:
            end = start + max_rally_s             # silbato suelto al final
            i += 1
        rallies.append({"start_t": float(start), "end_t": float(end)})
    return rallies


# ─── 6. Clasificación de eventos por audio (sin ASR) ─────────────────────
def classify_events(hits, rallies=None, strong_pct=85.0, very_strong_pct=93.0,
                    serve_window_s=2.5):
    """Clasifica los golpes (detect_ball_hits) en tipos de evento por INTENSIDAD +
    posición en el rally. Heurístico ACÚSTICO que complementa la visión (event_labels
    clasifica por geometría/seq; el audio aporta la FUERZA del impacto, que la visión
    no mide). NO transcribe voz — funciona aunque las voces no sean audibles.

      - SAQUE:  golpe que inicia un rally (a <= serve_window_s del silbato de inicio).
      - REMATE: golpe muy fuerte (impacto seco), fuera del inicio.
      - TOQUE:  golpe suave/medio (recepción, colocada, defensa).

    Devuelve [{t, strength, tipo, conf}]. Sin `rallies` no distingue el saque (sólo
    intensidad). La confianza es deliberadamente modesta: es una señal, no un veredicto.
    """
    if not hits:
        return []
    st = np.array([h["strength"] for h in hits])
    strong = float(np.percentile(st, strong_pct))
    very = float(np.percentile(st, very_strong_pct))
    starts = sorted(r["start_t"] for r in (rallies or []))

    out = []
    for h in hits:
        t, s = h["t"], h["strength"]
        is_serve = any(0.0 <= t - rs <= serve_window_s for rs in starts)
        if is_serve and s >= strong:
            tipo, conf = "saque", "media"
        elif s >= very:
            tipo, conf = "remate", "media"
        elif s >= strong:
            tipo, conf = "remate/ataque", "baja"
        else:
            tipo, conf = "toque", "baja"
        out.append({"t": round(float(t), 2), "strength": round(float(s), 2),
                    "tipo": tipo, "conf": conf})
    return out


# ─── Smoke test standalone ───────────────────────────────────────────────
if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    import argparse

    ap = argparse.ArgumentParser(
        description="CLARA audio_events — silbatos (PANNs) + golpes (librosa)."
    )
    ap.add_argument("video", help="ruta al video del partido")
    ap.add_argument("--fps", type=float, default=None,
                    help="fps del video para mapear golpes a frame")
    ap.add_argument("--no-whistles", action="store_true")
    ap.add_argument("--no-hits", action="store_true")
    args = ap.parse_args()

    print(f"audio_events v{VERSION}  "
          f"(PANNs={_HAS_PANNS}, librosa={_HAS_LIBROSA}, ffmpeg={_have_ffmpeg()})")

    res = analyze(
        args.video,
        fps=args.fps,
        want_whistles=not args.no_whistles,
        want_hits=not args.no_hits,
    )

    wh = res["whistles"]
    print(f"\nSilbatos detectados: {len(wh)}")
    for w in wh[:5]:
        print(f"  [{w['t_start']:.2f}s → {w['t_end']:.2f}s]  score={w['score']:.3f}")

    rallies = rallies_from_whistles(wh)
    print(f"Rallies (de silbatos): {len(rallies)}")
    for r in rallies[:5]:
        print(f"  rally {r['start_t']:.2f}s → {r['end_t']:.2f}s")

    hits = res["hits"]
    print(f"\nGolpes al balón detectados: {len(hits)}")
    for h in hits[:8]:
        fr = h["frame"] if h["frame"] is not None else "-"
        print(f"  t={h['t']:.3f}s  strength={h['strength']:.2f}  frame={fr}")
