import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
import time
import unicodedata
from urllib.parse import urlsplit


ANALYSIS_RATE = 16_000
MIN_CLIP = 1.0
MAX_CLIP = 9.8
MAX_ASR_WINDOW = 30.0
MIN_ASR_WINDOW = 0.3
SENTENCE_PAUSE = 0.65
EDGE_PADDING = 0.08
MAX_TAIL_PADDING = 0.30
QUIET_WINDOW = 0.04
MODEL_ID = "pyannote/speaker-diarization-community-1"
LOCAL_DIARIZATION = Path(__file__).resolve().parent / "models" / "speaker-diarization-community-1"
DIARIZATION_FILES = (Path("config.yaml"), Path("embedding", "pytorch_model.bin"),
                     Path("segmentation", "pytorch_model.bin"), Path("plda", "xvec_transform.npz"),
                     Path("plda", "plda.npz"))
GPT_LANGUAGES = {"zh", "ja", "en", "ko", "yue"}
URL_SCHEMES = {"http", "https", "rtmp", "rtmps", "rtsp", "rtsps"}
_CUDA_DLLS = []


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class Phrase:
    start: float
    end: float
    text: str
    confidence: float | None


class ModelAccessError(RuntimeError):
    pass


def resolve_diarization_model(model: str = MODEL_ID) -> str:
    if model == MODEL_ID:
        for name in DIARIZATION_FILES:
            path = LOCAL_DIARIZATION / name
            if not path.is_file() or path.stat().st_size == 0:
                break
        else:
            return str(LOCAL_DIARIZATION)
    return model


def load_hub_asset(loader, *args, **kwargs):
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    try:
        return loader(*args, token=os.getenv("HF_TOKEN"), **kwargs)
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if isinstance(exc, GatedRepoError) or status in (401, 403):
            raise ModelAccessError(
                "Hugging Face denied access to the diarization model. Accept its conditions and run `hf auth login` "
                "with a read token from the approved account, or point to a local model directory."
            ) from exc
        raise


def check_diarization_access(model: str) -> None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    path = Path(model)
    if path.is_file():
        return
    if path.is_dir():
        if not (path / "config.yaml").is_file():
            raise FileNotFoundError(f"No config.yaml in the diarization model directory: {path}")
        return
    if path.is_absolute() or model.startswith(".") or "\\" in model:
        raise FileNotFoundError(f"The local diarization model does not exist: {path}")
    try:
        load_hub_asset(hf_hub_download, model, "config.yaml", local_files_only=True)
    except LocalEntryNotFoundError:
        load_hub_asset(hf_hub_download, model, "config.yaml", etag_timeout=5)


def check_compute_device(device: str) -> None:
    if device != "cuda":
        return

    import torch

    if torch.version.cuda is None:
        raise RuntimeError("The project has CPU-only PyTorch. Select CPU in the WebUI, or install compatible "
                           "CUDA-enabled PyTorch and torchaudio in this project's environment.")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch has CUDA support but could not access an NVIDIA GPU. Check the driver or select CPU.")

    if sys.platform == "win32" and not _CUDA_DLLS:
        from ctypes import WinDLL

        dll_dir = Path(torch.__file__).parent / "lib"
        loaded = []
        for name in ("cublasLt64_12.dll", "cublas64_12.dll", "cudnn64_9.dll"):
            bundled = dll_dir / name
            try:
                loaded.append(WinDLL(str(bundled) if bundled.is_file() else name))
            except OSError as exc:
                raise RuntimeError(f"CUDA library {name} could not be loaded for Whisper. "
                                   "Use the CUDA installer or select CPU.") from exc
        _CUDA_DLLS.extend(loaded)

    import ctranslate2

    try:
        compute_types = ctranslate2.get_supported_compute_types("cuda")
    except RuntimeError as exc:
        raise RuntimeError(f"Whisper's CUDA runtime could not initialize. Check CUDA/cuDNN or select CPU: {exc}") from exc
    if "float16" not in compute_types:
        raise RuntimeError("Whisper could not use float16 on this GPU. Select CPU.")


def progress_detail(enabled: bool, event: str, **values) -> None:
    if enabled:
        print(f"[voiceprep-detail] {json.dumps({'event': event, **values})}", file=sys.stderr, flush=True)


class DiarizationProgress:
    def __init__(self, sample: int = 0, samples: int = 0):
        self.sample = sample
        self.samples = samples
        self.started = self.last_update = self.last_report = time.monotonic()
        self.phase = "preparing"
        self.done = self.total = None
        self.phase_started = self.started
        self.stop = Event()
        self.lock = Lock()
        self.thread = Thread(target=self.heartbeat, daemon=True)

    def __enter__(self):
        self.emit(self.started)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def emit(self, now: float, **extra) -> None:
        progress_detail(True, "diarization_detail", phase=self.phase, done=self.done, total=self.total,
                        elapsed=now - self.started, phase_elapsed=now - self.phase_started,
                        idle=now - self.last_update, sample=self.sample, samples=self.samples, **extra)

    def heartbeat(self) -> None:
        previous_cpu = time.process_time()
        previous_time = self.started
        while not self.stop.wait(10):
            with self.lock:
                now, cpu = time.monotonic(), time.process_time()
                self.emit(now, cpu=cpu - previous_cpu, interval=now - previous_time)
                previous_cpu, previous_time = cpu, now

    def __call__(self, step, _artifact, *, total=None, completed=None, **_):
        if total is not None and completed is not None:
            phase = step
            total = max(0, int(total))
            completed = max(0, min(int(completed), total))
        else:
            phase = {"segmentation": "counting", "speaker_counting": "embedding_setup",
                     "embeddings": "clustering", "discrete_diarization": "finalizing"}.get(step)
            completed = total = None
        if not phase:
            return
        with self.lock:
            now = time.monotonic()
            changed = phase != self.phase
            advanced = (completed, total) != (self.done, self.total)
            if changed:
                self.phase_started = now
            self.phase, self.done, self.total = phase, completed, total
            if changed or advanced:
                self.last_update = now
            if changed or (advanced and (completed == total or now - self.last_report >= 2)):
                self.emit(now)
                self.last_report = now


def source_path(source: str) -> tuple[str, str | None]:
    if "://" in source:
        url = urlsplit(source)
        if url.scheme not in URL_SCHEMES or not url.hostname:
            raise ValueError("Unsupported media URL; supply a direct HTTP(S), RTMP(S), or RTSP(S) stream.")
        return source, url.scheme
    path = Path(source).resolve()
    if not path.is_file():
        raise ValueError(f"Media file does not exist: {path}")
    return str(path), None


def extract_audio(ffmpeg: str, source: str, output: Path, duration: float | None = None,
                  track: int = 0, audio_format: tuple[int, int] | None = None) -> None:
    source, scheme = source_path(source)
    if scheme in {"rtmp", "rtmps", "rtsp", "rtsps"} and duration is None:
        raise ValueError("Set --duration when capturing an RTMP or RTSP stream.")
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-xerror"]
    if scheme:
        cmd += ["-protocol_whitelist", "http,https,httpproxy,tcp,tls,crypto,rtp,udp,rtmp,rtmps",
                "-rw_timeout", "15000000"]
        if scheme in {"rtsp", "rtsps"}:
            cmd += ["-rtsp_transport", "tcp", "-timeout", "15000000"]
    else:
        cmd += ["-protocol_whitelist", "file"]
    cmd += ["-i", source, "-map", f"0:a:{track}", "-map_metadata", "-1"]
    if duration is not None:
        cmd += ["-t", str(duration)]
    if audio_format:
        rate, channels = audio_format
        cmd += ["-ac", str(channels), "-ar", str(rate)]
    cmd += ["-c:a", "pcm_f32le", "-rf64", "auto", str(output)]
    try:
        result = subprocess.run(cmd, stderr=subprocess.PIPE,
                                timeout=duration + 60 if scheme and duration is not None else None)
    except subprocess.TimeoutExpired:
        raise RuntimeError("Timed out while capturing the stream.") from None
    if result.returncode:
        detail = ("Check the stream URL, network and audio-track index." if scheme else
                  result.stderr.decode("utf-8", errors="replace").strip())
        raise RuntimeError(f"FFmpeg could not extract audio: {detail}")


def exclusive_turns(turns: list[Turn], duration: float) -> list[Turn]:
    events: dict[float, Counter[str]] = defaultdict(Counter)
    for turn in turns:
        start, end = max(0.0, turn.start), min(turn.end, duration)
        if start < end:
            events[start][turn.speaker] += 1
            events[end][turn.speaker] -= 1
    active: Counter[str] = Counter()
    clean: list[Turn] = []
    previous = 0.0
    for time, changes in sorted(events.items()):
        if len(active) == 1 and previous < time:
            speaker = next(iter(active))
            if clean and clean[-1].speaker == speaker and clean[-1].end == previous:
                clean[-1] = Turn(clean[-1].start, time, speaker)
            else:
                clean.append(Turn(previous, time, speaker))
        active.update(changes)
        for speaker in changes:
            if active[speaker] == 0:
                del active[speaker]
        previous = time
    return clean


def split_turn(turn, audio, *, max_duration=MAX_CLIP, min_duration=MIN_CLIP):
    import numpy as np

    if turn.end - turn.start < min_duration:
        return
    start = turn.start
    while turn.end - start > max_duration:
        parts = math.ceil((turn.end - start) / max_duration)
        target = start + (turn.end - start) / parts
        lower = max(start + min_duration, turn.end - (parts - 1) * max_duration, target - 0.45)
        upper = min(start + max_duration, turn.end - min_duration, target + 0.45)
        candidates = np.linspace(lower, upper, 31)

        def energy(time):
            center = round(time * ANALYSIS_RATE)
            window = audio[center - 320:center + 320]
            return float(np.mean(window ** 2))

        end = float(min(candidates, key=energy))
        yield Turn(start, end, turn.speaker)
        start = end
    yield Turn(start, turn.end, turn.speaker)


def extend_turn_tails(clean: list[Turn], turns: list[Turn], duration: float) -> list[Turn]:
    occupied: list[tuple[float, float]] = []
    for turn in sorted(turns, key=lambda item: item.start):
        start, end = max(0.0, turn.start), min(duration, turn.end)
        if start >= end:
            continue
        if occupied and start <= occupied[-1][1]:
            begin, previous_end = occupied[-1]
            occupied[-1] = (begin, max(previous_end, end))
        else:
            occupied.append((start, end))

    # Only extend into unoccupied audio, never into a different or overlapping speaker.
    safe_ends = {}
    for i, (_, end) in enumerate(occupied):
        limit = (end + occupied[i + 1][0]) / 2 if i + 1 < len(occupied) else duration
        safe_ends[end] = min(end + MAX_TAIL_PADDING, limit)
    return [Turn(turn.start, safe_ends.get(turn.end, turn.end), turn.speaker) for turn in clean]


def sentence_boundary(text: str, next_text: str) -> bool:
    ending = text.rstrip().rstrip("\"'”’」』】）》)]»")
    if ending.endswith(("。", "！", "？", "!", "?", "…", "．")):
        return True
    if not ending.endswith("."):
        return False
    if re.search(r"\b(?:[A-Za-z]|Mr|Mrs|Ms|Dr|Prof|St|vs)\.$", ending, re.IGNORECASE):
        return False
    return not (ending[-2:-1].isdigit() and next_text[:1].isdigit())


def tail_boundary(audio, end: float, limit: float) -> float:
    import numpy as np

    earliest = min(limit, end + EDGE_PADDING)
    latest = min(limit, end + MAX_TAIL_PADDING)
    if latest <= earliest:
        return earliest
    half = round(QUIET_WINDOW * ANALYSIS_RATE / 2)
    ref = audio[max(0, round((end - 0.2) * ANALYSIS_RATE)):round(end * ANALYSIS_RATE)]
    ref_rms = float(np.sqrt(np.mean(ref ** 2))) if len(ref) else 0.0
    threshold = max(0.001, ref_rms * 0.15)
    for candidate in np.arange(earliest, latest, 0.01):
        frame = round(candidate * ANALYSIS_RATE)
        span = audio[max(0, frame - half):frame + half]
        if len(span) and np.sqrt(np.mean(span ** 2)) <= threshold:
            return float(candidate)
    return latest


def sentence_phrases(segments, audio) -> list[Phrase]:
    duration = len(audio) / ANALYSIS_RATE
    tokens: list[Phrase] = []
    for segment in segments:
        confidence = segment.avg_logprob if math.isfinite(segment.avg_logprob) else None
        words = ([(word.start, word.end, word.word) for word in segment.words]
                 if segment.words else [(segment.start, segment.end, segment.text)])
        for start, end, text in words:
            start, end = max(0.0, start), min(duration, end)
            if text.strip() and start <= end:
                tokens.append(Phrase(start, end, text, confidence))
    groups: list[list[Phrase]] = []
    for i, token in enumerate(tokens):
        if not groups:
            groups.append([token])
        elif (any(char.isalnum() for char in token.text) and (
              token.start - tokens[i - 1].end >= SENTENCE_PAUSE
              or sentence_boundary(tokens[i - 1].text, token.text.lstrip()))
              and token.start >= max(word.end for word in groups[-1])):
            groups.append([token])
        else:
            groups[-1].append(token)

    phrases = []
    for group in groups:
        text = " ".join("".join(token.text for token in group).split())
        start, end = group[0].start, max(token.end for token in group)
        if end > start and any(char.isalnum() for char in text):
            confidence = min((token.confidence for token in group if token.confidence is not None), default=None)
            phrases.append(Phrase(start, end, text, confidence))

    padded = []
    for i, phrase in enumerate(phrases):
        left = (phrases[i - 1].end + phrase.start) / 2 if i else 0.0
        right = (phrase.end + phrases[i + 1].start) / 2 if i + 1 < len(phrases) else duration
        start = max(left, phrase.start - EDGE_PADDING)
        end = tail_boundary(audio, phrase.end, right)
        if end > start:
            padded.append(Phrase(start, end, phrase.text, phrase.confidence))
    return padded


def windows_length(value: str) -> int:
    return len(value.encode("utf-16-le")) // 2


def clip_filename(text: str, index: int, *, max_units: int = 240) -> str:
    stem = unicodedata.normalize("NFC", text)
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem)
    stem = " ".join(stem.split()).strip(" ._。！？…　")
    stem = stem or "未识别语句"
    if re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?", stem, re.IGNORECASE):
        stem = "_" + stem
    suffix = f"__{index:06d}.wav"
    budget = max_units - len(suffix)
    if budget < 2:
        raise ValueError("Output directory is too deep for Windows audio filenames; choose a shorter path.")
    if windows_length(stem) > budget:
        stem = stem.encode("utf-16-le")[:(budget - 1) * 2].decode("utf-16-le", errors="ignore").rstrip(" .") + "…"
    return stem + suffix


class Diarizer:
    def __init__(self, model: str, device: str):
        import torch
        from pyannote.audio import Pipeline
        from pyannote.audio.telemetry import set_telemetry_metrics

        set_telemetry_metrics(False)
        self.torch = torch
        self.pipeline = load_hub_asset(Pipeline.from_pretrained, model)
        if self.pipeline is None:
            raise RuntimeError("Could not load pyannote. Check the model path or Hugging Face access and HF_TOKEN.")
        self.pipeline.to(torch.device(device))

    def __call__(self, audio, speakers: int | None = None, hook=None):
        options = {"num_speakers": speakers} if speakers else {}
        if hook is not None:
            options["hook"] = hook
        output = self.pipeline({"waveform": self.torch.from_numpy(audio[None, :]),
                                "sample_rate": ANALYSIS_RATE}, **options)
        annotation = output.speaker_diarization
        turns = [Turn(segment.start, segment.end, label)
                 for segment, _, label in annotation.itertracks(yield_label=True)]
        labels = annotation.labels()
        if output.speaker_embeddings is None:
            if labels:
                raise RuntimeError("The diarization model did not return speaker embeddings.")
            return turns, {}
        return turns, dict(zip(labels, output.speaker_embeddings, strict=True))


def match_role(embedding, profiles, threshold: float, margin: float):
    import numpy as np

    def cosine(a, b):
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / norm) if norm else float("nan")

    scores = [(cosine(embedding, profile), role) for role, profile in profiles.items()]
    scores = sorted((item for item in scores if math.isfinite(item[0])), reverse=True)
    if not scores:
        return None, None
    score, role = scores[0]
    if score < threshold or (len(scores) > 1 and score - scores[1][0] <= margin):
        return None, score
    return role, score


def separate(args, original: Path, scratch: Path, output: Path) -> None:
    root = args.gpt_root.resolve()
    python = args.gpt_python.resolve() if args.gpt_python else root / "runtime" / "python.exe"
    worker = Path(__file__).with_name("uvr_worker.py").resolve()
    uvr_input = scratch / "uvr-input.wav"
    extract_audio(args.ffmpeg, str(original), uvr_input, audio_format=(44_100, 2))
    cmd = [str(python), str(worker), str(uvr_input), str(scratch), str(output), args.device]
    if args.progress:
        cmd += ["--progress"]
    subprocess.run(cmd, cwd=root, check=True)


def prepare(args, source: str, destination: Path, staging: Path, scratch: Path) -> None:
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel

    original = staging / "source.wav"
    print("[voiceprep] Extracting audio", file=sys.stderr)
    progress_detail(args.progress, "extract", track=args.audio_track + 1, limit=args.duration)
    extract_audio(args.ffmpeg, source, original, args.duration, args.audio_track)
    source_info = sf.info(original)
    progress_detail(args.progress, "extracted", seconds=source_info.duration, rate=source_info.samplerate,
                    channels=source_info.channels)
    master = original
    if args.remove_background:
        print("[voiceprep] Separating background with UVR5", file=sys.stderr)
        progress_detail(args.progress, "uvr_load", device=args.device)
        master = staging / "vocals.wav"
        separate(args, original, scratch, master)
    analysis = scratch / "analysis.wav"
    extract_audio(args.ffmpeg, str(master), analysis, audio_format=(ANALYSIS_RATE, 1))
    audio, _ = sf.read(analysis, dtype="float32")
    if not len(audio):
        raise ValueError("The selected audio track is empty.")

    print("[voiceprep] Detecting speakers and matching role samples", file=sys.stderr)
    progress_detail(args.progress, "diarizer_load", device=args.device)
    diarizer = Diarizer(args.diarization_model, args.device)
    progress_detail(args.progress, "diarizer_run", seconds=len(audio) / ANALYSIS_RATE)
    if args.progress:
        with DiarizationProgress() as tracker:
            turns, embeddings = diarizer(audio, args.speakers, hook=tracker)
    else:
        turns, embeddings = diarizer(audio, args.speakers)
    with sf.SoundFile(master) as wave:
        duration = wave.frames / wave.samplerate
    duration = min(duration, len(audio) / ANALYSIS_RATE)
    clean = extend_turn_tails(exclusive_turns(turns, duration), turns, duration)
    windows = [window for turn in clean for window in split_turn(
        turn, audio, max_duration=MAX_ASR_WINDOW, min_duration=MIN_ASR_WINDOW)]
    if not windows:
        raise RuntimeError("No non-overlapping speech long enough to transcribe was detected.")
    sample_count = sum(len(samples) for samples in args.role.values())
    progress_detail(args.progress, "diarized", speakers=len({window.speaker for window in windows}),
                    regions=len(windows), samples=sample_count)

    profiles = {}
    sample_index = 0
    for role, samples in args.role.items():
        vectors = []
        for sample in samples:
            sample_index += 1
            sample_wav = scratch / "role.wav"
            extract_audio(args.ffmpeg, str(sample), sample_wav, audio_format=(ANALYSIS_RATE, 1))
            reference, _ = sf.read(sample_wav, dtype="float32")
            sample_wav.unlink()
            length = len(reference) / ANALYSIS_RATE
            if length < 3:
                raise ValueError(f"Role {role!r}: sample is shorter than three seconds: {sample}")
            if args.progress:
                with DiarizationProgress(sample_index, sample_count) as tracker:
                    sample_turns, sample_embeddings = diarizer(reference, hook=tracker)
            else:
                sample_turns, sample_embeddings = diarizer(reference)
            usable_turns = exclusive_turns(sample_turns, length)
            if len(sample_embeddings) != 1 or sum(t.end - t.start for t in usable_turns) < 3:
                raise ValueError(f"Role {role!r}: need at least three seconds of one detected voice: {sample}")
            vector = next(iter(sample_embeddings.values()))
            norm = np.linalg.norm(vector)
            if not norm or not np.isfinite(norm):
                raise ValueError(f"Role {role!r}: invalid voice embedding: {sample}")
            vectors.append(vector / norm)
        profiles[role] = np.mean(vectors, axis=0)

    del diarizer
    print(f"[voiceprep] Transcribing and exporting {len(windows)} speech regions", file=sys.stderr)
    progress_detail(args.progress, "asr_load", regions=len(windows), device=args.device, language=args.language)
    asr = WhisperModel(args.whisper_model, device=args.device,
                       compute_type="float16" if args.device == "cuda" else "int8")
    export_clips(args, destination, staging, master, audio, windows, embeddings, profiles, asr)


def export_clips(args, destination, staging, master, audio, windows, embeddings, profiles, asr):
    import numpy as np
    import soundfile as sf

    groups = {}
    matches = {}
    rows = []
    labels = defaultdict(list)
    references = {}
    if args.progress:
        progress_detail(True, "asr", done=0, total=len(windows), clips=0)
    with sf.SoundFile(master) as wave:
        for index, window in enumerate(windows, 1):
            times = slice(round(window.start * ANALYSIS_RATE), round(window.end * ANALYSIS_RATE))
            analysis_audio = audio[times]
            segments, info = asr.transcribe(analysis_audio, language=args.language,
                                            condition_on_previous_text=False, word_timestamps=True)
            phrases = sentence_phrases(segments, analysis_audio)
            if not phrases:
                phrases = [Phrase(fallback.start - window.start, fallback.end - window.start, "", None)
                           for fallback in split_turn(window, audio)]
            language = info.language
            for phrase in phrases:
                start = round((window.start + phrase.start) * wave.samplerate)
                end = min(wave.frames, round((window.start + min(phrase.end, window.end - window.start)) * wave.samplerate))
                if end <= start:
                    continue
                if window.speaker not in matches:
                    matches[window.speaker] = match_role(embeddings[window.speaker], profiles,
                                                         args.match_threshold, args.match_margin)
                role, score = matches[window.speaker]
                key = ("role", role) if role is not None else ("cluster", window.speaker)
                speaker = groups.setdefault(key, f"speaker_{len(groups) + 1:03d}")
                text, confidence = phrase.text, phrase.confidence
                parent = Path("speakers") / speaker
                budget = 240
                if os.name == "nt":
                    budget = min(budget, 258 - max(windows_length(str(root / parent)) for root in (staging, destination)))
                path = parent / clip_filename(text, len(rows) + 1, max_units=budget)
                (staging / path).parent.mkdir(parents=True, exist_ok=True)
                wave.seek(start)
                samples = wave.read(end - start, dtype="float32")
                sf.write(staging / path, samples, wave.samplerate, subtype="FLOAT")
                length = (end - start) / wave.samplerate
                saturated = float(np.mean(np.abs(samples) >= 0.999))
                eligible = (bool(text) and length >= MIN_CLIP and language in GPT_LANGUAGES and "|" not in text
                            and saturated < 0.01 and confidence is not None and confidence >= -1.0)
                row = {"audio": path.as_posix(), "speaker": speaker, "cluster": window.speaker,
                       "role": role, "similarity": score, "start": start / wave.samplerate,
                       "end": end / wave.samplerate, "language": language, "text": text,
                       "asr_logprob": confidence, "near_full_scale_fraction": saturated,
                       "gpt_training": eligible}
                rows.append(row)
                if eligible:
                    labels[speaker].append(f"{destination / path}|{speaker}|{language}|{text}\n")
                if 3.05 <= length <= 9.95 and saturated < 0.01:
                    quality = (confidence if confidence is not None else -math.inf, -saturated, -abs(length - 6))
                    refs = references.setdefault(speaker, {})
                    for engine in ("index_tts", "gpt_sovits") if eligible else ("index_tts",):
                        if engine not in refs or quality > refs[engine][0]:
                            refs[engine] = (quality, row)
            if args.progress:
                progress_detail(True, "asr", done=index, total=len(windows), clips=len(rows))

    if not rows:
        raise RuntimeError("No speech clips could be exported from the detected regions.")
    if args.progress:
        print("[voiceprep] Writing manifests", file=sys.stderr, flush=True)
    for speaker, entries in labels.items():
        (staging / "speakers" / speaker / "gpt_sovits.list").write_text("".join(entries), encoding="utf-8")
    profiles_json = []
    for (kind, label), speaker in groups.items():
        entry = {"speaker": speaker, "role": label if kind == "role" else None,
                 "gpt_training_list": f"speakers/{speaker}/gpt_sovits.list" if labels[speaker] else None,
                 "index_tts": None, "gpt_sovits": None}
        for engine, (_, row) in references.get(speaker, {}).items():
            if engine == "index_tts":
                entry[engine] = {"spk_audio_prompt": row["audio"]}
            else:
                entry[engine] = {"ref_audio_path": row["audio"], "prompt_text": row["text"],
                                 "prompt_lang": row["language"]}
        profiles_json.append(entry)
    manifest = {"version": 1, "source_audio": "source.wav", "clip_source": master.name,
                "speakers": profiles_json, "clips": rows}
    (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
                                           encoding="utf-8")
    for entry in profiles_json:
        if entry["gpt_training_list"] is None or entry["gpt_sovits"] is None or entry["index_tts"] is None:
            print(f"[voiceprep] {entry['speaker']} has incomplete TTS assets; see manifest.json.", file=sys.stderr)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Prepare authorized voice recordings for local TTS libraries.")
    parser.add_argument("source", help="Local audio/video file or a direct media URL")
    parser.add_argument("output", type=Path, help="New directory for this run")
    parser.add_argument("--duration", type=float, help="Capture at most this many seconds; set for live streams")
    parser.add_argument("--audio-track", type=int, default=0, help="Zero-based audio track index")
    parser.add_argument("--speakers", type=int, help="Known number of speakers (otherwise infer)")
    parser.add_argument("--role", action="append", default=[], metavar="NAME=FILE",
                        help="Local authorized voice sample; repeat for more samples or roles")
    parser.add_argument("--match-threshold", type=float, default=0.65)
    parser.add_argument("--match-margin", type=float, default=0.08)
    parser.add_argument("--language", help="Whisper language code; omit for automatic detection per clip")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--whisper-model", default="large-v3")
    parser.add_argument("--diarization-model", default=MODEL_ID)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--remove-background", action="store_true", help="Run GPT-SoVITS UVR5 HP2")
    parser.add_argument("--gpt-root", type=Path, default=Path(r"D:\AI\GPT-SoVITS"))
    parser.add_argument("--gpt-python", type=Path, help="Python executable in the GPT-SoVITS environment")
    parser.add_argument("--progress", action="store_true", help="Report completed clip counts to standard error")
    args = parser.parse_args(argv)
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be positive and finite")
    if args.audio_track < 0 or (args.speakers is not None and args.speakers < 1):
        parser.error("--audio-track must be nonnegative and --speakers must be positive")
    if not 0 <= args.match_threshold <= 1 or not 0 <= args.match_margin <= 1:
        parser.error("Role matching threshold and margin must be between zero and one")
    if args.language and not re.fullmatch(r"[a-z]{2,3}", args.language):
        parser.error("--language must be a lowercase Whisper language code")
    roles = defaultdict(list)
    for item in args.role:
        name, _, path = item.partition("=")
        if not name.strip() or not path or not Path(path).is_file():
            parser.error("--role requires NAME=FILE with an existing local sample")
        roles[name.strip()].append(Path(path).resolve())
    args.role = roles
    return args


def clean_workspace(temp: TemporaryDirectory) -> None:
    for attempt in range(3):
        try:
            temp.cleanup()
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) in (32, 33) and attempt < 2:
                time.sleep(0.25 * (attempt + 1))
                continue
            print(f"[voiceprep] Warning: could not clean temporary workspace {temp.name}: {exc}", file=sys.stderr)
            return


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        source_path(args.source)
        output = args.output.resolve()
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        if any(char in str(output) for char in "|\r\n"):
            raise ValueError("Output path contains characters incompatible with GPT-SoVITS lists.")
        if args.device == "cuda":
            progress_detail(args.progress, "device_check", device=args.device)
            check_compute_device(args.device)
        args.diarization_model = resolve_diarization_model(args.diarization_model)
        progress_detail(args.progress, "access")
        check_diarization_access(args.diarization_model)
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(prefix=".voiceprep-", dir=output.parent)
        try:
            scratch = Path(temp.name)
            staging = scratch / "result"
            staging.mkdir()
            prepare(args, args.source, output, staging, scratch)
            staging.rename(output)
        finally:
            clean_workspace(temp)
    except ModelAccessError as exc:
        progress_detail(args.progress, "access_denied")
        print(f"voiceprep: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"voiceprep: {exc}", file=sys.stderr)
        return 1
    print(output / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
