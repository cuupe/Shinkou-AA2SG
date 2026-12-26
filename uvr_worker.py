import argparse
import json
from pathlib import Path
import sys


def separate(source: Path, scratch: Path, output: Path, device: str, progress: bool = False) -> None:
    import numpy as np
    import soundfile as sf

    uvr = Path.cwd() / "tools" / "uvr5"
    model_path = uvr / "uvr5_weights" / "HP2_all_vocals.pth"
    if not model_path.is_file():
        raise FileNotFoundError(f"GPT-SoVITS UVR5 HP2 model not found: {model_path}")
    sys.path.insert(0, str(uvr))
    from vr import AudioPre

    model = AudioPre(agg=10, model_path=str(model_path), device=device, is_half=False)
    chunk = scratch / "chunk.wav"
    stem = scratch / "vocal_chunk.wav_10.wav"
    rate = 44_100
    context = rate * 2
    fade_frames = rate // 20
    fade = np.linspace(0, 1, fade_frames, dtype=np.float32)[:, None]
    tail = None
    with sf.SoundFile(source) as original:
        if original.samplerate != rate or original.channels != 2 or not original.frames:
            raise ValueError("UVR5 requires nonempty stereo audio at 44.1 kHz.")
        block_frames = 60 * rate
        total = (original.frames + block_frames - 1) // block_frames
        with sf.SoundFile(output, "w", rate, 2, subtype="FLOAT", format="RF64") as vocals:
            for start in range(0, original.frames, block_frames):
                if progress:
                    detail = {"event": "uvr_block", "done": start // block_frames, "total": total}
                    print(f"[voiceprep-detail] {json.dumps(detail)}", file=sys.stderr, flush=True)
                end = min(original.frames, start + block_frames)
                read_start = max(0, start - context)
                original.seek(read_start)
                block = original.read(end + context - read_start, dtype="float32", always_2d=True)
                if end + context >= original.frames:
                    block = np.pad(block, ((0, 4096), (0, 0)))
                sf.write(chunk, block, rate, subtype="FLOAT")
                model._path_audio_(str(chunk), vocal_root=str(scratch), format="wav")
                separated, stem_rate = sf.read(stem, dtype="float32", always_2d=True)
                stem.unlink()
                first, stop = start - read_start, end - read_start
                next_fade = min(fade_frames, original.frames - end)
                if stem_rate != rate or separated.shape[1] != 2 or len(separated) < stop + next_fade:
                    raise RuntimeError("UVR5 returned an unexpected sample rate, channel count, or duration.")
                if tail is not None:
                    weights = fade[:len(tail)]
                    overlap = separated[first:first + len(tail)]
                    overlap[:] = tail * (1 - weights) + overlap * weights
                vocals.write(separated[first:stop])
                tail = separated[stop:stop + next_fade].copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the bundled GPT-SoVITS UVR5 model.")
    parser.add_argument("source", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("--progress", action="store_true")
    separate(**vars(parser.parse_args()))
