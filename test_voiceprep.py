from contextlib import redirect_stderr
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import io
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import httpx
from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError

from voiceprep import (DIARIZATION_FILES, MODEL_ID, DiarizationProgress, Turn, clip_filename, exclusive_turns,
                       export_clips, extend_turn_tails, extract_audio, main, match_role, resolve_diarization_model,
                       sentence_phrases, split_turn, windows_length)


def timed_segment(*words):
    return SimpleNamespace(words=[SimpleNamespace(word=text, start=start, end=end) for text, start, end in words],
                           avg_logprob=-0.2)


class MediaHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


class VoicePrepTest(unittest.TestCase):
    def test_reports_real_diarization_batches_and_uncounted_clustering(self):
        tracker = DiarizationProgress(1, 2)
        with patch("voiceprep.progress_detail") as report:
            tracker("segmentation", None, total=20, completed=0)
            tracker("segmentation", None, total=20, completed=32)
            tracker("segmentation", object())
            tracker("speaker_counting", object())
            tracker("embeddings", None, total=8, completed=0)
            tracker("embeddings", object(), total=8, completed=8)
            tracker("embeddings", object())
            tracker("discrete_diarization", object())
        states = [record.kwargs for record in report.call_args_list]
        self.assertEqual([(s["phase"], s["done"], s["total"]) for s in states],
                         [("segmentation", 0, 20), ("segmentation", 20, 20), ("counting", None, None),
                          ("embedding_setup", None, None), ("embeddings", 0, 8), ("embeddings", 8, 8),
                          ("clustering", None, None), ("finalizing", None, None)])
        self.assertEqual([states[-1]["sample"], states[-1]["samples"]], [1, 2])

    def test_gated_model_stops_before_media_extraction(self):
        request = httpx.Request("HEAD", "https://huggingface.co/example/model/config.yaml")
        denial = GatedRepoError("Access restricted", response=httpx.Response(401, request=request))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "test.wav"
            source.touch()
            output = root / "jobs" / "out"
            with (patch("voiceprep.LOCAL_DIARIZATION", root / "not-installed"),
                  patch("huggingface_hub.hf_hub_download", side_effect=[LocalEntryNotFoundError("Not cached"), denial]),
                  patch("voiceprep.extract_audio") as extract, redirect_stderr(io.StringIO()) as errors):
                self.assertEqual(main([str(source), str(output), "--progress"]), 1)
            extract.assert_not_called()
            self.assertIn('"event": "access_denied"', errors.getvalue())
            self.assertIn("hf auth login", errors.getvalue())
            self.assertFalse(output.parent.exists())

    def test_only_complete_local_model_replaces_default_repo(self):
        with TemporaryDirectory() as folder, patch("voiceprep.LOCAL_DIARIZATION", Path(folder)):
            for name in DIARIZATION_FILES:
                file = Path(folder) / name
                file.parent.mkdir(exist_ok=True)
                file.touch()
            self.assertEqual(resolve_diarization_model(), MODEL_ID)
            for name in DIARIZATION_FILES:
                (Path(folder) / name).write_bytes(b"test fixture")
            self.assertEqual(resolve_diarization_model(), folder)
            self.assertEqual(resolve_diarization_model("org/other"), "org/other")

    def test_cpu_only_torch_rejects_cuda_before_checking_model_or_extracting(self):
        torch = SimpleNamespace(version=SimpleNamespace(cuda=None))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, output = root / "test.wav", root / "jobs" / "out"
            source.touch()
            with (patch.dict(sys.modules, {"torch": torch}), patch("voiceprep.check_diarization_access") as model_check,
                  patch("voiceprep.extract_audio") as extract, redirect_stderr(io.StringIO()) as errors):
                self.assertEqual(main([str(source), str(output), "--device", "cuda", "--progress"]), 1)
            model_check.assert_not_called()
            extract.assert_not_called()
            self.assertFalse(output.parent.exists())
            self.assertIn('"event": "device_check"', errors.getvalue())
            self.assertIn("CPU-only PyTorch. Select CPU", errors.getvalue())

    def test_windows_cleanup_does_not_replace_the_processing_error(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, output, scratch = root / "test.wav", root / "out", root / "scratch"
            source.touch()
            scratch.mkdir()
            lock = PermissionError("locked by another process")
            lock.winerror = 32
            with (patch("voiceprep.check_diarization_access"),
                  patch("voiceprep.TemporaryDirectory") as temp,
                  patch("voiceprep.time.sleep"),
                  patch("voiceprep.prepare", side_effect=RuntimeError("original operation failed")),
                  redirect_stderr(io.StringIO()) as errors):
                temp.return_value.name = str(scratch)
                temp.return_value.cleanup.side_effect = lock
                self.assertEqual(main([str(source), str(output)]), 1)
                self.assertEqual(temp.return_value.cleanup.call_count, 3)
            self.assertIn("could not clean temporary workspace", errors.getvalue())
            self.assertTrue(errors.getvalue().endswith("voiceprep: original operation failed\n"))
            self.assertFalse(output.exists())

    def test_overlaps_are_excluded_instead_of_reassigned(self):
        turns = [Turn(-0.1, 4, "A"), Turn(2, 5, "A"), Turn(3, 4.5, "B"), Turn(6, 12, "B")]
        self.assertEqual(exclusive_turns(turns, 8),
                         [Turn(0, 3, "A"), Turn(4.5, 5, "A"), Turn(6, 8, "B")])

    def test_long_turn_splits_near_quiet_boundary_without_short_tail(self):
        audio = np.ones(16_000 * 11, dtype=np.float32)
        audio[16_000 * 5:16_000 * 5 + 1600] = 0
        clips = list(split_turn(Turn(0, 11, "A"), audio))
        self.assertEqual(len(clips), 2)
        cut = clips[0].end
        self.assertTrue(5.02 <= cut <= 5.08)
        self.assertEqual([clips[0].start, clips[1].start, clips[1].end], [0, cut, 11])
        self.assertTrue(all(1 <= clip.end - clip.start <= 9.8 for clip in clips))

    def test_role_identification_rejects_ambiguous_and_unknown_voices(self):
        voice = np.array([1, 0])
        roles = {"hero": np.array([1, 0]), "rival": np.array([0, 1])}
        self.assertEqual(match_role(voice, roles, 0.65, 0.08), ("hero", 1.0))
        self.assertIsNone(match_role(-voice, roles, 0.65, 0.08)[0])
        roles["rival"] = np.array([1, 0.1])
        self.assertIsNone(match_role(voice, roles, 0.65, 0.08)[0])

    def test_sentences_use_punctuation_or_pauses_without_splitting_english_titles(self):
        segments = [timed_segment((" Dr.", 0.2, 0.5), (" Lee", 0.5, 0.8), (" arrived.", 0.8, 1.3),
                                  (" Welcome", 1.36, 2.2)),
                    timed_segment((" Next", 3.1, 3.6), (" topic", 3.6, 4.0))]
        phrases = sentence_phrases(segments, np.zeros(round(4.2 * 16_000)))
        self.assertEqual([p.text for p in phrases], ["Dr. Lee arrived.", "Welcome", "Next topic"])
        self.assertAlmostEqual(phrases[0].end, 1.33)
        self.assertEqual(phrases[0].end, phrases[1].start)
        self.assertLess(phrases[1].end, phrases[2].start)

    def test_sentence_tail_preserves_speech_beyond_word_timestamp(self):
        sample_rate = 16_000
        audio = np.zeros(3 * sample_rate, dtype=np.float32)
        audio[int(.2 * sample_rate):int(1.22 * sample_rate)] = .08
        audio[int(1.55 * sample_rate):int(2.56 * sample_rate)] = .08
        segments = [timed_segment((" 先说一句。", .2, 1.0), ("再说一句。", 1.55, 2.56))]
        first, second = sentence_phrases(segments, audio)
        self.assertGreaterEqual(first.end, 1.22)
        self.assertLess(first.end, 1.30)
        self.assertLess(first.end, second.start)
        self.assertAlmostEqual(second.end, 2.64)

    def test_tail_context_does_not_extend_into_detected_overlapping_speech(self):
        turns = [Turn(0, 2, "A"), Turn(1.75, 2.50, "B"), Turn(2.70, 3.50, "A")]
        padded = extend_turn_tails(exclusive_turns(turns, 4), turns, 4)
        self.assertEqual(padded, [Turn(0, 1.75, "A"), Turn(2, 2.60, "B"), Turn(2.70, 3.80, "A")])

    def test_filename_keeps_long_text_until_windows_path_budget_requires_ellipsis(self):
        text = "你好世界" * 20
        self.assertEqual(clip_filename(text, 1), f"{text}__000001.wav")
        shortened = clip_filename(text + "🙂" * 20, 1, max_units=59)
        self.assertTrue(shortened.endswith("…__000001.wav"))
        self.assertLessEqual(windows_length(shortened), 59)

    def test_export_names_sentences_and_keeps_automatically_detected_languages(self):
        requests = iter([
            ("zh", timed_segment(("你好。", 0, 1.3), ("你好。", 1.4, 2.8))),
            ("en", timed_segment(("Open", 0, 0.6), (" it?", 0.6, 1.4))),
            ("ja", timed_segment(("「こんにちは。」", 0, 1.3), ("またね！", 1.4, 2.8))),
        ])

        def transcribe(audio, **options):
            self.assertIsNone(options["language"])
            self.assertTrue(options["word_timestamps"])
            language, segment = next(requests)
            return iter([segment]), SimpleNamespace(language=language)

        with TemporaryDirectory() as folder:
            root = Path(folder)
            audio = np.zeros(16_000 * 9, dtype=np.float32)
            master = root / "source.wav"
            sf.write(master, audio, 16_000, subtype="FLOAT")
            args = SimpleNamespace(language=None, progress=False, match_threshold=0.65, match_margin=0.08)
            export_clips(args, root, root, master, audio, [Turn(i, i + 3, "A") for i in (0, 3, 6)],
                         {"A": np.array([1, 0])}, {}, SimpleNamespace(transcribe=transcribe))
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            clips = manifest["clips"]
            self.assertEqual([clip["language"] for clip in clips], ["zh", "zh", "en", "ja", "ja"])
            self.assertEqual([Path(clip["audio"]).name for clip in clips],
                             ["你好__000001.wav", "你好__000002.wav", "Open it__000003.wav",
                              "「こんにちは。」__000004.wav", "またね__000005.wav"])
            self.assertTrue(all((root / clip["audio"]).is_file() for clip in clips))
            self.assertAlmostEqual(clips[3]["end"], 7.35)
            labels = (root / manifest["speakers"][0]["gpt_training_list"]).read_text(encoding="utf-8")
            self.assertEqual([line.split("|")[2] for line in labels.splitlines()], ["zh", "zh", "en", "ja", "ja"])
            self.assertEqual(clip_filename('A: / B | C?', 6), "A_ _ B _ C__000006.wav")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for media tests")
    def test_video_to_engine_assets_keeps_original_samples_and_guards_output(self):
        class FakeDiarizer:
            def __init__(self, *_):
                pass

            def __call__(self, audio, *_):
                if len(audio) < 100_000:
                    return [Turn(0, 4, "sample")], {"sample": np.array([1, 0])}
                return ([Turn(0, 4, "A"), Turn(3.5, 9, "B")],
                        {"A": np.array([1, 0]), "B": np.array([0, 1])})

        class FakeWhisper:
            def transcribe(self, audio, **options):
                if len(audio) // 16_000 > 4:
                    return iter([]), SimpleNamespace(language="en")
                return iter([timed_segment((" Hello", 0, 1.6), (" world.", 1.6, 3.5))]), SimpleNamespace(language="en")

        with TemporaryDirectory() as temp:
            root = Path(temp)
            video, sample, output = root / "source.mkv", root / "role.wav", root / "out"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=32x32:rate=2",
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "9",
                            "-c:v", "ffv1", "-c:a", "pcm_s24le", "-ac", "2", str(video)], check=True)
            extract_audio("ffmpeg", str(video), sample, duration=4)
            fake_asr = SimpleNamespace(WhisperModel=lambda *a, **k: FakeWhisper())
            with (patch("voiceprep.Diarizer", FakeDiarizer), patch("voiceprep.check_diarization_access"),
                  patch.dict(sys.modules, {"faster_whisper": fake_asr})):
                self.assertEqual(main([str(video), str(output), "--role", f"hero={sample}"]), 0)
                self.assertEqual(main([str(video), str(output)]), 1)
            result = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            a, b = result["speakers"]
            self.assertEqual([a["role"], b["role"]], ["hero", None])
            self.assertEqual(a["gpt_sovits"]["prompt_text"], "Hello world.")
            self.assertIsNotNone(b["index_tts"])
            self.assertIsNone(b["gpt_training_list"])
            self.assertIsNone(b["gpt_sovits"])
            clip = result["clips"][0]
            self.assertEqual([clip["start"], clip["end"], result["clips"][1]["start"]], [0, 3.5, 4])
            audio, rate = sf.read(output / clip["audio"])
            source, _ = sf.read(output / "source.wav")
            self.assertEqual((rate, audio.shape), (48000, (168000, 2)))
            np.testing.assert_array_equal(audio, source[:len(audio)])
            self.assertEqual((output / a["gpt_training_list"]).read_text(encoding="utf-8").strip(),
                             f"{output / clip['audio']}|speaker_001|en|Hello world.")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for media tests")
    def test_hls_capture_is_bounded(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440",
                            "-t", "13", "-c:a", "aac", "-hls_time", "3", "-hls_flags", "omit_endlist",
                            "-f", "hls", str(root / "live.m3u8")],
                           check=True)
            handler = partial(MediaHandler, directory=temp)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    extract_audio("ffmpeg", f"http://127.0.0.1:{server.server_port}/live.m3u8",
                                  root / "audio.wav", duration=2)
                finally:
                    server.shutdown()
                    thread.join()
            self.assertEqual(sf.info(root / "audio.wav").duration, 2)


if __name__ == "__main__":
    unittest.main()
