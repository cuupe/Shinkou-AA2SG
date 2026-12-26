import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf
import httpx

import webui
from voiceprep import MODEL_ID


class WebUiTest(unittest.TestCase):
    def test_cuda_launch_defaults_form_to_cuda(self):
        config = webui.build_ui(default_device="cuda").config
        device = next(item["props"] for item in config["components"] if item["props"].get("label") == "计算设备")
        self.assertEqual(device["value"], "cuda")

    def test_diarization_heartbeat_shows_counts_without_inventing_clustering_progress(self):
        detail = {"event": "diarization_detail", "phase": "embeddings", "done": 60, "total": 100,
                  "sample": 0, "samples": 0, "elapsed": 130, "phase_elapsed": 70, "idle": 20,
                  "cpu": 82.5, "interval": 10}
        _, status, _ = webui.describe_detail(detail)
        self.assertIn("60/100 声纹批次（60%）", status)
        self.assertIn("20 秒无新进度回报", status)
        self.assertIn("82.5 CPU 秒", status)
        _, status, _ = webui.describe_detail({**detail, "phase": "clustering", "done": None, "total": None})
        self.assertIn("模型未报告批次数", status)
        self.assertNotIn("%", status)

    def test_http_upload_reports_real_pipeline_failure(self):
        with (TemporaryDirectory() as folder, patch.object(webui, "OUTPUT_ROOT", Path(folder) / "output"),
              patch.dict(os.environ, {"GRADIO_TEMP_DIR": folder})):
            app = webui.build_ui().queue()
            try:
                _, url, _ = app.launch(server_name="127.0.0.1", quiet=True, prevent_thread_lock=True)
                with httpx.Client(base_url=url, timeout=15, trust_env=False) as client:
                    self.assertIn("Shinkou", client.get("/").text)
                    config = client.get("/config").json()
                    components = {block["id"]: block["props"] for block in config["components"]}
                    event = next(dep for dep in config["dependencies"] if dep["queue"])
                    data = [components[key].get("value") for key in event["inputs"]]
                    model = Path(folder) / "local_model"
                    model.mkdir()
                    (model / "config.yaml").touch()
                    model_id = next(i for i, key in enumerate(event["inputs"])
                                    if components[key].get("label") == "说话人分离模型名称或本地路径")
                    data[model_id] = str(model)
                    track_id = next(i for i, key in enumerate(event["inputs"])
                                    if components[key].get("label") == "音轨")
                    data[track_id] = "第 1 轨（编号 0）"
                    upload = client.post("/gradio_api/upload", files={"files": ("invalid.wav", b"not a wave")})
                    upload.raise_for_status()
                    path = upload.json()[0]
                    try:
                        data[1] = {"path": path, "orig_name": "invalid.wav", "meta": {"_type": "gradio.FileData"}}
                        response = client.post("/gradio_api/queue/join", json={"session_hash": "smoke",
                                               "fn_index": event["id"], "data": data})
                        response.raise_for_status()
                        with client.stream("GET", "/gradio_api/queue/data", params={"session_hash": "smoke"}) as stream:
                            stream.raise_for_status()
                            for line in stream.iter_lines():
                                if line.startswith("data: "):
                                    message = json.loads(line[6:])
                                    if message.get("msg") == "process_completed":
                                        self.assertTrue(message["success"], message)
                                        self.assertIn("处理失败", message["output"]["data"][0])
                                        self.assertIn("[voiceprep] Extracting audio", message["output"]["data"][1])
                                        break
                            else:
                                self.fail("No queue result")
                    finally:
                        Path(path).unlink()
            finally:
                app.close()

    def test_sources_and_roles_must_be_unambiguous(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "source.wav"
            source.touch()
            output = Path(folder) / "out"
            advanced = (None, 2, 0, False, "cpu", "small", MODEL_ID, "", "", output)
            with self.assertRaisesRegex(ValueError, "请选择一种"):
                webui.pipeline_args(str(source), "https://example.com/live.m3u8", 30, [], "", *advanced)
            with self.assertRaisesRegex(ValueError, "必须设置采集时长"):
                webui.pipeline_args(None, "rtsp://example.com/live", None, [], "", *advanced)
            with self.assertRaisesRegex(ValueError, "完全一致"):
                webui.pipeline_args(str(source), "", None, [str(source)], "typo.wav=角色", *advanced)
            args = webui.pipeline_args(str(source), "", None, [str(source)], "source.wav=角色", *advanced)
            self.assertEqual(args[args.index("--role") + 1], f"角色={source}")
            args = webui.pipeline_args(str(source), "", None, [str(source)], None, *advanced)
            self.assertEqual(args[args.index("--role") + 1], f"source={source}")

    def test_missing_upload_is_explained_in_the_visible_status(self):
        result = next(webui.run_job(None, "", None, None, None, "", None, 0, False,
                                     "cpu", "small", MODEL_ID, None, None))
        self.assertIn("等文件名显示后", result[0])

    def test_track_accepts_default_and_display_label_but_rejects_invalid_input(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "source.wav"
            source.touch()

            def args_for(track):
                return webui.pipeline_args(str(source), "", None, [], "", "", None, track, False,
                                            "cpu", "small", MODEL_ID, "", "", Path(folder) / "out")

            for track, expected in (("0", "0"), ("第 1 轨（编号 0）", "0"), ("第 3 轨（编号 2）", "2"), ("9", "9")):
                with self.subTest(track=track):
                    args = args_for(track)
                    self.assertEqual(args[args.index("--audio-track") + 1], expected)
            with self.assertRaisesRegex(ValueError, "音轨编号"):
                args_for("-1")

    def test_start_uses_only_the_active_source(self):
        self.assertFalse(webui.source_readiness(webui.UPLOAD, None, "https://example.com/live.m3u8")[0])
        self.assertTrue(webui.source_readiness(webui.UPLOAD, "audio.wav", None)[0])
        self.assertFalse(webui.source_readiness(webui.STREAM, "audio.wav", "  ")[0])
        self.assertTrue(webui.source_readiness(webui.STREAM, None, "https://example.com/live.m3u8")[0])

    def test_job_results_wire_to_preview_and_downloads(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            destination = root / "abc"
            source = root / "source.wav"
            source.touch()
            clip = "speakers/speaker_001/001.wav"
            training = "speakers/speaker_001/gpt_sovits.list"

            def launch(command, **kwargs):
                self.assertEqual(command[-3:], ["--", str(source), str(destination)])
                (destination / clip).parent.mkdir(parents=True)
                sf.write(destination / clip, np.zeros(16000), 16000, subtype="FLOAT")
                (destination / training).touch()
                result = {
                    "speakers": [{"speaker": "speaker_001", "role": "主角", "gpt_training_list": training,
                                  "index_tts": {"spk_audio_prompt": clip}, "gpt_sovits": {
                                      "ref_audio_path": clip, "prompt_lang": "zh", "prompt_text": "你好"}}],
                    "clips": [{"speaker": "speaker_001", "audio": clip, "start": 3, "end": 4,
                               "text": "你好", "language": "zh", "gpt_training": True}],
                }
                (destination / "manifest.json").write_text(json.dumps(result), encoding="utf-8")
                process = MagicMock()
                process.__enter__.return_value = process
                process.stdout = io.StringIO("[voiceprep] Extracting audio\n"
                                            "[voiceprep] Transcribing and exporting 1 clips\n"
                                            '[voiceprep-detail] {"event":"asr","done":0,"total":1,"clips":0}\n'
                                            '[voiceprep-detail] {"event":"asr","done":1,"total":1,"clips":2}\n'
                                            "[voiceprep] Writing manifests\n")
                process.wait.return_value = 0
                return process

            with (patch.object(webui, "OUTPUT_ROOT", root),
                  patch.object(webui, "uuid4", return_value=SimpleNamespace(hex="abc")),
                  patch("webui.subprocess.Popen", side_effect=launch)):
                progress = MagicMock()
                updates = list(webui.run_job(str(source), "", None, None, None, "zh", None, 0, False,
                                              "cpu", "small", MODEL_ID, None, None, progress=progress))
                self.assertIn("提取音轨", updates[1][0])
                self.assertIn("语音区间 0/1", updates[3][0])
                self.assertIn("语音区间 1/1", updates[4][0])
                self.assertIn("已生成 2 个句子片段", updates[4][0])
                progress.assert_any_call(0.8, desc=updates[4][0])
                progress.assert_called_with(1, desc="处理完成")
                status, _, directory, selection, manifest, _ = updates[-1]
                self.assertIn("1 位说话人", status)
                self.assertEqual(manifest, str(destination / "manifest.json"))
                table, clips, train_file, gpt_ref, index_ref, prompt = webui.show_speaker(directory, selection.value)
                self.assertEqual(table, [["1", "3.00–4.00", "中文", "你好", "是"]])
                self.assertEqual(prompt, "[zh] 你好")
                self.assertEqual(train_file, str(destination / training))
                self.assertEqual(gpt_ref, index_ref)
                self.assertEqual(webui.show_clip(directory, clips.value), (gpt_ref, gpt_ref))
                with self.assertRaises(webui.gr.Error):
                    webui.show_clip(directory, "manifest.json")


if __name__ == "__main__":
    unittest.main()
