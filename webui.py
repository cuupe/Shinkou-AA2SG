import argparse
from collections import deque
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import gradio as gr

from voiceprep import ModelAccessError, check_diarization_access, resolve_diarization_model, source_path


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "output" / "web"
UPLOAD = "上传文件"
STREAM = "流媒体链接"
TRACK_LABELS = {f"第 {n + 1} 轨（编号 {n}）": str(n) for n in range(8)}
DETAIL_PREFIX = "[voiceprep-detail] "
ACCESS_HELP = "说话人模型未授权：请先到 Hugging Face 模型页接受条款，再用同一账号的读取令牌在终端登录。详见页面里的「模型授权」。"


def pipeline_args(media, url, seconds, samples, role_map, language, speakers, track, background,
                  device, whisper, diarization, gpt_root, gpt_python, destination):
    url = (url or "").strip()
    if not media and not url:
        raise ValueError("还没有收到音视频文件。请上传文件，等文件名显示后再点击「开始提取」；使用直链时请先填写链接。")
    if media and url:
        raise ValueError("请选择一种素材来源：上传文件，或填写流媒体链接。")
    source, scheme = source_path(url or media)
    if url and not scheme:
        raise ValueError("链接必须是 HTTP(S)、RTMP(S) 或 RTSP(S) 的媒体直链。")
    if scheme in {"rtmp", "rtmps", "rtsp", "rtsps"} and seconds in (None, ""):
        raise ValueError("RTMP／RTSP 直播必须设置采集时长。")

    whisper, diarization, gpt_root, gpt_python = (
        (value or "").strip() for value in (whisper, diarization, gpt_root, gpt_python)
    )
    if not whisper or not diarization or (background and not gpt_root):
        raise ValueError("请填写模型名称，以及启用去背景时的 GPT-SoVITS 目录。")
    options = [source, str(destination), "--progress", "--device", device, "--whisper-model", whisper,
               "--diarization-model", diarization]
    if isinstance(track, str):
        track = track.strip()
        track = TRACK_LABELS.get(track, track)
    for value, flag, minimum, message in (
        (speakers, "--speakers", 1, "已知说话人数须为正整数；不知道人数时请留空。"),
        (track, "--audio-track", 0, "音轨编号须为非负整数；第一条音轨填写 0。"),
    ):
        if value not in (None, ""):
            try:
                value = float(value)
            except (ValueError, TypeError):
                raise ValueError(message) from None
            if not math.isfinite(value) or value < minimum or value != int(value):
                raise ValueError(message)
            options += [flag, str(int(value))]
    if seconds not in (None, ""):
        try:
            seconds = float(seconds)
        except (ValueError, TypeError):
            raise ValueError("采集时长必须是大于 0 的秒数。") from None
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("采集时长必须大于 0。")
        options += ["--duration", str(seconds)]
    if language:
        options += ["--language", language]
    if background:
        options += ["--remove-background", "--gpt-root", gpt_root]
        if gpt_python:
            options += ["--gpt-python", gpt_python]

    roles = {}
    for line in (role_map or "").splitlines():
        if not line.strip():
            continue
        name, sep, role = (part.strip() for part in line.partition("="))
        if not sep or not name or not role or "=" in role or name in roles:
            raise ValueError("角色对应关系每行填写「文件名=角色名」，文件名不能重复。")
        roles[name] = role
    files = {Path(path).name: path for path in samples or []}
    if len(files) != len(samples or []):
        raise ValueError("请为同名的样本文件改用不同文件名后重新上传。")
    if roles.keys() - files.keys():
        raise ValueError("自定义角色名的文件名须与已上传样本完全一致，并包含扩展名。")
    for name, path in files.items():
        role = roles.get(name, Path(name).stem.strip())
        if not role or "=" in role:
            raise ValueError("样本文件名无法作为角色名。请重命名样本，或填写自定义角色名。")
        options += ["--role", f"{role}={path}"]
    return options


def load_result(directory):
    root = Path(directory).resolve(strict=True)
    if root.parent != OUTPUT_ROOT.resolve():
        raise ValueError("无效的任务目录。")
    return root, json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def asset(root, relative):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("无效的结果文件。")
    return str(path)


def speaker_title(speaker):
    return f"{speaker['role']} · {speaker['speaker']}" if speaker["role"] else speaker["speaker"]


def check_model(model):
    try:
        if not (model or "").strip():
            raise ValueError("请在高级设置选择说话人模型。")
        model = resolve_diarization_model(model.strip())
        check_diarization_access(model)
    except ModelAccessError:
        return ACCESS_HELP
    except (OSError, ValueError) as exc:
        return f"模型检查失败：{exc}"
    if Path(model).exists():
        return "已找到本地模型配置。说话人分离将从本地加载，不需要 Hugging Face 登录。"
    return "可读取模型配置。首次运行仍需下载并加载模型权重。"


def describe_detail(detail):
    event = detail["event"]
    fraction = 0.0
    if event == "device_check":
        return "Checking model", f"正在检查 {detail['device'].upper()} 设备及 GPU 运行环境", fraction
    if event == "access":
        return "Checking model", "检查说话人模型配置与访问权限", fraction
    if event == "extract":
        limit = f"，最多采集 {detail['limit']:g} 秒" if detail["limit"] is not None else ""
        return "Extracting audio", f"正在提取第 {detail['track']} 条音轨{limit}", fraction
    if event == "extracted":
        return "Extracting audio", (f"已提取 {detail['seconds']:.1f} 秒音轨 · {detail['rate']} Hz · "
                                   f"{detail['channels']} 声道"), 1.0
    if event == "uvr_load":
        return "Separating background", f"正在准备音轨并加载 UVR5 HP2（{detail['device'].upper()}）", fraction
    if event == "uvr_block":
        done, total = detail["done"], detail["total"]
        return "Separating background", f"UVR5 正在处理第 {done + 1}/{total} 块（每块最多 60 秒）", done / total
    if event == "diarizer_load":
        return "Detecting speakers", f"正在下载或加载说话人模型（{detail['device'].upper()}）", fraction
    if event == "diarizer_run":
        return "Detecting speakers", f"开始说话人分析：{detail['seconds']:.1f} 秒音频", fraction
    if event == "diarization_detail":
        phase = detail["phase"]
        action, unit = {
            "preparing": ("准备模型输入和音频滑窗", ""),
            "segmentation": ("逐窗检测语音、说话人切换和重叠", "音频窗"),
            "counting": ("汇总重叠窗口并计算各时刻的说话人数", ""),
            "embedding_setup": ("准备声纹提取，将窗口和单人语音对齐", ""),
            "embeddings": ("提取声纹向量，用于判断哪些片段属于同一人", "声纹批次"),
            "clustering": ("对声纹聚类，并重建每位说话人的时间线", ""),
            "finalizing": ("合并相邻片段并整理说话人标签", ""),
        }.get(phase, (f"模型步骤：{phase}", "批次"))
        scope = f"角色样本 {detail['sample']}/{detail['samples']}" if detail["sample"] else "主音轨"
        text = f"{scope} · {action}"
        if detail["total"]:
            done, total = detail["done"], detail["total"]
            text += f" · {done:,}/{total:,} {unit}（{done / total:.0%}）"
        else:
            text += " · 模型未报告批次数"
        text += f"\n本步骤用时 {detail['phase_elapsed']:.0f} 秒 · 本次分析用时 {detail['elapsed']:.0f} 秒"
        if "cpu" in detail:
            text += (f" · {detail['idle']:.0f} 秒无新进度回报\n"
                     f"进程仍运行 · 最近 {detail['interval']:.0f} 秒累计使用 {detail['cpu']:.1f} CPU 秒（多核合计）")
        return "Detecting speakers", text, fraction
    if event == "diarized":
        text = f"识别出 {detail['speakers']} 位说话人、{detail['regions']} 个待转写区间"
        if detail["samples"]:
            text += f"；正在比对 {detail['samples']} 个声纹样本"
        return "Detecting speakers", text, fraction
    if event == "asr_load":
        language = detail["language"] or "自动识别"
        return "Transcribing and exporting", (f"正在加载 Whisper（{detail['device'].upper()}） · "
                                               f"待处理 {detail['regions']} 个区间 · 语言：{language}"), fraction
    if event == "asr":
        done, total = detail["done"], detail["total"]
        return "Transcribing and exporting", (f"转写并按句切分 · 已处理语音区间 {done}/{total} · "
                                               f"已生成 {detail['clips']} 个句子片段"), done / total
    raise ValueError(f"未知任务状态事件：{event}")


def run_job(*fields, progress=None):
    destination = OUTPUT_ROOT / uuid4().hex
    try:
        options = pipeline_args(*fields, destination)
    except (OSError, ValueError) as exc:
        print(f"[webui] {exc}", file=sys.stderr, flush=True)
        yield f"输入有误：{exc}", str(exc), None, gr.Dropdown(choices=[], value=None), None, ""
        return

    log = deque(maxlen=250)
    yield "正在启动任务…", "", None, gr.Dropdown(choices=[], value=None), None, ""
    command = [sys.executable, "-X", "utf8", "-u", str(ROOT / "voiceprep.py"),
               *options[2:], "--", *options[:2]]
    stages = [("Checking model", "检查模型访问权限"), ("Extracting audio", "采集并提取音轨")]
    if "--remove-background" in options:
        stages.append(("Separating background", "分离背景音"))
    stages += [("Detecting speakers", "识别说话人并匹配角色"),
               ("Transcribing and exporting", "加载转写模型"),
               ("Writing manifests", "整理训练清单和参考音频")]
    stage_count = len(stages)
    status = "正在启动任务…"
    failure = ""
    denied = False
    if progress is not None:
        progress(0, desc=status)
    try:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            assert process.stdout is not None
            for line in process.stdout:
                line = line.rstrip()
                if not line:
                    continue
                if line.startswith(DETAIL_PREFIX):
                    detail = json.loads(line[len(DETAIL_PREFIX):])
                    if detail["event"] == "access_denied":
                        denied = True
                        continue
                    stage, translated, fraction = describe_detail(detail)
                    index = next(i for i, (key, _) in enumerate(stages, 1) if key == stage)
                    status = f"阶段 {index}/{stage_count} · {translated}"
                    if progress is not None:
                        progress((index - 1 + fraction) / stage_count, desc=status.splitlines()[0])
                    summary = " | ".join(status.splitlines())
                    log.append(f"[{datetime.now().strftime('%H:%M:%S')}] {summary}")
                    yield status, "\n".join(log), gr.skip(), gr.skip(), gr.skip(), gr.skip()
                    continue
                log.append(line)
                if line.startswith("voiceprep: "):
                    failure = line.removeprefix("voiceprep: ")
                for i, (stage, translated) in enumerate(stages, 1):
                    if line.startswith(f"[voiceprep] {stage}"):
                        status = f"阶段 {i}/{stage_count} · {translated}…"
                        if progress is not None:
                            progress((i - 1) / stage_count, desc=status)
                        break
                yield status, "\n".join(log), gr.skip(), gr.skip(), gr.skip(), gr.skip()
            if process.wait():
                reason = ACCESS_HELP if denied else f"处理失败｜{status}\n{failure or '请查看详细日志。'}"
                yield reason, "\n".join(log), gr.skip(), gr.skip(), gr.skip(), gr.skip()
                return
        root, result = load_result(destination)
        choices = [(speaker_title(item), item["speaker"]) for item in result["speakers"]]
        first = choices[0][1] if choices else None
        if progress is not None:
            progress(1, desc="处理完成")
        yield (f"完成：{len(choices)} 位说话人 · {len(result['clips'])} 个片段", "\n".join(log), str(root),
               gr.Dropdown(choices=choices, value=first), asset(root, "manifest.json"), str(root))
    except (OSError, ValueError) as exc:
        log.append(str(exc))
        yield "无法完成任务，请查看日志", "\n".join(log), gr.skip(), gr.skip(), gr.skip(), gr.skip()


def show_speaker(directory, selected):
    if not directory or not selected:
        return [], gr.Dropdown(choices=[], value=None), None, None, None, ""
    root, result = load_result(directory)
    speaker = next((s for s in result["speakers"] if s["speaker"] == selected), None)
    if speaker is None:
        raise gr.Error("未找到该说话人，请重新选择。")
    clips = [clip for clip in result["clips"] if clip["speaker"] == selected]
    table, choices = [], []
    for i, clip in enumerate(clips, 1):
        interval = f"{clip['start']:.2f}–{clip['end']:.2f}"
        text = clip["text"] or "（无转写）"
        language = {"zh": "中文", "en": "英语", "ja": "日语", "ko": "韩语", "yue": "粤语"}.get(
            clip["language"], clip["language"])
        table.append([str(i), interval, language, text, "是" if clip["gpt_training"] else "否"])
        preview = text if len(text) <= 48 else text[:47] + "…"
        choices.append((f"{i:03d} · {preview} · {interval} 秒", clip["audio"]))
    gpt = speaker["gpt_sovits"]
    index = speaker["index_tts"]
    training = speaker["gpt_training_list"]
    return (table, gr.Dropdown(choices=choices, value=choices[0][1] if choices else None),
            asset(root, training) if training else None,
            asset(root, gpt["ref_audio_path"]) if gpt else None,
            asset(root, index["spk_audio_prompt"]) if index else None,
            f"[{gpt['prompt_lang']}] {gpt['prompt_text']}" if gpt else "暂无合格的 GPT-SoVITS 参考片段")


def show_clip(directory, selected):
    if not directory or not selected:
        return None, None
    root, result = load_result(directory)
    if not any(clip["audio"] == selected for clip in result["clips"]):
        raise gr.Error("未找到该片段，请重新选择。")
    path = asset(root, selected)
    return path, path


def source_readiness(kind, media, url):
    if kind == STREAM:
        return bool((url or "").strip()), "填入直链即可继续。若是直播，请同时填写采集时长。"
    if media:
        return True, "文件已上传。可以直接开始，或在第 2 步调整设置。"
    return False, "请在上方上传音频或视频，文件名出现后即可开始。"


def build_ui(default_device="cpu"):
    with gr.Blocks(title="Shinkou · 语音提取 WebUI", analytics_enabled=False) as demo:
        gr.Markdown("# Shinkou 语音提取 WebUI\n上传音视频 → 自动区分说话人 → 试听并下载语音素材。")
        run_directory = gr.State(None)
        with gr.Row(equal_height=True):
            with gr.Column(scale=1, min_width=330, variant="panel"):
                gr.Markdown("## 1. 导入素材\n选择一个本地文件，或填写可以直接播放的流媒体链接。")
                source_type = gr.Dropdown([UPLOAD, STREAM], value=UPLOAD, label="输入方式")
                media = gr.File(label="点击上传，或将音频 / 视频拖到这里", type="filepath", height=150)
                with gr.Group(visible=False) as stream:
                    url = gr.Textbox(label="媒体直链（不是视频网页地址）", placeholder="https://example.com/live.m3u8")
                    seconds = gr.Dropdown([("处理完整点播", ""), ("30 秒", "30"), ("1 分钟", "60"),
                                           ("2 分钟", "120"), ("5 分钟", "300"), ("10 分钟", "600")],
                                          value="", label="采集时长", allow_custom_value=True,
                                          info="直播请选择时长；也可输入自定义秒数。")
                source_hint = gr.Markdown(source_readiness(UPLOAD, None, None)[1])
            with gr.Column(scale=1, min_width=330, variant="panel"):
                gr.Markdown("## 2. 确认设置（可跳过）\n默认自动区分说话人并编号，不用准备样本。")
                with gr.Row():
                    language = gr.Dropdown([("自动检测", ""), ("中文", "zh"), ("英文", "en"),
                                            ("日语", "ja"), ("韩语", "ko"), ("粤语", "yue")],
                                           value="", label="转写语言", allow_custom_value=True)
                    speakers = gr.Dropdown([("自动区分", ""), *((f"{n} 人", str(n)) for n in range(1, 9))],
                                           value="", label="说话人数", allow_custom_value=True)
                background = gr.Checkbox(label="去除背景音乐（录音干净时关闭）", value=False)
                with gr.Accordion("让系统识别角色名字（可选）", open=False):
                    gr.Markdown("上传清晰的单人录音即可。例如 `主角.wav` 会识别为「主角」，无需填写。")
                    samples = gr.File(label="上传角色样本", file_count="multiple", type="filepath")
                    with gr.Accordion("自定义角色名（不想改文件名时使用）", open=False):
                        role_map = gr.Textbox(label="每行填写：文件名（含扩展名）=角色名", lines=3,
                                              placeholder="sample.wav=主角")
                with gr.Accordion("高级设置", open=False):
                    device = gr.Dropdown([("CPU", "cpu"), ("NVIDIA GPU（CUDA）", "cuda")],
                                         value=default_device, label="计算设备",
                                         info="使用 GPU 需在本项目环境安装 CUDA 版 PyTorch；未安装时请选择 CPU。")
                    track = gr.Dropdown(list(TRACK_LABELS.values()), value="0", label="音轨", allow_custom_value=True,
                                        info="0 是第一条音轨（默认）。只有需要切换音轨时才修改。")
                    whisper = gr.Dropdown([("质量优先 · large-v3", "large-v3"), ("较快 · small", "small"),
                                           ("快速试跑 · tiny", "tiny")], value="large-v3", label="转写模型",
                                          allow_custom_value=True, info="也可输入本地模型路径。")
                    diarization = gr.Textbox(value=resolve_diarization_model(), label="说话人分离模型名称或本地路径")
                    gpt_root = gr.Textbox(value=r"D:\AI\GPT-SoVITS", label="GPT-SoVITS 目录（用于 UVR5）")
                    gpt_python = gr.Textbox(label="GPT-SoVITS Python 路径（留空用自带运行环境）")
                start = gr.Button("开始提取", variant="primary", interactive=False, elem_id="start")
                gr.Markdown("仅处理已获授权的音视频和声纹样本。")
        with gr.Column(variant="panel"):
            gr.Markdown("## 3. 处理进度与结果\n转写后按句导出。进度条显示处理阶段和已处理的语音区间数，不代表剩余时间。")
            progress_panel = gr.Markdown("下方任务状态显示模型实际报告的批次；没有计数的步骤只显示耗时和活动。")
            status = gr.Textbox(value="还未开始。请先导入素材，然后点击「开始提取」。",
                                label="任务状态", lines=4, interactive=False)
            with gr.Accordion("模型授权 · 遇到 401 / 403 时查看", open=False):
                gr.Markdown("1. 登录 Hugging Face，打开 [Community-1 模型页](https://huggingface.co/pyannote/speaker-diarization-community-1)，接受模型条款。\n"
                            "2. 用同一账号创建 [Read 令牌](https://huggingface.co/settings/tokens)，在项目终端运行 "
                            "`.\\.venv\\Scripts\\hf.exe auth login` 后粘贴令牌。不要把令牌填到网页或日志中。\n"
                            "3. 点击下方按钮检查访问权限。若已有完整模型，在「高级设置」填写本地模型目录。")
                check_access = gr.Button("检查说话人模型访问权限")
                access_status = gr.Textbox(label="模型检查结果", interactive=False)
            with gr.Accordion("查看详细日志（排查问题时使用）", open=False):
                log = gr.Textbox(label="最近 250 行（含处理时间和批次）", lines=10, max_lines=10, interactive=False)
            with gr.Group(visible=False) as results:
                gr.Markdown("处理完成。先选择说话人，再选择要试听或下载的片段。")
                selected = gr.Dropdown(label="说话人 / 角色", choices=[])
                table = gr.Dataframe(headers=["片段", "时间（秒）", "语言", "句子转写", "可用于训练"],
                                     datatype=["str"] * 5, interactive=False, max_height=250)
                clip = gr.Dropdown(label="试听片段", choices=[])
                audio = gr.Audio(label="片段试听", interactive=False)
                with gr.Row():
                    clip_file = gr.File(label="下载原始 WAV", interactive=False)
                    manifest = gr.File(label="下载任务清单", interactive=False)
                with gr.Accordion("语音引擎素材", open=False):
                    training = gr.File(label="GPT-SoVITS 训练清单", interactive=False)
                    gpt_ref = gr.File(label="GPT-SoVITS 推理参考", interactive=False)
                    index_ref = gr.File(label="IndexTTS 推理参考", interactive=False)
                    prompt = gr.Textbox(label="GPT-SoVITS 参考语言与转写", interactive=False)
                directory = gr.Textbox(label="完整结果目录", interactive=False, show_copy_button=True)

        def update_source(kind, uploaded, link):
            ready, hint = source_readiness(kind, uploaded, link)
            return gr.update(visible=kind == UPLOAD), gr.update(visible=kind == STREAM), hint, gr.update(interactive=ready)

        gr.on([source_type.change, media.upload, media.clear, url.input], update_source,
              [source_type, media, url], [media, stream, source_hint, start], queue=False, api_name=False)
        check_access.click(check_model, diarization, access_status, queue=False, api_name=False)

        def submit(kind, uploaded, link, duration, samples, role_map, language, speakers, track,
                   background, device, whisper, diarization, gpt_root, gpt_python, progress=gr.Progress()):
            source = (None, link, duration or None) if kind == STREAM else (uploaded, "", None)
            job = run_job(*source, samples, role_map, language, speakers, track, background, device,
                          whisper, diarization, gpt_root, gpt_python, progress=progress)
            for update in job:
                folder = update[2]
                yield (*update, gr.skip() if isinstance(folder, dict) else gr.update(visible=folder is not None),
                       gr.skip())

        start.click(submit, [source_type, media, url, seconds, samples, role_map, language, speakers, track,
                             background, device, whisper, diarization, gpt_root, gpt_python],
                    [status, log, run_directory, selected, manifest, directory, results, progress_panel],
                    concurrency_limit=1, show_progress_on=[progress_panel], scroll_to_output=True, api_name=False)
        selected.change(show_speaker, [run_directory, selected], [table, clip, training, gpt_ref, index_ref, prompt],
                        queue=False, api_name=False)
        clip.change(show_clip, [run_directory, clip], [audio, clip_file], queue=False, api_name=False)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the local Shinkou Web UI.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Default device in the WebUI form")
    arguments = parser.parse_args()
    build_ui(arguments.device).queue().launch(server_name="127.0.0.1", server_port=arguments.port,
                                              share=False, show_api=False, enable_monitoring=False)
