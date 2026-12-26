# Shinkou · 语音素材准备

将有权使用的音视频变成按说话人整理的素材。无样本时按任务内编号；有样本时按声纹相似度匹配角色，不确定则保留编号。请仅处理有权使用的录音，并取得说话人对声纹匹配及语音合成用途的授权。音频、转写和声纹比较在本机处理；首次运行可能从 Hugging Face 下载模型。不会改动两套语音库，也不会启动训练或合成。

## Windows 安装

双击对应脚本即可安装。两套环境可以并存，不会覆盖现有 `.venv`，也不会修改 GPT-SoVITS 或 IndexTTS 的环境。

| 脚本 | 环境 | 适用情况 |
| --- | --- | --- |
| [install_cpu.cmd](./install_cpu.cmd) | `.venv-cpu` | 无需独显，或先用 CPU 验证流程 |
| [install_cuda.cmd](./install_cuda.cmd) | `.venv-cuda` | NVIDIA 显卡，已安装支持 CUDA 12.8 的 NVIDIA 驱动 |

脚本使用 `uv` 获取 x64 Python 3.11 并安装依赖；缺少 `uv` 或 FFmpeg 时会尝试用 Windows Package Manager 安装。CUDA 版安装 PyTorch 官方 CUDA 12.8 wheel，并检查显卡、Whisper 的 CUDA 库以及 WebUI 依赖是否可用。脚本不安装显卡驱动、不登录 Hugging Face、也不下载语音模型。安装完成后按终端提示启动。

也可以手动创建传统 `.venv`（需要 Python 3.11、`uv` 和 FFmpeg）：

```powershell
uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

在 Hugging Face 上接受 [pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) 的模型条件，再用 `.\.venv\Scripts\hf.exe auth login` 登录或从本机配置中设置 `HF_TOKEN`。默认缓存不可写时，先把 `HF_HOME` 指向可写目录，再登录和运行。已下载的模型可以通过 `--diarization-model` 和 `--whisper-model` 指向各自的本地目录。默认用 CPU；`--device cuda` 需要 CUDA 版 PyTorch 及 CTranslate2 所需的 NVIDIA 库（CUDA 12、cuDNN 9）。CPU 转写较慢，试跑可加 `--whisper-model small`。

如果出现 `401` 或 `403`，确认接受模型条款的账号与令牌所属账号一致，且令牌有读取权限；如果设置了 `HF_TOKEN`，它优先于本地登录令牌。WebUI 的「模型授权」可在任务提交前检查模型配置。完整模型下载到 `models\speaker-diarization-community-1` 后，WebUI 和命令行会优先使用它，不再请求 Hugging Face；放在其他目录则可在「高级设置」手动指定。

有 NVIDIA 显卡不代表项目中的 PyTorch 已支持 CUDA。若 WebUI 提示安装的是 CPU 版 PyTorch，在「高级设置 → 计算设备」选 **CPU** 即可继续。项目会在提取音轨前检查 GPU，不会在失败时偷偷切回 CPU。

## 中文 Web 工作台

用一键脚本安装完后，在项目终端启动对应版本（只运行其中一条 Python 命令）：

```powershell
$env:HF_HUB_CACHE = (Resolve-Path '.\models\hf-cache').Path
.\.venv-cpu\Scripts\python.exe webui.py --device cpu
# 或者使用 CUDA 环境
.\.venv-cuda\Scripts\python.exe webui.py --device cuda
```

如果使用传统 `.venv`，则运行：

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements-web.txt
.\.venv\Scripts\python.exe webui.py
```

打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)。按页面三步操作：**导入素材** → **确认设置并开始提取** → **查看进度、试听与下载**。进度条按处理阶段推进，转写时显示已处理片段数，不代表剩余用时。不上传角色样本时自动编号；上传 `主角.wav` 时默认使用「主角」，不必再填角色名。完整结果保存在 `output\web`，每个任务单独建目录。

说话人分析显示模型实际报告的音频窗和声纹批次，并区分统计人数、聚类和整理标签等步骤。模型不报告细粒度计数的步骤只显示耗时，不估算百分比。等待新进度时每约 10 秒报告一次进程仍在运行、上次进度距今多久以及该进程使用的 CPU 时间（多核合计，可能大于实际经过时间）。这些记录带时间写入页面的详细日志；CPU 活动只能判断进程是否在计算，不能保证最终成功。

工作台默认只监听本机，不创建公网共享链接。首次使用仍需按上文完成模型授权；端口被占用时可用 `webui.py --port 7861`。

## 命令行用法

```powershell
# 不提供样本，匿名编号；语言未知时省略 --language
.\.venv\Scripts\python.exe voiceprep.py 'D:\Media\dialogue.mp4' '.\output\dialogue' --language zh

# 可重复提供角色样本；同名样本会用于同一个角色
.\.venv\Scripts\python.exe voiceprep.py 'D:\Media\dialogue.wav' '.\output\roles' --role '主角=D:\Media\role.wav' --remove-background

# HLS 直播采集 120 秒后处理
.\.venv\Scripts\python.exe voiceprep.py 'https://example.com/live.m3u8' '.\output\live' --duration 120
```

- 支持 FFmpeg 可解码的本地文件，以及 HTTP(S) 直链 / HLS / DASH、RTMP(S)、RTSP(S)。直播请设置 `--duration`；RTMP、RTSP 强制要求。不是网页播放器地址解析器，不处理 DRM，也不做边录边出结果。多音轨用 `--audio-track` 选择，从 `0` 开始。
- 角色样本应为同一人的干净录音，建议 5–15 秒（至少检测到 3 秒单人语音）；自动匹配有误时可调高 `--match-threshold` 或 `--match-margin`。已知人数可加 `--speakers`；编号不跨任务保持。
- `--remove-background` 通过 [GPT-SoVITS 工具目录](../../AI/GPT-SoVITS/tools/uvr5) 的 UVR5 HP2 处理，需要该库独立的 Python 环境和 `tools\uvr5\uvr5_weights\HP2_all_vocals.pth`。默认查找 `D:\AI\GPT-SoVITS\runtime\python.exe`，可用 `--gpt-root`、`--gpt-python` 修改。UVR5 会将音轨转换为 44.1 kHz 双声道进行分离，可能损伤音色或残留配乐；干净录音建议关闭。它不负责拆分重叠人声。
- 每项任务用新的输出目录；成功后才发布目录。模型访问检查会先完成，不通过时不会创建任务临时目录。Windows 临时文件被占用时会短暂重试清理；如果仍失败，详细日志会标出保留的目录和原始处理错误。长视频的离线分析仍需要较多内存和磁盘空间。

## 输出与交接

- `source.wav` 是未降噪的原速率、原声道浮点 PCM；避免有损重编码。仅模型分析使用 16 kHz 单声道。开启 UVR5 时另存 `vocals.wav`，切片来自该人声轨，否则直接从 `source.wav` 按采样点切出，不改增益。导出的时间戳相对于抽取的音轨起点。
- `speakers\speaker_NNN\` 中按句保存 WAV，例如 `你好__000001.wav`。默认自动识别语言，支持中文、英语和日语，也可以在 WebUI 或用 `--language zh`、`--language en`、`--language ja` 固定语言。自动识别以单人语音区间为单位，同一区间里频繁切换语言时可能误判。
- 句界综合词级时间戳、句末标点和停顿判断。句尾优先落在安静处，必要时在安全边界内多保留最多 0.30 秒，不跨到已检测的其他说话人或重叠区间。过长的单人口播先在较安静的位置分段转写；模型漏标或漏检时，切分可能不完全等于实际句界。
- 文件名尽量使用完整转写，清理 Windows 不允许的字符，加序号防重名；超过 Windows 路径长度时以 `…` 标记省略，完整转写仍保存在清单里。无可靠转写的回退片段用 `未识别语句` 命名。不足 1 秒的句子可试听但不纳入 GPT-SoVITS 训练清单。
- `manifest.json` 包含每段的时间、角色或编号、匹配分数、转写和训练资格。它也列出每人的推理参考片段，路径相对于输出目录。没有符合长度和质量条件的候选时，相应字段为 `null`，不会用不合格片段补齐。
- **GPT-SoVITS**：每个合格说话人各有 `gpt_sovits.list`，可直接填到 WebUI 的训练数据标注文件字段。仅纳入支持的语言且通过转写/振幅筛查的片段。列表内为绝对路径，移动任务目录后需要更新路径。推理可使用清单中的 `ref_audio_path`、`prompt_lang` 和 `prompt_text`。
- **IndexTTS**：使用 `index_tts.spk_audio_prompt` 作为 `IndexTTS2.infer` 的参考音频，无需先训练。推理时把相对路径解析成绝对路径，或在对应 WebUI 直接选中该文件。
