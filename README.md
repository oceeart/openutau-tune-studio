# OU-Tune Studio (OpenUtau 调教助手)

专为 **OpenUtau + DiffSinger（中文 / 日语）** 打造的本地 Web 辅助调教工作台，将重复性机械调教（批量提前/收紧声母、中文多音字排雷、智能防哮喘换气、原唱波形叠底与响度拓印、分段唱腔笔刷）浓缩为可视化一键操作，并与 OpenUtau 保持双屏热重载联动。

## 核心功能

- **全曲排雷体检**：自动检测中文多音字、声库缺字、易吞字、音符重叠与超音域，支持卡片内一键切换多音字拼音。
- **声母批量对齐**：
  - **一键学习已手调**：统计你已手调音符的句首/连音偏移习惯，保护已调音符并一键推广到全曲。
  - **跨工程声库档案**：将调好的工程手感保存为声库档案，新歌按 BPM 自动换算套用。
  - **音频 / TextGrid 辅助对齐**：支持从人声或 TextGrid 辅助分析辅音起音。
- **原唱波形叠底 & 响度拓印**：拖入干声波形叠画在钢琴卷帘背景，对齐偏移后一键将原唱强弱呼吸感映射写入 `DYN` / `VOIC` / `BREC`。
- **分段唱腔笔刷 & 曲线后处理**：框选段落一键写入副歌爆发、扎实强混、假声气唱、句尾泄气、拍点律动、自然尾颤，以及曲线平滑与幅度缩放。
- **自动声库体检**：自动读取本机 OpenUtau 声库的 `dsconfig.yaml` / `dsdict*.yaml`，按声库实际支持的参数自适应高亮与替代曲线。
- **安全保存与双屏联动**：原地保存前自动在 `.ou_tune_backups/` 创建时间戳备份，支持 30 步撤销/重做与 OpenUtau 外部修改自动检测重载。
- **`dsdur` ONNX 辅音时长修复工具**：附带 `fix_dsdur_onnx.py` 命令行工具，支持按声库修补/一键还原 `dsdur` 模型。

## 快速开始

### 1. 环境要求
- Python 3.10+
- 现代浏览器（Chrome / Edge / Firefox）

### 2. 安装依赖
```bash
pip install -r requirements.txt
```
> 核心功能仅需 `numpy` 和 `PyYAML`；安装 `pypinyin` 可启用中文多音字与拼音增强；安装 `onnx` 和 `onnxruntime` 可启用 `fix_dsdur_onnx.py` 和音频辅音对齐。

### 3. 启动工作台
- **Windows**：直接双击 `启动_OpenUtau调教助手.bat`
- **命令行（Windows / macOS / Linux）**：
  ```bash
  python server.py
  ```
启动后会自动打开 `http://127.0.0.1:18765`。

### 可选环境变量与参数
- `OPENUTAU_SINGERS_DIR`：如果你的 OpenUtau 声库安装在自定义目录，可将该环境变量指向 `Singers` 目录（支持多个路径以系统分隔符拼接）。
- `python server.py --port 18765 --open-file path/to/song.ustx`：指定端口或启动时直接打开工程。
- `python fix_dsdur_onnx.py --singer path/to/voicebank --lang auto`：为指定 DiffSinger 声库修补 `dsdur` 模型（加 `--restore` 可还原备份）。

## 详细使用教程

完整 5 步调教流程与快捷键说明请见 [使用教程.md](使用教程.md)。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
