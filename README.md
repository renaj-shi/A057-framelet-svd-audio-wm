# A057：Framelet-SVD 音频水印

本项目参考 Framelet 变换和奇异值分解（SVD）实现音频水印原型。文中实现状态、实验结果和限制以本仓库代码及记录为准。

## 1. 小组与项目

| 信息               | 本组填写                                                                                                                 |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------ |
| 组号               | A057                                                                                                                     |
| 选题名称           | *An Adaptive Embedding Approach for High Imperceptible and Robust Audio Watermarking Using Framelet Transform and SVD* |
| 成员               | 石江南，GitHub 用户名 [renaj-shi](https://github.com/renaj-shi)                                                           |
| 方法 ID            | `framelet_svd_audio`                                                                                                   |
| 本组仓库与提交分支 | [renaj-shi/A057-framelet-svd-audio-wm](https://github.com/renaj-shi/A057-framelet-svd-audio-wm)，`main`                 |

项目提供基于 Framelet 和 SVD 的 WAV 水印嵌入与非盲提取示例。当前平台接口采用固定嵌入强度、随机二值水印并处理全部帧，主要用于本机演示和算法实验，不等同于论文完整自适应方案。

## 2. 论文与代码来源

- **论文**：Kasetty Praveen Kumar、Aniruddha Kanhe，*An Adaptive Embedding Approach for High Imperceptible and Robust Audio Watermarking Using Framelet Transform and SVD*，2023，[DOI: 10.1007/s00034-023-02382-7](https://doi.org/10.1007/s00034-023-02382-7)。
- **平台前端来源**：[algorithm_research_frontend](https://github.com/lym-lab/algorithm_research_frontend)。本仓库未记录固定的上游提交版本。
- **本组算法代码**：[algorithms/framelet_svd_audio_wm](algorithms/framelet_svd_audio_wm)，平台方法配置：[framelet_svd_audio.json](public/methods/framelet_svd_audio.json)。
- **许可证与引用**：仓库未提供单独的 LICENSE 文件。使用第三方依赖或平台代码时，请分别遵守其上游许可；学术引用请引用上述论文及所用数据集的发布方说明。

## 3. 本组实现内容

算法代码使用低频 Framelet 系数、4×4 矩阵和 SVD 嵌入重复二值水印，并支持依赖辅助数据的非盲提取。项目还包含攻击模拟、SNR/BER 计算、实验脚本和 alpha 搜索；平台服务负责 WAV 输入、参数校验、水印处理及结果下载。

| 功能                                          | 完成状态         | 实现位置与验证方式                                                                                                                  |
| --------------------------------------------- | ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Framelet-SVD 水印嵌入与非盲提取               | 已实现           | `algorithms/framelet_svd_audio_wm/src/framelet_svd_audio_wm/`；Python 单元测试见 `algorithms/framelet_svd_audio_wm/tests/unit/` |
| 本机 HTTP 演示服务                            | 已实现           | `algorithms/framelet_svd_audio_wm/service.py`；前端方法配置见 `public/methods/framelet_svd_audio.json`                          |
| 攻击、SNR/BER 与实验脚本                      | 已实现           | `algorithms/framelet_svd_audio_wm/experiments/`、`scripts/`                                                                     |
| 论文中的完整自适应流程及浊音帧方案            | 未由平台接口实现 | 平台使用固定 alpha 和全帧嵌入，不进行自适应搜索                                                                                     |
| 与论文工具校准的 Framelet 实现和音乐 ODG 评估 | 尚未完成         | 详见[实验记录](algorithms/framelet_svd_audio_wm/EXPERIMENTS.md)                                                                      |

## 4. 输入、输出与参数

平台服务接受单个 PCM 或浮点 WAV 文件，最大 5 MB，时长 0.2–30 秒，采样率 8–48 kHz。支持单声道或双声道；双声道会取平均转换为单声道。音频需为有限采样值且峰值不超过 `[-1, 1]`，不能为全静音。

| 输入字段  | 素材类型与格式 | 必填 | 限制与说明                                                         |
| --------- | -------------- | ---- | ------------------------------------------------------------------ |
| `audio` | WAV 音频       | 是   | PCM 或浮点 WAV；文件不超过 5 MB，时长 0.2–30 秒，采样率 8–48 kHz |

| 参数字段         | 类型 | 默认值与范围                                           | 作用                                                       |
| ---------------- | ---- | ------------------------------------------------------ | ---------------------------------------------------------- |
| `alpha`        | 数值 | 默认 `0.05`；`0.001–0.3`                          | 固定嵌入强度；接口不执行自适应优化                         |
| `frame_length` | 选项 | 默认 `512`；可选 `128`、`256`、`512`、`1024` | 每帧采样点数                                               |
| `payload_bits` | 整数 | 默认 `12`；`1–900`                                | 随机循环水印的位数，不是比特率；音频帧数须足以容纳完整水印 |
| `seed`         | 整数 | 默认 `2026`；`0–2147483647`                       | 随机水印种子                                               |

| 输出           | 文件类型         | 含义                                                                                  |
| -------------- | ---------------- | ------------------------------------------------------------------------------------- |
| 水印音频       | WAV（32 位浮点） | 嵌入水印后的音频；若峰值超过 `[-1, 1]`，服务会报错而不自动削波                      |
| 指标与提取报告 | JSON             | 含 SNR、无攻击 BER、水印位及 Base64 编码的 NPZ 辅助数据；非盲提取需要此数据和水印音频 |

提取判决门限使用 `alpha / 2`，这是本接口的实现选择。方法 ID、输入和参数配置见[方法配置](public/methods/framelet_svd_audio.json)。

## 5. 环境与安装

- **操作系统**：提供 Windows PowerShell 命令；其他系统可按相同依赖自行调整路径。
- **运行环境**：Python 3.10+、Node.js 22+；仅需 CPU，不要求 GPU 或 CUDA。
- **Python 依赖**：见 [`requirements.txt`](algorithms/framelet_svd_audio_wm/requirements.txt)，包括 Flask、NumPy、SciPy、Pandas 和 pytest。
- **前端依赖**：由根目录 `package.json` 管理。
- **资源要求**：未测定或规定最低内存、CPU 型号要求。

在仓库根目录打开 PowerShell，创建虚拟环境并安装 Python 依赖：

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r algorithms\framelet_svd_audio_wm\requirements.txt
```

前端依赖在首次启动前安装：

```powershell
npm install --no-package-lock
```

NOIZEUS、USAC 样本、FFmpeg 和 PESQ 均非平台演示服务的必需依赖；若运行对应实验，请先阅读[数据说明](algorithms/framelet_svd_audio_wm/DATASETS.md)及[实验记录](algorithms/framelet_svd_audio_wm/EXPERIMENTS.md)。

## 6. 启动与运行

1. 在第一个 PowerShell 窗口，从仓库根目录启动算法服务：

   ```powershell
   .\.venv\Scripts\python.exe algorithms\framelet_svd_audio_wm\service.py
   ```

   服务监听 `http://127.0.0.1:8765`，处理接口为 `http://127.0.0.1:8765/process`。服务仅允许本机访问，不要直接部署到公网。
2. 保持服务运行，在第二个 PowerShell 窗口启动前端：

   ```powershell
   npm run dev
   ```

   打开终端打印的本机地址（默认端口 `5173`），在“方法集合”中选择 **Framelet-SVD 音频水印**。服务只允许来自本机 `5173`/`4173` 端口的前端来源；HTTPS 页面不能直接访问该 HTTP 服务。
3. 点击“用样例试一试”载入平台合成音，或上传符合要求的 WAV。默认参数为 `alpha=0.05`、帧长 `512`、水印长度 `12` 位、种子 `2026`，然后点击“开始处理”。
4. 处理完成后，试听或下载水印 WAV，并下载 JSON 报告。报告中的辅助矩阵以 Base64 NPZ 形式提供，非盲提取时须一并保存。

服务不会自动启动前端或自动关闭。结果暂存在服务进程内存中，最多保留一小时、同时最多缓存 16 次结果；重启服务后缓存清空。临时提取数据会在处理后清理。取消浏览器等待不保证停止服务端计算。

## 7. 样例与实际结果

| 样例               | 输入链接                                       | 输出链接                                                     | 参数                                               | 观察重点                                                                                  |
| ------------------ | ---------------------------------------------- | ------------------------------------------------------------ | -------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| 平台合成音水印示例 | [原始合成音](public/samples/audio_original.wav) | [水印音频](public/samples/framelet_svd_audio/watermarked.wav) | `alpha=0.05`，帧长 `512`，12 位，种子 `2026` | 此仓库提供的样例输出 SNR 约 24.28 dB，无攻击 BER 为 0；该合成样例不代表真实语音或音乐效果 |

此外，项目曾对 NOIZEUS 干净语音和本地 USAC 替代音乐样本运行近似实验。NOIZEUS 30 条语音实验平均 PESQ 为 3.739、平均 SNR 为 18.269 dB；五段 USAC 替代音乐样本平均 SNR 为 31.051 dB。它们不是严格论文复现：Framelet 实现和实验条件存在差异，USAC 样本并非论文原始文件，真实音乐 ODG 未测量。实验细节见[实验汇总](algorithms/framelet_svd_audio_wm/EXPERIMENTS.md)，数据来源与限制见[数据说明](algorithms/framelet_svd_audio_wm/DATASETS.md)。

## 8. 验证与已知限制

- **本次文档修改的验证**：已执行 `git diff --check`；本次没有运行代码测试或前端构建。
- **可执行的测试命令**（从仓库根目录运行）：

  ```powershell
  cd algorithms\framelet_svd_audio_wm
  ..\..\.venv\Scripts\python.exe -m pytest -q
  cd ..\..
  npm test
  npm run build
  ```
- **接口可用性**：算法服务为本机演示服务；只有在本地启动服务和前端后才能使用，未提供公网接口。
- **已知限制**：平台接口使用固定 alpha、随机二值水印和全帧嵌入，不包含论文自适应搜索或浊音帧方案。提取是非盲的，需要 JSON 报告中的辅助矩阵。项目 Framelet 滤波器及边界处理尚未与论文工具逐项校准，平台接口不测量 PESQ、ODG 等感知指标。
- **结果解释**：实验结果和样例不能直接视为论文结果，不保证不可感知性、版权确权或安全性。原始数据库、论文全文和用户音频不随仓库发布；请按各自许可获取和使用数据。
- **运行注意**：不要在不可信网站或共享机器上运行本机服务。外网部署前需另行设计认证、隔离和资源限制；浏览器取消请求不保证中止服务端计算。

## 9. 附加文档

- [平台使用说明](docs/使用说明.md)
- [算法接入规范](docs/算法接入规范.md)
- [算法提交指南](docs/算法提交指南.md)
- [接入自查清单](docs/接入自查清单.md)
- [实验汇总](algorithms/framelet_svd_audio_wm/EXPERIMENTS.md)
- [实验数据说明](algorithms/framelet_svd_audio_wm/DATASETS.md)
- [小组 README 模板](docs/小组README模板.md)
