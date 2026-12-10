# A057：Framelet-SVD 音频水印近似复现

基于 Framelet 变换和 SVD 的音频水印实验原型，并接入算法研究平台。论文：Kasetty Praveen Kumar、Aniruddha Kanhe，*An Adaptive Embedding Approach for High Imperceptible and Robust Audio Watermarking Using Framelet Transform and SVD*，2023，[DOI: 10.1007/s00034-023-02382-7](https://doi.org/10.1007/s00034-023-02382-7)。仓库编号为 A057；组号及成员分工待确认。

算法代码在 [algorithms/framelet_svd_audio_wm](algorithms/framelet_svd_audio_wm)，平台方法 ID 为 `framelet_svd_audio`，配置见[方法配置](public/methods/framelet_svd_audio.json)。前端来自 [algorithm_research_frontend](https://github.com/lym-lab/algorithm_research_frontend)；保留现有平台与示例，使用说明见[平台文档](docs/使用说明.md)。

## 已实现与限制

- 使用低频 Framelet 系数的 4×4 矩阵、SVD、重复二值水印及非盲提取；提供攻击、SNR、BER 和两级 alpha 搜索的实验代码。
- 平台接口为方便本机体验，**仅使用固定 alpha、随机水印和全帧嵌入**；并非语音浊音帧方案，也不执行自适应搜索或感知指标评估。提取依赖报告中的辅助矩阵，不是盲提取。
- 项目 Framelet 滤波器和边界未与论文工具逐项校准；音频结果不代表论文结果，也不提供版权确权、安全或不可感知性保证。
- 此前在 NOIZEUS 30 条干净语音上的近似实验，使用真实窄带 PESQ，两级搜索和 16 ms 帧，平均 PESQ 3.739；五个本地 USAC 替代样本使用固定 alpha 的音乐实验平均 SNR 31.051 dB。水印和工具与论文不同，且音乐真实 ODG 未测量。
- 原始数据库、论文全文及用户音频不随仓库发布；请按各自许可获取。NOIZEUS 与 USAC 替代样本的相关获取信息见[数据说明](algorithms/framelet_svd_audio_wm/DATASETS.md)。
- 完整实验条件、结果和差异见[实验汇总](algorithms/framelet_svd_audio_wm/EXPERIMENTS.md)。

## 安装和运行

需要 Python 3.10+、Node.js 22+ 和 CPU。以下为 Windows PowerShell 命令，从仓库根目录执行：

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r algorithms\framelet_svd_audio_wm\requirements.txt
.\.venv\Scripts\python.exe algorithms\framelet_svd_audio_wm\service.py
```

保持该窗口运行。服务监听 `http://127.0.0.1:8765`，仅供本机开发，不要直接部署到公网。在第二个 PowerShell 窗口运行：

```powershell
npm install --no-package-lock
npm run dev
```

打开终端打印的前端地址，在“方法集合”选择 **Framelet-SVD 音频水印**，可载入合成样例或上传自己的 WAV，点击处理后试听并下载结果。默认端口为 `5173`，服务仅允许本机 `5173`/`4173` 前端来源；HTTPS 页面不能直接访问 HTTP 服务。

## 输入、参数与输出

输入为单个 PCM 或浮点 WAV，最大 5 MB、0.2–30 秒、8–48 kHz，单声道或双声道；双声道按声道平均转为单声道。参数由前端填写：

| 参数 | 默认值 | 范围和含义 |
| --- | --- | --- |
| `alpha` | 0.05 | 0.001–0.3，固定嵌入强度 |
| `frame_length` | 512 | 128、256、512 或 1024 个采样点 |
| `payload_bits` | 12 | 1–900 位，随机循环水印长度，不是 bps |
| `seed` | 2026 | 0–2147483647，水印随机种子 |

服务返回 32 位浮点水印 WAV 和 JSON 报告，报告含 SNR、无攻击 BER、实际水印位及 Base64 编码的 NPZ 提取元数据；请同时下载两者。提取门限取 `alpha / 2`，是本接口选择。若输出峰值超过 1，服务会报错而非悄悄削波。

结果保存在服务进程内存中，最多保留一小时，重启服务后消失；过期项在下次存储或访问时清理，最多同时缓存 16 次结果。取消浏览器等待不保证停止服务端计算。请勿在不可信网站或共享机器上运行本机服务；若需外网部署，应另行设计认证、隔离和资源限制。

## 样例与验证

- [原始合成音](public/samples/audio_original.wav) → [实际水印输出](public/samples/framelet_svd_audio/watermarked.wav)，`alpha=0.05`、帧长 512、12 位、种子 2026；样例 SNR 约 24.28 dB，无攻击 BER 为 0。
- 验证命令：

```powershell
cd algorithms\framelet_svd_audio_wm
..\..\.venv\Scripts\python.exe -m pytest -q
cd ..\..
npm test
npm run build
```

平台不会自动启动 Python 服务；如果前端报告无法连接，请检查服务是否在运行。本项目样例使用平台自生成音频，不含用户录音。平台原有文档还包括[接口规范](docs/算法接入规范.md)、[提交指南](docs/算法提交指南.md)与[自查清单](docs/接入自查清单.md)。
