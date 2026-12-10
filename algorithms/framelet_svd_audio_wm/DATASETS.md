# 实验数据

数据集不随代码发布，使用和分发须遵守各自许可。

- **NOIZEUS**：30 条 8 kHz 干净语音，来自 [NOIZEUS 发布方页面](https://ecs.utdallas.edu/loizou/speech/noizeus/)。本项目曾使用其中的干净语音；请遵守发布方研究使用和引用要求。
- **USAC 替代样本**：本地选用 [VoiceAge 样本页面](https://www.voiceage.com/Audio-Samples-AMR-WB.html) Music 分类的 Chorus、Classical、Jazz、Pop1、Pop2 Stereo/Orig；本地文件经检查是 48 kHz、16 位单声道，无法确认与论文选用文件完全一致。
- 论文还使用 Audio Steganalysis 和 TIMIT；本项目尚未运行这两个数据库的完整实验。

实验音频的 SHA-256 及每段结果见[实验汇总](EXPERIMENTS.md)；这些原始路径是实验运行时的历史记录，不代表本仓库包含对应数据。仓库的前端演示样例是平台自生成的合成音频，不使用上述数据库。
