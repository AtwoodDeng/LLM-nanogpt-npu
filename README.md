# LLM-nanogpt-npu

AtwoodDeng 的 NanoGPT 训练与测试项目，用于在昇腾 NPU 上复现训练基线、测试不同修改，并记录验证损失、吞吐、内存占用和训练耗时。

本项目基于 [SLAI/modded-nanogpt-npu](https://atomgit.com/SLAI/modded-nanogpt-npu) 开展个人实验，**不是从零实现的模型，也不是官方竞速排行榜**。仓库继承的历史源码、日志和成绩属于上游项目及其贡献者，不代表本人的训练结果。

- 个人仓库：[AtwoodDeng/LLM-nanogpt-npu](https://github.com/AtwoodDeng/LLM-nanogpt-npu)
- 导入的上游提交：`2a69b9fa658ebb6fac63470c0693d3b14bf94058`
- 当前阶段：已导入上游代码并完成本地静态检查；个人训练成绩尚未整理发布。

## 训练与测试目标

1. 选定并复现一个 NPU 基线，记录代码版本、环境和训练配置。
2. 适配实际可用的设备数量，检查全局 batch、梯度累积和分布式评估。
3. 每次引入一个主要修改，对比相同训练预算下的验证损失，以及达到相同损失所需的时间。
4. 对有效修改进行重复测试，保留日志、配置和失败实验的结论。

上游短赛道以 FineWeb 验证集交叉熵损失不高于 3.28 为目标。本项目将其作为参考；只有数据、评估与计时条件一致时，才进行相应比较。不同硬件上的耗时不直接等同于算法加速比。

## 代码入口

| 内容 | 位置 | 用途 |
| --- | --- | --- |
| 基础 NPU 版本 | [record 001](<records/track_1_short_npu/record_001_llmc_baseline/source/train_gpt2.py>) | 阅读模型、AdamW、数据加载和训练循环，作为基线候选 |
| 优化版参考 | [record 50](<records/track_1_short_npu/record_050_cautious_wd_adam_optimized/source/train_gpy.py>) | 研究已有的 NPU 优化；不是未经优化的原版 |
| record 50 启动入口 | [run.sh](<records/track_1_short_npu/record_050_cautious_wd_adam_optimized/run.sh>) | 检查环境加载与进程数量 |
| NPU 历史记录 | [NPU records](<records/track_1_short_npu/>) | 上游移植版本及其历史日志 |
| GPU 历史记录 | [GPU records](<records/track_1_short/>) | 上游算法演进参考，不作为 NPU 启动说明 |
| 顶层训练快照 | [train_gpt.py](<train_gpt.py>) | 上游保留的 NPU 训练快照，不等同于 record 001 |
| Python 依赖说明 | [requirements.txt](<requirements.txt>) | 项目级依赖及参考运行环境 |

record 001 是该上游仓库的 llm.c baseline NPU 实现，已经包含 RMSNorm 等设计，不是逐字不变的 Karpathy 原始 nanoGPT。实验记录需写明实际采用的版本和已有设计。

## 运行环境

当前课程环境的参考配置如下，实际训练时应将运行节点上的版本记录到实验日志中：

| 项目 | 参考配置 |
| --- | --- |
| 训练系统 | Linux / Ascend NPU 环境 |
| Python | 3.10 |
| PyTorch | 2.7.1 |
| torch-npu | 2.7.1.post2 |
| CANN | 8.5.0 |
| 数据 | FineWeb token 分片，使用已准备的数据目录 |

Windows 本地用于代码阅读、编辑和 Git 管理，不用于直接执行 Ascend NPU 训练。不要照搬历史 GPU 文档中的 CUDA PyTorch、NCCL 或 NVIDIA 专用算子安装命令覆盖 NPU 环境。

上游 NPU 成绩使用 8 张 Ascend 910C 物理卡，共 16 个 die / 16 个训练进程。课程平台的 4 张物理卡对应 8 个 die；启动进程数应以平台实际分配的可见设备为准，不能混淆物理卡数与进程数。

## 开始实验前

克隆本仓库：

```bash
git clone https://github.com/AtwoodDeng/LLM-nanogpt-npu.git
cd LLM-nanogpt-npu
```

以下是运行前检查清单，**不是已经适配完成的一键训练流程**：

- 激活已准备的 Python / torch-npu 环境，并加载实际安装位置的 CANN 环境脚本。
- 准备 FineWeb 训练与验证分片；仓库不包含训练数据。确认分片格式、tokenizer 和 train/val 划分一致。
- 检查所选 record 如何解释 `DATA_PATH`。record 001 会在该路径下追加 `data/fineweb10B/`，不能直接把分片目录作为它的 `DATA_PATH`。
- 根据分配的 die 数设置训练进程数，并核对全局 batch、训练 token 数和验证 token 数。
- 先做短步数正确性测试，再进行完整训练和性能测量。
- 数据、模型权重、大型性能分析输出和个人凭据不提交到 Git。

### 已知待适配项

**record 001：**

- 当前固定 `B=32`、`T=1024`、全局 batch 为 `524288` tokens，并断言 `B × T × world_size` 等于该值，因此原配置要求 16 个进程。改成 8 个进程不能只修改启动参数，需要同步处理 batch 或梯度累积。
- 当前验证 loss 未跨 rank 汇总，建立个人对照基线前需要修正并重新测量。
- 默认数据路径是上游机器路径，需要配置 `DATA_PATH`；日志与指标可通过 `OUTPUT_DIR` 指定位置。
- 尚无完整的 checkpoint 保存与断点续训流程。

**record 50 优化版：**

- [启动脚本](<records/track_1_short_npu/record_050_cautious_wd_adam_optimized/run.sh>)默认使用 16 个进程。
- [环境脚本](<records/track_1_short_npu/record_050_cautious_wd_adam_optimized/source/env.sh>)引用上游 CANN 路径，需要按实际环境调整。
- 随附自定义算子二进制不代表它与所有节点兼容。必要时使用[构建脚本](<records/track_1_short_npu/record_050_cautious_wd_adam_optimized/source/custom_op/fused_softcap_ce/build.sh>)重新编译，并先修改其中硬编码的 Conda / CANN 路径。
- 环境脚本在算子库缺失时会报错退出，不会自动执行编译。

上述事项目前是检查发现与后续工作，不表示代码已完成修复。

## 个人实验记录

**暂未发布个人完整训练结果。** 下表只记录本人运行的实验；上游历史日志不填入此表作为个人成绩。

| 实验编号 | 基线 / commit | 修改内容 | 物理卡 / die | 训练 tokens | 验证 loss | 训练耗时 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 待建立 | 待固定 | 基线复现 | 待记录 | — | — | — | 待运行并记录 |

每次实验至少保存：

- Git commit、随机种子、软件版本、硬件与进程数量。
- 模型配置、序列长度、micro-batch、梯度累积、全局 batch 和训练 token 数。
- 训练与验证数据版本、验证 token 数、跨进程指标汇总方式。
- 验证 loss、吞吐、峰值内存、训练耗时，以及单独记录的编译 / warmup 时间。
- 启动命令、日志位置和结论；涉及算法变化时进行多个随机种子的重复实验。

平台适配、正确性修正和算法优化应分开提交，避免把评估方式变化误认为模型收益。

## 原项目引用与致谢

本项目的来源关系为：

```text
karpathy/nanoGPT
    → karpathy/llm.c 的 PyTorch 训练实现
    → KellerJordan/modded-nanogpt
    → SLAI/modded-nanogpt-npu
    → AtwoodDeng/LLM-nanogpt-npu（本仓库的个人训练与测试）
```

| 项目 / 资源 | 来源与贡献 |
| --- | --- |
| [SLAI/modded-nanogpt-npu](https://atomgit.com/SLAI/modded-nanogpt-npu) | 本仓库的直接上游，提供 Ascend NPU 移植、优化实现和历史训练记录 |
| [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) | NanoGPT speedrun、算法改进、基准规则及社区贡献 |
| [karpathy/llm.c](https://github.com/karpathy/llm.c) | GPT-2 复现和 PyTorch 训练代码来源之一 |
| [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | 原始简洁 GPT 训练实现 |
| [KellerJordan/Muon](https://github.com/KellerJordan/Muon) | Muon 优化器及相关说明 |
| [NPU_optimal_reference_skills](https://github.com/YChen-zzz/NPU_optimal_reference_skills) | 上游 README 标注的 NPU 优化参考资源 |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) / [论文](https://arxiv.org/abs/2406.17557) | 训练与验证数据来源 |

感谢上述项目作者与社区贡献者。继承的算法、算子、训练日志和历史成绩归原作者及贡献者；本人的新增工作以导入上游后的提交和个人实验记录为准。

导入时的完整上游 README、排行榜、贡献者名单和论文引用仍可在[固定版本的原始说明](https://github.com/AtwoodDeng/LLM-nanogpt-npu/blob/2a69b9fa658ebb6fac63470c0693d3b14bf94058/README.md)中查阅。

引用原始 modded-nanogpt 工作时，可使用上游提供的 BibTeX：

```bibtex
@misc{modded_nanogpt_2024,
  author       = {Keller Jordan and Jeremy Bernstein and Brendan Rappazzo and
                  @fernbear.bsky.social and Boza Vlado and You Jiacheng and
                  Franz Cesista and Braden Koszarsky and @Grad62304977},
  title        = {modded-nanogpt: Speedrunning the NanoGPT baseline},
  year         = {2024},
  url          = {https://github.com/KellerJordan/modded-nanogpt}
}
```

## 许可证

保留上游 [MIT License](<LICENSE>) 及其中的 `Copyright (c) 2024 Keller Jordan` 声明。修改项目名称或撰写个人实验说明不改变原代码的版权归属；再分发时应保留适用的版权和许可声明。
