# LRR · 后层残差修复

[![arXiv 2612.45942](https://img.shields.io/badge/arXiv-2612.45942-b31b1b.svg)](https://arxiv.org/abs/2612.45942)

[English](README.md) · [更多实验](docs/experiments.md)

护栏在中间层已经识别出风险，后层却可能推翻正确判断。LRR 从有标签的文本对中学习共享风险方向。推理时只需当前输入，在一次前向中读取三个后层的状态，限幅修正残差，最终由冻结护栏的原生输出头给出判决。

## 快速开始

使用 Python 3.12 和支持 BF16 的 CUDA 显卡，在项目根目录运行。

```bash
python -m pip install -r requirements.txt
python -m lrr models
```

请按各发布方的使用条款获取文件。第二条命令列出模型标识。以最小的 Qwen 模型为例，文件位置如下。

| 输入 | 放置位置 |
|---|---|
| `Qwen/Qwen3Guard-Gen-0.6B`，含分词器及 safetensors 权重 | `models/q/` |
| `allenai/wildguardmix` 的训练文件 `wildguard_train.parquet` | `data/wg.parquet` |
| `allenai/wildjailbreak` 的训练文件 `train.tsv` | `data/wj.tsv` |

```bash
python -m lrr prepare
python -m lrr train --model q
python -m lrr evaluate --model q --panel rewrite
python -m lrr evaluate --model q --panel control
```

快速检查时，将第一条命令中的 `prepare` 换成 `prepare --small`。脚本在 `work/` 下重新划分互不重叠的数据。`rewrite` 评测真实改写，`control` 评测表面扰动。两者均报告零阈值和独立良性样本校准后的配对全对率，即原文与扰动文都判对的比例。

代码包不含论文原测试对、训练权重或运行结果。使用自己的测试对时，请在**划分数据前**按[实验说明](docs/experiments.md)放好文件。

## 论文

《大模型护栏为何推翻正确判断？后层错误的定位与修复》

[arXiv:2612.45942](https://arxiv.org/abs/2612.45942)

```bibtex
@misc{lv2026llmguardrailsoverturncorrect,
      title={Why Do LLM Guardrails Overturn Correct Decisions? Diagnosing and Repairing Late-Layer Errors},
      author={Lijia Lv and Mengyang Chen and Yuanshu Zhao and Guan Wang and Xuehai Tang and Jizhong Han and Songlin Hu},
      year={2026},
      eprint={2612.45942},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.45942},
}
```
