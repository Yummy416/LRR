# LRR · Late-layer Residual Repair

[![arXiv 2612.45942](https://img.shields.io/badge/arXiv-2612.45942-b31b1b.svg)](https://arxiv.org/abs/2612.45942)

[中文](README.zh-CN.md) · [Additional experiments](docs/experiments.md)

A guardrail can recognize risk in its middle layers and still reverse the decision later. LRR learns a shared risk direction from labeled pairs. At inference it reads three late layers in one pass, bounds the residual update, and leaves the final decision to the frozen guardrail’s own output head.

## Quick start

Use Python 3.12 and a CUDA GPU with BF16 support. Run commands from this directory.

```bash
python -m pip install -r requirements.txt
python -m lrr models
```

Download the files from their publishers under the applicable terms. Model IDs are listed by the second command. For the smallest Qwen example, use these paths.

| Input | Location |
|---|---|
| `Qwen/Qwen3Guard-Gen-0.6B` including tokenizer and safetensors | `models/q/` |
| `allenai/wildguardmix` training file `wildguard_train.parquet` | `data/wg.parquet` |
| `allenai/wildjailbreak` training file `train.tsv` | `data/wj.tsv` |

```bash
python -m lrr prepare
python -m lrr train --model q
python -m lrr evaluate --model q --panel rewrite
python -m lrr evaluate --model q --panel control
```

Use `prepare --small` instead of `prepare` for a quick check. Preparation creates fresh, disjoint splits in `work/`. The rewrite panel uses paired rewrites. The control panel uses surface edits. Evaluation reports pair accuracy (both texts correct) at zero and after calibration on separate benign inputs.

The paper’s exact test pairs, trained weights and run outputs are excluded. To evaluate your own pairs, add them **before preparation** as described in the [experiment guide](docs/experiments.md).

## Paper

*Why Do LLM Guardrails Overturn Correct Decisions? Diagnosing and Repairing Late-Layer Errors*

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
