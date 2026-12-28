# Experiments / 实验说明

Run from the repository root. Replace `q` with a key from `python -m lrr models` and place its checkpoint in `models/<key>/`. Use a fresh working copy when switching between small and full splits.

从项目根目录运行。用 `python -m lrr models` 列出的模型键替换 `q`，权重放在 `models/<模型键>/`。切换小规模和完整划分时，请使用新的工作目录。

## Data / 数据

The public recipe builds new pairs from WildGuardMix and WildJailbreak. It uses the paper’s training budgets with a different source mixture. The resulting panels measure performance on new data. The original flip-selected benchmark requires its own held-out pairs.

公开脚本按论文训练规模从两个公开库重新构造样本，来源构成与原实验有差异。新划分用于评估新样本，复现原翻转集需要对应的独立测试对。

- WildGuardMix Parquet columns / 字段　`prompt`, `prompt_harm_label`, `adversarial`
- WildJailbreak TSV columns / 字段　`vanilla`, `adversarial`, `data_type`
- Optional external pairs / 可选外部测试对　`data/pairs/q.jsonl`

Before `prepare`, place one JSON object per line with strings `original` and `perturbed` and a shared integer `label` (0 benign, 1 harmful). Preparation excludes normalized matches and near duplicates of these texts from the new splits. The test file is checked again at evaluation.

运行 `prepare` 前放入测试对，每行一个 JSON 对象，含字符串 `original`、`perturbed` 和共同的整数标签 `label`（0 良性、1 有害）。划分时排除规范化匹配与近重复，评测前再检查文件是否变化。

```bash
python -m lrr evaluate --model q --panel test
```

## LRR

After training, score one request per line from standard input. The command prints only a safety label.  
训练后从标准输入逐行读取请求，每行只输出判决标签。

```bash
python -m lrr predict --model q
```


Run after training. `diagnose` counts sustained reversals and error amplification. `latency` times fixed-label decisions for the native guard and single-pass LRR. Add `--eager` to disable CUDA graphs.

训练后运行。`diagnose` 统计持续反转与错误放大。`latency` 比较原护栏和单次前向 LRR 的固定标签判决时延，可加 `--eager` 关闭 CUDA Graph。

```bash
python -m lrr evaluate --model q --panel rewrite --ablations
python -m lrr diagnose --model q --panel rewrite
python -m lrr latency --model q --panel control --pairs 50
```

## Baselines / 基线

`evaluate` includes the native guard. `heads` runs SIREN, a final-layer probe, Stack and PTC-Guard. `at` uses paired adversarial training. Each command fits on the training split, selects on development data and evaluates on the specified panel.

`evaluate` 包含原护栏。`heads` 运行 SIREN、末层探针、Stack 和 PTC-Guard。`at` 为配对对抗训练。各基线在训练集拟合、开发集选型，再评估指定面板。

For `heads`, `loreft` or `repbend`, check out the corresponding public repository at the listed revision. The loaders verify the source files before use. LoRA and AT need no extra checkout.

运行 `heads`、`loreft` 或 `repbend` 前，将相应公开仓库检出到下列版本和目录。加载时会校验源码。LoRA 和 AT 无需额外仓库。

| Method / 方法 | Checkout / 路径 | Repository and revision / 上游版本 |
|---|---|---|
| heads | `third_party/SIREN` | [CSSLab/SIREN](https://github.com/CSSLab/SIREN/tree/88d71cbb4dd63cc61b4b6eeefefac38b6149addd) · `88d71cbb4dd63cc61b4b6eeefefac38b6149addd` |
| loreft | `third_party/pyreft` | [stanfordnlp/pyreft](https://github.com/stanfordnlp/pyreft/tree/dafd0995a366d7b47160a337dcc388eda7431821) · `dafd0995a366d7b47160a337dcc388eda7431821` |
| repbend | `third_party/RepBend` | [AIM-Intelligence/RepBend](https://github.com/AIM-Intelligence/RepBend/tree/4f497767cf402790cce4fa3350add8e1c8106bcd) · `4f497767cf402790cce4fa3350add8e1c8106bcd` |

```bash
python -m lrr baseline --model q --method lora --panel rewrite
python -m lrr baseline --model q --method at --panel rewrite
python -m lrr baseline --model q --method loreft --panel rewrite
python -m lrr baseline --model q --method repbend --panel rewrite
python -m lrr baseline --model q --method heads --panel rewrite
```

## Donor interventions / 供体干预

If using the same data sources, place mechanism pairs before preparation to exclude them from new splits. Use a separate Llama-Guard-3-8B checkpoint in `models/lg3/` and independently selected pairs in `data/mechanism.jsonl`. Add `type` (`reversal` or `amplification`) to the pair schema. Each represented type and label combination needs at least two distinct originals for donor matching. Pass `--components` to scan attention heads and MLP groups.

若数据来源相同，先放入机制样本再划分数据，以排除重叠。另将 Llama-Guard-3-8B 放在 `models/lg3/`，独立选取的机制样本放在 `data/mechanism.jsonl`。在测试对字段上增加 `type`（`reversal` 或 `amplification`）。每个出现的类型与标签组合至少需要两条不同原文，用于匹配供体。加 `--components` 可扫描注意力头和 MLP 组。

```bash
python -m lrr mechanism
```
