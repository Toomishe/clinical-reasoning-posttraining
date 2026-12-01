# Clinical Reasoning Post-Training: SFT → GRPO with Verifiable Rewards

Post-training a small open-weight LLM (Qwen2.5-0.5B-Instruct) to answer biomedical research questions from PubMed
abstracts (yes / no / maybe) with a brief rationale, and measuring what each post-training stage changes.

## Approach

1. **Baseline**: prompted base model.
2. **Supervised fine-tuning (SFT)** with LoRA on 2,000 weakly labeled PubMedQA examples (`pqa_artificial`), using the
   abstract's conclusion as the target rationale in a `<reasoning>…</reasoning><answer>…</answer>` format.
3. **Reinforcement learning with verifiable rewards (RLVR)**: GRPO with a fresh LoRA adapter on 500 expert-labeled
   questions (`pqa_labeled`). Rewards are programmatic and checkable:
   - **correctness**: 1.0 if the extracted answer matches the expert label
   - **format**: 0.2 if the output follows the required reasoning/answer structure
4. **Evaluation** on 500 held-out expert-labeled questions (no PubMed ID shared with any training split):
   accuracy, macro-F1, per-class recall (including the hard *maybe* class), format compliance, no-answer rate.

## Results

Held-out PubMedQA expert-labeled test set (n = 500), Qwen2.5-0.5B-Instruct, single T4 GPU, seed 42.

| model | accuracy | macro-F1 | recall (yes) | recall (no) | recall (maybe) | format compliance | no-answer rate |
|---|---|---|---|---|---|---|---|
| base (prompted) | 0.014 | 0.018 | 0.022 | 0.006 | 0.000 | 0.002 | 0.974 |
| SFT (LoRA) | 0.638 | 0.409 | 0.924 | 0.370 | 0.000 | 1.000 | 0.000 |
| SFT + GRPO | **0.682** | **0.469** | 0.822 | **0.659** | 0.000 | 0.998 | 0.002 |

**Findings**
- The prompted base model almost never produced the required answer format (97% no-answer), so its score mostly reflects instruction following, not knowledge.
- SFT taught the format (100% compliance) but over-predicted "yes" (recall 0.92 vs 0.37 for "no").
- GRPO with verifiable rewards improved accuracy by 4.4 points and macro-F1 by 0.06, mainly by fixing that bias: "no" recall rose from 0.37 to 0.66. Mean training reward rose from about 0.66 to 0.88 over 150 steps.
- No model ever predicted "maybe". SFT data contained only yes/no, and 150 GRPO steps weren't enough to learn the rare class; reward shaping or class-balanced sampling is the natural next step.

![GRPO training reward](grpo_reward.png)

## Run it

Open `clinical_reasoning_posttraining.ipynb` in Google Colab → Runtime → Change runtime type → GPU → Run all.
A T4 takes about 2–2.5 hours; an L4 or A100 is much faster. Stack: PyTorch, Hugging Face Transformers, TRL
(`SFTTrainer`, `GRPOTrainer`), PEFT (LoRA), Datasets.

## Limitations

- 0.5B parameters and short training runs; this demonstrates the post-training workflow rather than top-tier accuracy.
- `pqa_artificial` labels are heuristic, and it contains only yes/no; the *maybe* class is learned only during GRPO.
- PubMedQA is a research-QA benchmark, not clinical decision support; not for clinical use.

## Data

PubMedQA (Jin et al., 2019), loaded from the Hugging Face Hub (`qiaojin/PubMedQA`).
