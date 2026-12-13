---
title: Homework 4 -- Solving Ukrainian Grade-5 Math Word Problems with Small LLMs
author: Adam Rudko
course: Artificial Intelligence · UCU 2026
date: 2026-12-12
---

The task was to train a local LLM to solve 5th grade ukrainian math problems. I used the following data:

| Split / Dataset | Rows | Skills | Purpose |
| - | - | - | - |
| `train.csv` (full) | 1,526 | 29 | Source training data |
| `train_split` (80%, `seed=42`) | 1,220 | 29 | Few-shot pool & LoRA SFT teacher solution generation |
| `val_df` (20%, `seed=42`) | 306 | 29 | Fixed stratified validation split for all comparisons |
| `test.csv` | 3,561 | 29 | Competition test set (30% public / 70% private LB) |

### Part 1: Base Inference & Prompting
The two models used are simply the only ones we were allowed to use: gemma-3-4b-it and MamayLM-Gemma-3-4B-it-v1.0, the latter being the same model as the former but with further training on ukrainian. There are four prompting strategies tested for both models:
- zero shot - aka simply asking the model for a straight answer
- cot (chain of thought) - allowing the model to think before giving an answer
- few shot cot - giving the model a few examples of the same type of problem along with allowing reasoning
- tool use - allowing the model to write sandboxed python code with math library tools like `Decimal`, `Fraction`, `ROUND_HALF_UP`, or `gcd` for precise rational number arithmetic

Below you can see the results table and figure of the two models and the 4 tools:

| Model | Strategy | Val Accuracy | Correct / 306 | Empty | Format Mismatch | Typical Error Match | Other Math Error |
| - | - | - | - | - | - | - | - |
| `google/gemma-3-4b-it` | `tool_use` (PAL, raw) | **90.85%** | 278 / 306 | 0 | 4 | 6 | 18 |
| `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` | `tool_use` (PAL, raw) | **85.95%** | 263 / 306 | 0 | 4 | 3 | 36 |
| `google/gemma-3-4b-it` | `cot` | 79.74% | 244 / 306 | 0 | 3 | 8 | 51 |
| `google/gemma-3-4b-it` | `few_shot_cot` | 78.76% | 241 / 306 | 0 | 4 | 11 | 50 |
| `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` | `few_shot_cot` | 78.43% | 240 / 306 | 0 | 4 | 4 | 58 |
| `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` | `cot` | 78.43% | 240 / 306 | 0 | 4 | 6 | 56 |
| `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` | `zero_shot` | 70.26% | 215 / 306 | 0 | 4 | 5 | 82 |
| `google/gemma-3-4b-it` | `zero_shot` | 61.76% | 189 / 306 | 0 | 4 | 2 | 111 |

Using tools obviously has the best accuracy as it allows the model to write code instead of doing natural language arithmetic. cot and few shot cot approaches are nearly identical, and zero shot obviously being the worst. Interestingly the mamay gemma model, which should be better in ukrainian, actually performed slightly worse than the base gemma model.

Below is a table outlining the types of problematic problems for the best gemma model:

| Skill | Skill Title | Val Accuracy | Correct / N |
| - | - | - | - |
| `D-MUL10` | Множення й ділення десяткових на 10, 100, 1000 | 41.7% | 5 / 12 |
| `N-ROUND` | Округлення натуральних чисел | 50.0% | 6 / 12 |
| `F-MIXED` | Неправильний дріб і мішане число | 57.1% | 4 / 7 |
| `F-REDUCE` | Скорочення дробів | 63.6% | 7 / 11 |
| `U-MASS` | Одиниці маси: грам, кілограм, центнер, тонна | 72.7% | 8 / 11 |
| `P-PCT` | Відсотки | 75.0% | 9 / 12 |
| `U-LEN` | Одиниці довжини: від міліметра до кілометра | 90.9% | 10 / 11 |
| `N-DIVREM` | Ділення з остачею | 91.7% | 11 / 12 |
| Remaining 21 skills | — | 100.0% | 218 / 218 |

From this we can gather that the model still struggles with floating point/rational number math.

### Part 2: LoRA Fine-Tuning

Since `google/gemma-3-4b-it` with tool use was the strongest from Part 1, I used it as the base model for LoRA fine-tuning. The goal is now to generate an accurate python script rather than a straight answer, so `train.csv` is insufficient as it only provides the final numeric answers rather than Python scripts.

I used `Qwen/Qwen3-4B` as the teacher model, which was used to generate reference python scripts for the problems in the training split. The model was prompted to generate 4 solutions for each problem and evaluated against the exact answers in the split. If more than 1 solution got the exact answer, the shortest solution that used exact arithmetic was picked as the reference for the gemma model training. This resulted in 1210 usable verified training examples out of 1220 total problems in the training split.

Then using those solutions I fine-tuned `google/gemma-3-4b-it` with LoRA SFT in native `bfloat16` on a Colab L4 GPU using completion only loss masking, so gradients are computed only on the generated Python code rather than the prompt. For fast evaluation and test inference, the trained LoRA adapter was merged back into the base weights and served with vLLM.

Below are the training hyperparameters:

| Parameter | Value |
| - | - |
| Base model | `google/gemma-3-4b-it` |
| Teacher model (verified solutions) | `Qwen/Qwen3-4B` (`k=4` rejection sampling on `train_split`) |
| Verified training examples | 1,210 / 1,220 (99.18% yield, 0 overlap with `val_df`/`test.csv`) |
| LoRA config | `r=16`, `lora_alpha=32`, `lora_dropout=0.05` |
| Target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Optimizer / Schedule | AdamW, cosine LR `2e-4`, warmup `5%`, 3 epochs, effective batch size `16` |
| Loss & Precision | Completion-only loss masking (final train loss `0.0654`), native `bfloat16`, NVIDIA L4 (24 GB) |

Results:

| Experiment | Method | Val Accuracy (306) | Correct / 306 | Kaggle score |
| - | - | - | - | - |
| Part 1: Gemma-3-4B CoT | Prompting (`cot`) | 79.74% | 244 / 306 | — |
| Part 1: Gemma-3-4B PAL (Raw) | Prompting (`tool_use`, raw) | 90.85% | 278 / 306 | — |
| Part 1: Gemma-3-4B PAL (Norm) | Prompting (`tool_use`, IEEE-754 norm) | 91.83% | 281 / 306 | 91.95% (`0.91947`) |
| Part 2: Gemma-3-4B LoRA SFT | Qwen3-4B Verified PAL + LoRA SFT | **99.67%** | **305 / 306** | **99.72%** (`0.99719`) |

Fine-tuning improved validation accuracy by +7.84% over the normalized Part 1 baseline (from 281 / 306 to 305 / 306) and lifted the Kaggle Public LB score from `0.91947` to `0.99719`. Almost all of the weak skills from Part 1 (`N-ROUND`, `F-MIXED`, `F-REDUCE`, `U-MASS`, `P-PCT`, `U-LEN`, and `N-DIVREM`) jumped to 100% accuracy (28 out of 29 skills at 100%), leaving only a single validation error in `D-MUL10` (11 / 12, 91.7%).

### Failed/unsuccessful Attempts
- floating point errors in part 1 - at first the python code generated by the models could have floating point drift (i.e. 6.954 * 10 -> 69.53(9)), which was fixed later with post processing normalization, which fixed 3 problems in the validation dataset, later this was fixed by having the models use `Decimal` rather than raw python math
- remaining error - the last remaining mistake from the validation split is `Обчисли: 0,076 × 100` where the model correctly ran `Decimal('0.076') * Decimal('100')` but cast the result to an integer with `print(int(result))` in turn truncating it to 7, which I thought was kind of funny

### Resulting model
I published the final model on hugging face at https://huggingface.co/rudkoLA/gemma-3-4b-uk-math-pal-exp2a_sft_distilled.
