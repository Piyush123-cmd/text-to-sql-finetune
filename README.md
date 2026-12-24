

https://github.com/user-attachments/assets/912e7200-31f5-48b4-befe-2ece104b40f6

# Text-to-SQL with Qwen2.5-3B-Instruct (QLoRA on Yale Spider)

Fine-tuned `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` with QLoRA on a **database-disjoint** split of Yale Spider, paired with a 4-layer read-only SQLite safety guard, MLflow experiment tracking, and a Gradio 6 web demo.

## Key Results (Validation Set — 678 rows, 15 Unseen DBs)

| Model / Run | Valid-SQL Rate | Strict EX (Primary) | Col-Order-Insensitive EX | Avg Batch Lat/q | Peak Eval VRAM |
|---|---:|---:|---:|---:|---:|
| Base 2-Shot (`fp16`) | 84.07% (570/678) | 59.88% (406/678) | 61.36% (416/678) | 1.140 s | 6.09 GB |
| Base Zero-Shot (`fp16`) | 84.51% (573/678) | 61.80% (419/678) | 63.42% (430/678) | 0.566 s | 6.32 GB |
| QLoRA Exp 1 `step_300` (`4-bit`) | 90.27% (612/678) | 68.58% (465/678) | 69.62% (472/678) | 0.521 s | 3.30 GB |
| **QLoRA Exp 1 `final_390` (`4-bit`)** | **90.71% (615/678)** | **70.06% (475/678)** | **71.24% (483/678)** | **0.546 s** | **3.30 GB** |

- **Net gain vs Zero-Shot (`final_390`):** `+6.20 pp` Valid-SQL (`+42` queries), `+8.26 pp` Strict EX (`+56` rows: `114` fixed, `58` regressed).
- **Hardware note:** Lower eval VRAM (`3.30 GB` vs `6.32 GB`) reflects 4-bit quantization on fine-tuned runs versus `fp16` on base baselines.
- **Experiment 2 status:** 2-epoch run (`r=16`, `lr=2e-4`, `train_sampling_strategy="group_by_length"`) interrupted at step `618/780` due to Colab free-tier GPU limit; adapter backups saved at `step_200` (`val_loss=0.1965`), `step_400` (`0.2414`), and `step_600` (`0.2122`). Evaluation pending.
- **Held-out Test Set (`1,032` rows, `20` unseen DBs):** Untouched — pending final evaluation.

![Spider Validation Error Analysis](results/val_error_analysis.png)

## 📊 Evaluation Results

Evaluated end-to-end on the **Yale Spider** benchmark using Execution Accuracy (EX):

| Experiment / Model | Split | Value Grounding | Strict EX | Col-Order-Insensitive EX |
|---|---|---|---|---|
| Zero-shot Baseline (`Qwen2.5-3B`) | Validation | No | 61.80% | — |
| Exp 1 (QLoRA fine-tuned) | Validation | No | 70.06% | — |
| Exp 2 (`step_600`, DDL-only) | Validation | No | 70.06% | — |
| **Exp 2 (`step_600`, + sample values)** | **Validation** | **Yes** | **74.78% (+4.72 pp)** | — |
| **Final Adapter (`exp2_step600`)** | **Test (1,032 rows, 20 unseen DBs)** | **Yes** | **68.60%** | **70.64%** |

*Adding sample cell values (`--use-values`) directly fixed literal-casing and value-mismatch errors on databases like `music_1`, delivering a **+4.72 pp** validation boost.*

---

## 🤗 Model Weights

The winning QLoRA adapter (`exp2_step600`) is permanently hosted on Hugging Face Hub:
- **Adapter Repo:** [Piyush123-cmd/text-to-sql-qwen2.5-3b-spider-qlora](https://huggingface.co/Piyush123-cmd/text-to-sql-qwen2.5-3b-spider-qlora)

---

## 🛡️ Read-Only Safety Guard (`sql_guard.py`)

Before any generated or user-edited SQL hits SQLite, `sql_guard.py` validates it strictly:
- Allows **only read-only** `SELECT` / `WITH` queries.
- Blocks destructive or mutating statements (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `CREATE`, `ALTER`, etc.) before execution.

---

## 🚀 Run the Live Demo (Zero-Cost Colab)

Since Hugging Face moved Gradio compute Spaces to paid tiers, the interactive UI runs on-demand on a free Colab Tesla T4 GPU:

```bash
!git clone [https://github.com/Piyush123-cmd/text-to-sql-finetune.git](https://github.com/Piyush123-cmd/text-to-sql-finetune.git)
%cd /content/text-to-sql-finetune
!pip install -q -r requirements-train.txt gradio
!sed -i 's/demo.launch(/demo.launch(share=True, /' app/app.py
!USE_MODEL=1 ADAPTER_ID=Piyush123-cmd/text-to-sql-qwen2.5-3b-spider-qlora python app/app.py


## Engineering & Error Analysis Findings

1. **Lowest `val_loss` != Highest Execution Accuracy (EX):**
   - `step_300` had lower cross-entropy loss (`0.1889` vs `0.1913`), yet `final_390` beat it on Strict EX by **`+1.48 pp`** (`70.06%` vs `68.58%`) and cut regressions from `66` to `58`.
2. **94.8% of `no_such_column` errors are NOT hallucinations:**
   - Out of `58` `no_such_column` failures on `val.jsonl`: `31` (`53.4%`) are `missing_table_join`, `24` (`41.4%`) are `alias_swap_or_wrong_prefix`, and only `3` (`0.44%` of val) are actual hallucinated column names.
   - Exp 1 adopted Spider's `AS T1/T2` style on `47/48` (`97.9%`) multi-JOIN queries (up from `32/48` zero-shot), coinciding with a multi-JOIN drop (`52.1% -> 39.6%`, `-12.5 pp`).
3. **DDL-only prompt causes a `+3.69 pp` casing gap:**
   - An isolated literal-casing diagnostic flipped **`25` queries** (`19` in `music_1`) to exact match — lifting EX from `70.06% (475/678)` to **`73.75% (500/678)`**.
   - Error concentration: `music_1` (`61` errors, `30.1%`), `tracking_grants_for_research` (`49`, `24.1%`), and `student_assessment` (`27`, `13.3%`) account for **`67.5%` (`137/203`)** of all validation errors from `34.1%` of rows.
4. **Negative result — static 2-shot underperformed zero-shot:**
   - Caused `64` regressions (`38` valid-but-wrong, `26` invalid SQL) vs `51` fixes (net `-13` rows). `EXCEPT` over-copy accounted for only `1` row and `LIMIT 1` over-copy for `0`.

## Dataset & Split Discipline

- **Train:** `6,309` rows (`6,228` kept `<= 1,536` tokens, `81` dropped).
- **Validation:** `678` rows across `15` unseen DBs (`0` dropped).
- **Test:** `1,032` rows across `20` unseen DBs (kept strictly untouched).
- **`train_others.json`:** `1,659` rows across `6` unique DBs (zero overlap verified; held out for optional Exp 3).

## Training Summary (Exp 1)

- Base model: `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (`29,933,568` trainable params, `0.9607%`)
- LoRA: `r=16`, `lora_alpha=16`, target modules `q,k,v,o,gate,up,down`, `response_only_loss=True`
- Schedule: `1` epoch (`390` steps), effective batch size `16` (`2 x 8`), `lr=2e-4` cosine, `adamw_8bit`, `fp16`
- Compute: `58.91 min` wall time on Tesla T4, `8.75 GB` peak VRAM, overall train loss `0.1706` (`0.1194` final window)

## Read-Only SQL Safety Guard (`src/sql_guard.py`)

Every generated or manually submitted query passes four checks before execution:
1. Strips markdown fences, SQL comments, and quoted string contents during inspection.
2. Rejects multi-statement queries (`;`).
3. Permits only `SELECT` or `WITH` queries and blocks DML/DDL/PRAGMA keywords (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `ATTACH`, `DETACH`, `PRAGMA`, `VACUUM`, `REPLACE`, `REINDEX`).
4. Opens SQLite strictly with `?mode=ro` URI mode plus a `2.0s` `set_progress_handler` execution timeout.

## Quickstart

### Local UI preview (lightweight, no GPU required)
```bash
pip install -r requirements.txt
python app/app.py
```
Runs in mock preview mode (`USE_MODEL=0`). Place extracted Spider SQLite databases under `spider_data/database/` to execute real read-only results locally.

### Evaluate a checkpoint (GPU / Colab)
```bash
pip install -r requirements-train.txt

# 1. Apples-to-apples DDL-only eval (Exp 2 checkpoint vs Exp 1)
python -m src.evaluate \
  --run-name exp2_r16_ep2_step600_val \
  --adapter-path /content/drive/MyDrive/text-to-sql-project/adapters/exp2_r16_lr2e4_ep2_full/step_600 \
  --split-path /content/drive/MyDrive/text-to-sql-project/processed_data/val.jsonl \
  --db-dir spider_data/database \
  --out-path results/exp2_step600_val.jsonl \
  --compare-to results/exp1_final390_val.jsonl \
  --mlflow-uri sqlite:////content/drive/MyDrive/text-to-sql-project/mlflow.db

# 2. Value-grounding prompt ablation (add --use-values)
python -m src.evaluate \
  --run-name best_val_grounded \
  --adapter-path /content/drive/MyDrive/text-to-sql-project/adapters/exp1_r16_lr2e4_ep1_full/final_adapter \
  --split-path /content/drive/MyDrive/text-to-sql-project/processed_data/val.jsonl \
  --db-dir spider_data/database \
  --out-path results/best_val_grounded.jsonl \
  --use-values \
  --mlflow-uri sqlite:////content/drive/MyDrive/text-to-sql-project/mlflow.db
```

## Repo Structure

```text
├── src/
│   ├── sql_guard.py      # 4-layer read-only SQLite execution guard
│   ├── schema_utils.py   # Prompt builder & value-grounded schema formatter
│   ├── evaluate.py       # Batched EX evaluator + MLflow logger
│   └── train.py          # Parameterized QLoRA trainer with adapter backup callback
├── app/
│   └── app.py            # Gradio 6 demo (local mock + Hugging Face ZeroGPU)
└── results/              # Saved val metrics, error audit JSON, and plots
```

## Remaining Roadmap

- [ ] Evaluate Exp 2 checkpoints (`step_400`, `step_600`) on `val.jsonl`.
- [ ] Run inference-only value-grounded schema ablation (`--use-values`) on best checkpoint.
- [ ] Run single final evaluation on untouched `test.jsonl` (`1,032` rows).
- [ ] Push best adapter to Hugging Face Hub and deploy live ZeroGPU Gradio Space.
