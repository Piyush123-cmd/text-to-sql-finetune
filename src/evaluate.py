"""Reusable batched evaluator for Spider Text-to-SQL checkpoints."""

import argparse
import gc
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

from src.schema_utils import append_sample_values, build_messages, get_db_path, load_jsonl
from src.sql_guard import execute_readonly_sql, extract_sql


def normalize_rows(rows) -> Counter:
    return Counter(
        tuple(round(v, 4) if isinstance(v, float) else v for v in row)
        for row in rows
    )


def row_bag_key(row) -> tuple:
    norm = [round(v, 4) if isinstance(v, float) else v for v in row]
    return tuple(sorted(norm, key=lambda x: (x is None, type(x).__name__, str(x))))


def evaluate_prediction(
    db_path: Path,
    gold_sql: str,
    raw_pred: str,
    timeout_sec: float = 2.0,
) -> Dict:
    """Compare predicted SQL against gold SQL using read-only SQLite execution."""
    pred_sql = extract_sql(raw_pred)
    g_ok, g_rows, _ = execute_readonly_sql(str(db_path), gold_sql, timeout_sec=timeout_sec)
    p_ok, p_rows, p_err = execute_readonly_sql(str(db_path), pred_sql, timeout_sec=timeout_sec)

    strict_match = bool(
        g_ok and p_ok and g_rows is not None and p_rows is not None
        and normalize_rows(g_rows) == normalize_rows(p_rows)
    )
    relaxed_match = strict_match
    if not strict_match and g_ok and p_ok and g_rows is not None and p_rows is not None:
        if len(g_rows) == len(p_rows):
            if len(g_rows) == 0:
                relaxed_match = True
            elif len(g_rows[0]) == len(p_rows[0]):
                relaxed_match = (
                    Counter(row_bag_key(r) for r in g_rows)
                    == Counter(row_bag_key(r) for r in p_rows)
                )

    return {
        "pred_sql": pred_sql,
        "valid_sql": p_ok,
        "exec_match": strict_match,
        "col_order_insensitive_match": relaxed_match,
        "error": p_err,
    }


def _build_schema(
    row: Dict,
    db_dir: Path,
    use_values: bool,
    max_vals: int,
    cache: Dict[str, str],
) -> str:
    base_schema = row["schema"]
    if not use_values:
        return base_schema
    db_id = row["db_id"]
    if db_id not in cache:
        cache[db_id] = append_sample_values(
            base_schema, get_db_path(db_dir, db_id), max_vals=max_vals
        )
    return cache[db_id]


def _measure_single_query_median_latency(
    model,
    tokenizer,
    rows: List[Dict],
    db_dir: Path,
    use_values: bool,
    max_vals: int,
    max_new_tokens: int,
    schema_cache: Dict[str, str],
) -> float:
    import torch

    sample_rows = rows[: min(6, len(rows))]
    if not sample_rows:
        return 0.0

    timings: List[float] = []
    for idx, row in enumerate(sample_rows):
        schema = _build_schema(row, db_dir, use_values, max_vals, schema_cache)
        prompt = tokenizer.apply_chat_template(
            build_messages(schema, row["question"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        # Discard the first call to exclude CUDA warmup overhead.
        if idx > 0 or len(sample_rows) == 1:
            timings.append(elapsed)
    return float(statistics.median(timings)) if timings else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Text-to-SQL model on Spider JSONL.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model-name", default="unsloth/Qwen2.5-3B-Instruct-bnb-4bit")
    parser.add_argument("--adapter-path", default=None, help="LoRA adapter dir (omit for base model).")
    parser.add_argument("--split-path", required=True, help="Path to val.jsonl or test.jsonl.")
    parser.add_argument("--db-dir", default="spider_data/database")
    parser.add_argument("--out-path", required=True, help="Output JSONL path (supports resume).")
    parser.add_argument("--compare-to", default=None, help="Optional baseline JSONL for head-to-head diff.")
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--long-prompt-chars", type=int, default=3000)
    parser.add_argument("--use-values", action="store_true", help="Append sample text values to schema.")
    parser.add_argument("--max-sample-vals", type=int, default=5)
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load model in 4-bit quantization (use --no-load-in-4bit for fp16).",
    )
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--experiment-name", default="spider-text-to-sql-qwen2.5-3b")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    import transformers
    from unsloth import FastLanguageModel

    target_model = args.adapter_path if args.adapter_path else args.model_name
    db_dir = Path(args.db_dir)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    transformers.utils.logging.set_verbosity_error()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=target_model,
        max_seq_length=args.max_seq_length,
        dtype=torch.float16,
        load_in_4bit=args.load_in_4bit,
    )
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    eval_rows = load_jsonl(args.split_path)
    schema_cache: Dict[str, str] = {}

    median_single_lat = _measure_single_query_median_latency(
        model, tokenizer, eval_rows, db_dir, args.use_values, args.max_sample_vals,
        args.max_new_tokens, schema_cache,
    )

    all_results: List[Dict] = []
    done_idxs = set()
    if out_path.exists():
        all_results = load_jsonl(out_path)
        done_idxs = {r["idx"] for r in all_results}
    print(f"Total rows: {len(eval_rows)} | Already done: {len(done_idxs)}")

    todo = []
    for idx, row in enumerate(eval_rows):
        if idx in done_idxs:
            continue
        schema = _build_schema(row, db_dir, args.use_values, args.max_sample_vals, schema_cache)
        prompt = tokenizer.apply_chat_template(
            build_messages(schema, row["question"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        todo.append({"idx": idx, "row": row, "prompt": prompt})

    todo.sort(key=lambda x: len(x["prompt"]))
    batches = []
    i = 0
    while i < len(todo):
        end = min(i + args.batch_size, len(todo))
        bs = min(2, args.batch_size) if len(todo[end - 1]["prompt"]) >= args.long_prompt_chars else args.batch_size
        batches.append(todo[i:i + bs])
        i += bs

    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    if batches:
        with open(out_path, "a", encoding="utf-8") as fout:
            for b_idx, batch in enumerate(batches, start=1):
                prompts = [x["prompt"] for x in batch]
                inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
                input_len = inputs["input_ids"].shape[1]

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                torch.cuda.synchronize()
                batch_sec = time.perf_counter() - t0

                preds = tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)
                per_q_sec = batch_sec / len(batch)

                for item, raw_pred in zip(batch, preds):
                    r = item["row"]
                    ev = evaluate_prediction(get_db_path(db_dir, r["db_id"]), r["gold_sql"], raw_pred)
                    rec = {
                        "idx": item["idx"],
                        "db_id": r["db_id"],
                        "question": r["question"],
                        "gold_sql": r["gold_sql"],
                        "pred_sql": ev["pred_sql"],
                        "valid_sql": ev["valid_sql"],
                        "exec_match": ev["exec_match"],
                        "col_order_insensitive_match": ev["col_order_insensitive_match"],
                        "error": ev["error"],
                        "latency_sec": round(per_q_sec, 3),
                    }
                    all_results.append(rec)
                    fout.write(json.dumps(rec) + "\n")
                fout.flush()

                if b_idx == 1 or b_idx % 10 == 0 or b_idx == len(batches):
                    elapsed = time.perf_counter() - t_start
                    ex_now = 100.0 * sum(x["exec_match"] for x in all_results) / len(all_results)
                    eta = (elapsed / b_idx) * (len(batches) - b_idx)
                    print(
                        f"Batch {b_idx}/{len(batches)} | done={len(all_results)} "
                        f"| live EX={ex_now:.1f}% | elapsed={elapsed/60:.1f}m | ETA={eta/60:.1f}m"
                    )

    wall_min = (time.perf_counter() - t_start) / 60.0
    n = len(all_results)
    if n == 0:
        print("No rows evaluated.")
        return

    valid_cnt = sum(x["valid_sql"] for x in all_results)
    ex_cnt = sum(x["exec_match"] for x in all_results)
    rel_cnt = sum(x.get("col_order_insensitive_match", x["exec_match"]) for x in all_results)
    avg_lat = sum(x["latency_sec"] for x in all_results) / n
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print(f"\n=== {args.run_name.upper()} ===")
    print(f"Rows evaluated             : {n}")
    print(f"Valid-SQL rate             : {100.0 * valid_cnt / n:.2f}% ({valid_cnt}/{n})")
    print(f"Strict EX (primary)        : {100.0 * ex_cnt / n:.2f}% ({ex_cnt}/{n})")
    print(f"Col-order-insensitive EX   : {100.0 * rel_cnt / n:.2f}% ({rel_cnt}/{n})")
    print(f"Avg batch latency / query  : {avg_lat:.3f} s (wall time: {wall_min:.1f} min)")
    print(f"Median single-query lat    : {median_single_lat:.2f} s")
    print(f"Peak VRAM                  : {peak_vram:.2f} GB")

    if args.compare_to and Path(args.compare_to).is_file():
        base_map = {r["idx"]: r for r in load_jsonl(args.compare_to)}
        cand_map = {r["idx"]: r for r in all_results}
        shared = sorted(set(base_map) & set(cand_map))
        if shared:
            fixed = sum(1 for k in shared if not base_map[k]["exec_match"] and cand_map[k]["exec_match"])
            regressed = sum(1 for k in shared if base_map[k]["exec_match"] and not cand_map[k]["exec_match"])
            print(
                f"Head-to-head vs {os.path.basename(args.compare_to)} -> "
                f"fixed: {fixed} | regressed: {regressed} | net: {fixed - regressed:+d} "
                f"({100.0 * (fixed - regressed) / len(shared):+.2f} pp)"
            )

    if args.mlflow_uri:
        import mlflow

        if mlflow.active_run():
            mlflow.end_run()
        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment(args.experiment_name)
        existing = mlflow.search_runs(
            experiment_names=[args.experiment_name],
            filter_string=f"tags.mlflow.runName = '{args.run_name}'",
        )
        if len(existing) == 0:
            split_tag = Path(args.split_path).stem
            with mlflow.start_run(run_name=args.run_name):
                mlflow.log_params({
                    "stage": "eval",
                    "base_model": args.model_name,
                    "adapter_path": args.adapter_path or "NONE",
                    "split": split_tag,
                    "use_sample_values": args.use_values,
                    "max_sample_vals": args.max_sample_vals if args.use_values else 0,
                    "num_examples": n,
                    "decoding": "greedy",
                })
                mlflow.log_metrics({
                    f"{split_tag}_valid_sql_rate": round(100.0 * valid_cnt / n, 2),
                    f"{split_tag}_exec_accuracy": round(100.0 * ex_cnt / n, 2),
                    f"{split_tag}_col_order_insensitive_ex": round(100.0 * rel_cnt / n, 2),
                    f"{split_tag}_avg_batch_latency_sec": round(avg_lat, 3),
                    f"{split_tag}_median_single_latency_sec": round(median_single_lat, 2),
                    "peak_vram_gb": round(peak_vram, 2),
                })
                mlflow.log_artifact(str(out_path), artifact_path="predictions")
            print(f"Logged '{args.run_name}' to MLflow.")

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
