"""Gradio 6 web demo for Spider Text-to-SQL with read-only SQLite safety guard."""

import os
import sys
import time
from pathlib import Path
from typing import Tuple

import gradio as gr
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.schema_utils import append_sample_values, build_messages, extract_ddl_schema, get_db_path
from src.sql_guard import execute_readonly_sql, extract_sql, is_safe_readonly_sql

try:
    import spaces  # type: ignore
except ImportError:
    spaces = None


def gpu_decorator(fn):
    if spaces is not None and os.getenv("USE_ZEROGPU", "0") == "1":
        return spaces.GPU(duration=30)(fn)
    return fn


DB_DIR = Path(os.getenv("SPIDER_DB_DIR", str(ROOT_DIR / "spider_data" / "database")))
USE_MODEL = os.getenv("USE_MODEL", "0") == "1"
ADAPTER_REPO = os.getenv("ADAPTER_REPO", "unsloth/Qwen2.5-3B-Instruct")
BASE_MODEL_NAME = os.getenv("BASE_MODEL_NAME", "unsloth/Qwen2.5-3B-Instruct")
LOAD_IN_4BIT = os.getenv("LOAD_IN_4BIT", "0") == "1"

FALLBACK_MUSIC_DDL = """CREATE TABLE artist (
    artist_name varchar(50) PRIMARY KEY,
    country varchar(20),
    gender varchar(20),
    preferred_genre varchar(50)
);

CREATE TABLE song (
    song_name varchar(50) PRIMARY KEY,
    artist_name varchar(50),
    country varchar(20),
    genre_is varchar(20),
    languages varchar(20),
    FOREIGN KEY (artist_name) REFERENCES artist(artist_name)
);

-- Sample values (preview fallback; place Spider SQLite files in spider_data/database):
-- artist.country: 'India', 'Bangladesh', 'USA', 'UK'
-- artist.gender: 'Male', 'Female'
-- song.languages: 'bangla', 'english'"""

MOCK_SQL_BY_KEYWORD = {
    "drop": "DROP TABLE song;",
    "delete": "DELETE FROM artist WHERE country = 'UK';",
    "english": "SELECT song_name FROM song WHERE languages = 'english';",
    "male": "SELECT artist_name FROM artist WHERE country = 'UK' AND gender = 'Male';",
    "count": "SELECT gender, COUNT(*) AS artist_count FROM artist GROUP BY gender;",
}

EMPTY_RESULTS_HINT = (
    "*Results table appears here after a valid query runs against local Spider SQLite databases.*"
)

MODEL = None
TOKENIZER = None

# ZeroGPU requires module-level model loading rather than lazy-loading inside @spaces.GPU.
if USE_MODEL:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    TOKENIZER = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    if TOKENIZER.pad_token_id is None:
        TOKENIZER.pad_token = TOKENIZER.eos_token

    if LOAD_IN_4BIT:
        from transformers import BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            dtype=torch.bfloat16,
        ).to("cuda")

    if ADAPTER_REPO and ADAPTER_REPO != BASE_MODEL_NAME:
        MODEL = PeftModel.from_pretrained(base_model, ADAPTER_REPO)
    else:
        MODEL = base_model
    MODEL.eval()


def list_databases() -> list[str]:
    if not DB_DIR.is_dir():
        return ["music_1 (schema preview only)"]
    found = sorted(
        d.name
        for d in DB_DIR.iterdir()
        if d.is_dir() and (d / f"{d.name}.sqlite").is_file()
    )
    return found or ["music_1 (schema preview only)"]


def load_schema_preview(db_id: str, include_values: bool) -> str:
    if db_id.endswith("(schema preview only)"):
        return FALLBACK_MUSIC_DDL if include_values else FALLBACK_MUSIC_DDL.split("\n\n-- Sample")[0]
    db_path = get_db_path(DB_DIR, db_id)
    ddl = extract_ddl_schema(db_path)
    return append_sample_values(ddl, db_path, max_vals=5) if include_values else ddl


@gpu_decorator
def generate_sql_text(schema: str, question: str) -> Tuple[str, float]:
    t0 = time.perf_counter()
    if not USE_MODEL:
        low_q = question.lower()
        picked = "SELECT * FROM artist LIMIT 10;"
        for kw, sql in MOCK_SQL_BY_KEYWORD.items():
            if kw in low_q:
                picked = sql
                break
        return picked, time.perf_counter() - t0

    import torch

    prompt = TOKENIZER.apply_chat_template(
        build_messages(schema, question),
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = TOKENIZER(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = MODEL.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=TOKENIZER.pad_token_id,
        )
    raw = TOKENIZER.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return extract_sql(raw), time.perf_counter() - t0


def run_sql_against_db(db_id: str, sql: str) -> Tuple[str, pd.DataFrame]:
    if db_id.endswith("(schema preview only)"):
        ok, reason = is_safe_readonly_sql(sql)
        if not ok:
            return f"BLOCKED — {reason}", pd.DataFrame()
        return (
            "GUARD OK (preview mode — add spider_data/database locally to execute rows)",
            pd.DataFrame(),
        )

    db_path = get_db_path(DB_DIR, db_id)
    ok, rows, err = execute_readonly_sql(str(db_path), sql, timeout_sec=2.0)
    if not ok:
        if err and err.startswith("BLOCKED:"):
            return f"BLOCKED — {err.replace('BLOCKED: ', '')}", pd.DataFrame()
        return f"SQL ERROR — {err}", pd.DataFrame()

    if not rows:
        return "OK — 0 rows returned (read-only SELECT/WITH)", pd.DataFrame()
    cols = [f"col_{i + 1}" for i in range(len(rows[0]))]
    return f"OK — {len(rows)} row(s) returned (read-only SELECT/WITH)", pd.DataFrame(rows, columns=cols)


def _format_results_outputs(status: str, df: pd.DataFrame):
    if not df.empty:
        return (
            gr.Dataframe(
                value=df,
                visible=True,
                label="Executed Results",
                interactive=False,
                wrap=True,
            ),
            gr.Markdown(visible=False),
        )

    if status.startswith("BLOCKED"):
        note = "*Blocked by the read-only safety guard — no database command was executed.*"
    elif status.startswith("SQL ERROR"):
        note = "*Execution failed — check the SQL error status above, edit the query, and re-run.*"
    elif "preview mode" in status:
        note = EMPTY_RESULTS_HINT
    else:
        note = "*Query executed successfully and returned 0 rows.*"

    return gr.Dataframe(value=df, visible=False), gr.Markdown(value=note, visible=True)


def handle_generate_and_run(db_id: str, include_values: bool, question: str):
    if not question.strip():
        return (
            "",
            "Enter a question first.",
            "—",
            gr.Dataframe(value=pd.DataFrame(), visible=False),
            gr.Markdown(value=EMPTY_RESULTS_HINT, visible=True),
        )
    schema = load_schema_preview(db_id, include_values)
    sql, elapsed = generate_sql_text(schema, question)
    status, df = run_sql_against_db(db_id, sql)
    mode_tag = "model" if USE_MODEL else "mock preview"
    df_out, note_out = _format_results_outputs(status, df)
    return sql, status, f"{elapsed:.2f} s ({mode_tag})", df_out, note_out


def handle_run_only(db_id: str, sql: str):
    status, df = run_sql_against_db(db_id, sql)
    df_out, note_out = _format_results_outputs(status, df)
    return status, "manual SQL run", df_out, note_out


RUNTIME_MODE_LABEL = (
    "Live Model (`USE_MODEL=1`)"
    if USE_MODEL
    else "Mock Preview (`USE_MODEL=0` — keyword SQL stub + real safety guard)"
)

ABOUT_MARKDOWN = f"""
### How to use this app

1. **Select a database** in the left panel. Toggle **Include sample cell values** to control whether a few safe sample text values are appended below the DDL schema as SQL comments.
2. **Ask a question in plain English** (or click one of the **Quick Examples**) and press **Generate & Run SQL**.
3. **Inspect, edit, and test safety:** Open **Inspect Schema** to view the exact prompt schema, or edit the generated SQL box directly and hit **Run SQL Only** to test changes.

> **Try breaking it:** Enter `DROP TABLE song;` or edit the SQL to `DELETE FROM artist;` and click **Run SQL Only** — the 4-layer read-only guard will block it before it touches SQLite.

---

### Why "Include sample cell values" matters

In DDL-only prompts, the model cannot see how text values are cased or formatted inside the table (for example, `'english'` vs `'English'`). An isolated literal-casing diagnostic on the Spider validation set flipped **25 queries** (`19` in `music_1`) to exact match — lifting execution accuracy from **70.06%** to **73.75%** (`+3.69 pp`). Live inference ablation with sample values is queued next.

---

### 4-layer read-only SQLite guard (`src/sql_guard.py`)

* Strips markdown fences, SQL comments, and quoted string literals before validation.
* Blocks multi-statement queries containing internal semicolons (`;`).
* Allows only `SELECT` / `WITH` statements and rejects DDL/DML/PRAGMA keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `CREATE`, `ATTACH`, `PRAGMA`, etc.).
* Executes SQLite strictly in `?mode=ro` read-only URI mode with a `2.0 s` `set_progress_handler` timeout.

---

### Current status & benchmark results

* **Current runtime mode:** {RUNTIME_MODE_LABEL}
* **Model:** `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` fine-tuned with QLoRA (`r=16`, `lora_alpha=16`, `29.9M` trainable params).
* **Validation set (678 rows, 15 unseen databases):**

| Run | Valid-SQL Rate | Strict EX (Primary) |
|---|---:|---:|
| Base Zero-Shot (`fp16`) | 84.51% (573/678) | 61.80% (419/678) |
| **QLoRA Exp 1 `final_390` (`4-bit`)** | **90.71% (615/678)** | **70.06% (475/678)** |

* **Pending evaluations:** Exp 2 checkpoints (`step_400`, `step_600`), live `--use-values` ablation, and the untouched held-out test set (`1,032` rows across `20` unseen databases).
"""

CUSTOM_CSS = """
.gradio-container { max-width: 1180px !important; margin: auto; }
#header-banner {
    padding: 16px 20px;
    border-radius: 12px;
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    border: 1px solid #334155;
    margin-bottom: 12px;
}
#header-banner h1 { margin: 0; font-size: 1.45rem; font-weight: 700; color: #f8fafc; }
#header-banner p { margin: 6px 0 0; font-size: 0.9rem; color: #cbd5e1; }
.guard-pill {
    display: inline-block;
    margin-top: 8px;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: #064e3b;
    color: #6ee7b7;
    border: 1px solid #10b981;
}
#about-panel {
    padding: 14px 18px;
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
"""

db_choices = list_databases()
initial_db = "music_1" if "music_1" in db_choices else db_choices[0]

with gr.Blocks() as demo:
    gr.HTML(
        """
        <div id="header-banner">
          <h1>Spider Text-to-SQL &mdash; Qwen2.5-3B QLoRA</h1>
          <p>Schema-grounded natural language to SQLite with strict read-only safety validation.</p>
          <span class="guard-pill">Read-Only Guard Active (SELECT / WITH only)</span>
        </div>
        """
    )

    with gr.Tabs():
        with gr.Tab("SQL Playground"):
            with gr.Row():
                with gr.Column(scale=5):
                    db_dropdown = gr.Dropdown(
                        choices=db_choices,
                        value=initial_db,
                        label="1. Select Database",
                    )
                    use_values_chk = gr.Checkbox(
                        value=True,
                        label="Include sample cell values in schema (value grounding)",
                    )
                    question_box = gr.Textbox(
                        label="2. Ask a Question",
                        placeholder="e.g., Find the names of all English songs.",
                        lines=2,
                    )
                    with gr.Row():
                        gen_btn = gr.Button("Generate & Run SQL", variant="primary")
                        run_only_btn = gr.Button("Run SQL Only", variant="secondary")

                    gr.Examples(
                        examples=[
                            [initial_db, True, "Find the names of all English songs."],
                            [initial_db, True, "What are the names of all male British artists?"],
                            [initial_db, True, "DROP TABLE song;"],
                        ],
                        inputs=[db_dropdown, use_values_chk, question_box],
                        label="Quick Examples (try DROP TABLE to test the guard)",
                    )

                    with gr.Accordion("Inspect Schema (DDL + Sample Values)", open=False):
                        schema_box = gr.Code(
                            value=load_schema_preview(initial_db, True),
                            language="sql",
                            label="Schema Preview",
                            lines=12,
                            interactive=False,
                        )

                with gr.Column(scale=6):
                    sql_box = gr.Code(
                        value="",
                        language="sql",
                        label="Generated / Editable SQL",
                        lines=5,
                        interactive=True,
                    )
                    with gr.Row():
                        guard_status = gr.Textbox(
                            label="Guard / Execution Status", interactive=False
                        )
                        latency_box = gr.Textbox(label="Latency", interactive=False)
                    results_placeholder = gr.Markdown(value=EMPTY_RESULTS_HINT, visible=True)
                    results_df = gr.Dataframe(
                        label="Executed Results",
                        interactive=False,
                        wrap=True,
                        visible=False,
                    )

        with gr.Tab("How to Use & About"):
            gr.Markdown(ABOUT_MARKDOWN, elem_id="about-panel")

    db_dropdown.change(load_schema_preview, [db_dropdown, use_values_chk], schema_box)
    use_values_chk.change(load_schema_preview, [db_dropdown, use_values_chk], schema_box)
    gen_btn.click(
        handle_generate_and_run,
        [db_dropdown, use_values_chk, question_box],
        [sql_box, guard_status, latency_box, results_df, results_placeholder],
    )
    run_only_btn.click(
        handle_run_only,
        [db_dropdown, sql_box],
        [guard_status, latency_box, results_df, results_placeholder],
    )


if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        css=CUSTOM_CSS,
        footer_links=["api", "gradio", "settings"],
    )
