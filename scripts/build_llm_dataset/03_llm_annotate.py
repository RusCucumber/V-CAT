"""Step 3: Annotate sampled token table with is_correct / is_fixed using Claude API."""

import io
import time
from pathlib import Path

import anthropic
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).parent.parent.parent
INPUT_FILE = REPO_ROOT / "data" / "processed" / "llm_training" / "sampled_token_table.csv"
OUTPUT_FILE = REPO_ROOT / "data" / "processed" / "llm_training" / "llm_annotated.csv"
CHECKPOINT_DIR = OUTPUT_FILE.parent / "checkpoints"
SYSTEM_PROMPT_FILE = REPO_ROOT / "src" / "prompts" / "annotation_system_prompt.md"
MODEL = "claude-sonnet-4-6"
BATCH_SIZE = 20
MAX_RETRIES = 3

INPUT_COLS = [
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
]
OUTPUT_COLS = INPUT_COLS + ["is_correct", "is_fixed"]

_USER_MSG_PREFIX = "Here is the input csv format text:\n```{csv}\n"
_USER_MSG_SUFFIX = (
    "\n```\n\nRun the task step-by-step and generate the output:\n```{csv}\n" + ",".join(OUTPUT_COLS) + "\n\n```"
)


def _build_user_message(csv_input: str) -> str:
    return _USER_MSG_PREFIX + csv_input + _USER_MSG_SUFFIX


def _extract_csv_from_response(content: str) -> str:
    """Extract CSV block from LLM response text."""
    markers = ["```{csv}", "```csv"]
    for marker in markers:
        if marker in content:
            start = content.index(marker) + len(marker)
            end = content.index("```", start)
            return content[start:end].strip()
    return content.strip()


def annotate_batch(
    client: anthropic.Anthropic,
    system_prompt: str,
    batch_df: pd.DataFrame,
) -> tuple[pd.DataFrame, str] | None:
    csv_input = batch_df[INPUT_COLS].to_csv(index=False)
    user_msg = _build_user_message(csv_input)

    for attempt in range(MAX_RETRIES):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=8192,
                temperature=0,
                system=[{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user_msg}],
            )
            first = response.content[0]
            if not isinstance(first, anthropic.types.TextBlock):
                raise ValueError(f"Unexpected response block type: {type(first)}")
            raw_text = first.text
            csv_str = _extract_csv_from_response(raw_text)
            result = pd.read_csv(io.StringIO(csv_str))

            missing = set(OUTPUT_COLS) - set(result.columns)
            if missing:
                raise ValueError(f"Missing columns in response: {missing}")

            return result[OUTPUT_COLS], raw_text

        except Exception as e:
            print(f"  Attempt {attempt + 1}/{MAX_RETRIES} failed: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2**attempt)

    return None


def main() -> None:
    df = pd.read_csv(INPUT_FILE)
    system_prompt = SYSTEM_PROMPT_FILE.read_text()
    print(f"Loaded {len(df)} rows, {df['verb'].nunique()} verbs")

    client = anthropic.Anthropic()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    done_batches: set[int] = set()
    results: list[pd.DataFrame] = []
    for f in sorted(CHECKPOINT_DIR.glob("batch_*.csv")):
        idx = int(f.stem.split("_")[1])
        done_batches.add(idx)
        results.append(pd.read_csv(f))

    if done_batches:
        print(f"Resuming: {len(done_batches)} batches already done ({sum(len(r) for r in results)} rows)")

    total_batches = (len(df) + BATCH_SIZE - 1) // BATCH_SIZE
    failed_batches: list[int] = []

    for i in range(0, len(df), BATCH_SIZE):
        batch_idx = i // BATCH_SIZE + 1

        if batch_idx in done_batches:
            print(f"Batch {batch_idx}/{total_batches} ... SKIP")
            continue

        batch_df = df.iloc[i : i + BATCH_SIZE]
        print(f"Batch {batch_idx}/{total_batches} ({len(batch_df)} rows)...", end=" ", flush=True)

        outcome = annotate_batch(client, system_prompt, batch_df)
        if outcome is not None:
            result, raw_text = outcome
            checkpoint_path = CHECKPOINT_DIR / f"batch_{batch_idx:04d}.csv"
            result.to_csv(checkpoint_path, index=False)
            (CHECKPOINT_DIR / f"batch_{batch_idx:04d}_raw.txt").write_text(raw_text)
            results.append(result)
            print("OK")
        else:
            failed_batches.append(batch_idx)
            print("FAILED (skipped)")

    if not results:
        print("No results to save.")
        return

    all_files = sorted(CHECKPOINT_DIR.glob("batch_*.csv"))
    final = pd.concat([pd.read_csv(f) for f in all_files], ignore_index=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved {len(final)} rows to {OUTPUT_FILE}")
    print(f"is_correct distribution:\n{final['is_correct'].value_counts().to_string()}")

    if failed_batches:
        print(f"\nFailed batches ({len(failed_batches)}): {failed_batches}")


if __name__ == "__main__":
    main()
