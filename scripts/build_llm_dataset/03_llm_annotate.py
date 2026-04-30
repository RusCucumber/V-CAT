"""Step 3: Annotate sampled token table with is_correct / is_fixed using Claude Code SDK."""

import asyncio
import io
import time
from pathlib import Path

import pandas as pd
from claude_code_sdk import AssistantMessage, ClaudeCodeOptions, TextBlock, query

REPO_ROOT = Path(__file__).parent.parent.parent
INPUT_FILE = REPO_ROOT / "data" / "processed" / "llm_training" / "sampled_token_table.csv"
OUTPUT_FILE = REPO_ROOT / "data" / "processed" / "llm_training" / "llm_annotated.csv"
SYSTEM_PROMPT_FILE = REPO_ROOT / "src" / "prompts" / "annotation_system_prompt.md"
BATCH_SIZE = 20
MAX_RETRIES = 3
CHECKPOINT_INTERVAL = 10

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


async def _annotate_batch_async(
    system_prompt: str,
    batch_df: pd.DataFrame,
) -> pd.DataFrame:
    csv_input = batch_df[INPUT_COLS].to_csv(index=False)
    user_msg = _build_user_message(csv_input)

    full_response = ""
    async for message in query(
        prompt=user_msg,
        options=ClaudeCodeOptions(
            system_prompt=system_prompt,
            max_turns=1,
            allowed_tools=[],
        ),
    ):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    full_response += block.text

    if not full_response:
        raise ValueError("Empty response from Claude")

    csv_str = _extract_csv_from_response(full_response)
    result = pd.read_csv(io.StringIO(csv_str))

    missing = set(OUTPUT_COLS) - set(result.columns)
    if missing:
        raise ValueError(f"Missing columns in response: {missing}")

    return result[OUTPUT_COLS]


def annotate_batch(
    system_prompt: str,
    batch_df: pd.DataFrame,
) -> pd.DataFrame | None:
    for attempt in range(MAX_RETRIES):
        try:
            return asyncio.run(_annotate_batch_async(system_prompt, batch_df))
        except Exception as e:
            print(f"  Attempt {attempt + 1}/{MAX_RETRIES} failed: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2**attempt)
    return None


def main() -> None:
    df = pd.read_csv(INPUT_FILE)
    system_prompt = SYSTEM_PROMPT_FILE.read_text()
    print(f"Loaded {len(df)} rows, {df['verb'].nunique()} verbs")

    results: list[pd.DataFrame] = []
    total_batches = (len(df) + BATCH_SIZE - 1) // BATCH_SIZE
    failed_batches: list[int] = []

    for i in range(0, len(df), BATCH_SIZE):
        batch_idx = i // BATCH_SIZE + 1
        batch_df = df.iloc[i : i + BATCH_SIZE]
        print(f"Batch {batch_idx}/{total_batches} ({len(batch_df)} rows)...", end=" ", flush=True)

        result = annotate_batch(system_prompt, batch_df)
        if result is not None:
            results.append(result)
            print("OK")
        else:
            failed_batches.append(batch_idx)
            print("FAILED (skipped)")

        if batch_idx % CHECKPOINT_INTERVAL == 0 and results:
            checkpoint = pd.concat(results, ignore_index=True)
            OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.to_csv(OUTPUT_FILE, index=False)
            print(f"  Checkpoint: {len(checkpoint)} rows saved")

    if not results:
        print("No results to save.")
        return

    final = pd.concat(results, ignore_index=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved {len(final)} rows to {OUTPUT_FILE}")
    print(f"is_correct distribution:\n{final['is_correct'].value_counts().to_string()}")

    if failed_batches:
        print(f"\nFailed batches ({len(failed_batches)}): {failed_batches}")


if __name__ == "__main__":
    main()
