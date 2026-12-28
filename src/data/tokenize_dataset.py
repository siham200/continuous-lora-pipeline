
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "incoming"
OUTPUT_DIR = PROJECT_ROOT / "data" / "tokenized"
REPORT_DIR = PROJECT_ROOT / "reports" / "tokenization"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LENGTH = 2048


def calculate_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_tokenizer():
    print(f"[TOKENIZER] Loading {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=False
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[TOKENIZER] Loaded successfully.")

    return tokenizer


def tokenize_file(input_path, tokenizer, max_length=MAX_LENGTH):

    output_path = OUTPUT_DIR / f"{input_path.stem}_tokenized.jsonl"

    total_examples = 0
    total_tokens = 0
    truncated_examples = 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as source, \
         output_path.open("w", encoding="utf-8") as destination:

        for line_number, line in enumerate(source, start=1):

            if not line.strip():
                continue

            try:
                example = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                ) from error

            messages = example.get("messages")

            if not isinstance(messages, list) or not messages:
                raise ValueError(
                    f"Missing or invalid messages at line {line_number}"
                )

            # Apply the official Qwen conversation template
            conversation = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                return_dict=False
            )

            # Convert BatchEncoding or tensor-like output to Python list
            if hasattr(conversation, "tolist"):
                conversation = conversation.tolist()

            if isinstance(conversation, dict):
                conversation = conversation["input_ids"]

            conversation = [
                int(token) for token in conversation
            ]

            # Check maximum sequence length
            was_truncated = len(conversation) > max_length

            if was_truncated:
                conversation = conversation[:max_length]
                truncated_examples += 1

            attention_mask = [1] * len(conversation)

            result = {
                "messages": messages,
                "input_ids": conversation,
                "attention_mask": attention_mask,
                "labels": conversation.copy(),
                "num_tokens": len(conversation),
                "truncated": was_truncated
            }

            if "id" in example:
                result["id"] = example["id"]

            destination.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

            total_examples += 1
            total_tokens += len(conversation)

    report = {
        "status": "SUCCESS",
        "model": MODEL_NAME,
        "source_file": str(input_path.relative_to(PROJECT_ROOT)),
        "output_file": str(output_path.relative_to(PROJECT_ROOT)),
        "source_sha256": calculate_hash(input_path),
        "total_examples": total_examples,
        "total_tokens": total_tokens,
        "average_tokens": (
            round(total_tokens / total_examples, 2)
            if total_examples > 0 else 0
        ),
        "truncated_examples": truncated_examples,
        "max_length": max_length,
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    report_path = (
        REPORT_DIR /
        f"{input_path.stem}_tokenization_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    return report


def main():

    parser = argparse.ArgumentParser(
        description="Tokenization for the continuous LoRA pipeline."
    )

    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional input JSONL file."
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=MAX_LENGTH
    )

    args = parser.parse_args()

    if args.input:
        input_path = Path(args.input)

        if not input_path.is_absolute():
            input_path = PROJECT_ROOT / input_path

        input_files = [input_path]

    else:
        input_files = sorted(
            INPUT_DIR.glob("*_cleaned.jsonl")
        )

    if not input_files:
        raise FileNotFoundError(
            f"No cleaned JSONL files found in {INPUT_DIR}"
        )

    tokenizer = load_tokenizer()

    for input_path in input_files:

        if not input_path.exists():
            raise FileNotFoundError(input_path)

        print(f"\n[TOKENIZATION] {input_path.name}")

        report = tokenize_file(
            input_path,
            tokenizer,
            max_length=args.max_length
        )

        print(
            json.dumps(
                report,
                indent=4,
                ensure_ascii=False
            )
        )

    print("\n[SUCCESS] Tokenization completed.")


if __name__ == "__main__":
    main()
