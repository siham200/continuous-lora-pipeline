```python
import argparse
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "incoming"
REPORT_DIR = PROJECT_ROOT / "reports" / "data_preparation"

SYSTEM_PROMPT = (
    "You are a professional customer support assistant. "
    "Be polite, clear, concise, and helpful. "
    "Do not invent order status, policies, or customer account information. "
    "Ask for missing information when needed."
)

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"
)

# Détection des variables non résolues : {{Variable}}
PLACEHOLDER_PATTERN = re.compile(r"\{\{\s*[^{}]+\s*\}\}")


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def redact_pii(text):
    text = EMAIL_PATTERN.sub("[EMAIL_REDACTED]", text)
    text = PHONE_PATTERN.sub("[PHONE_REDACTED]", text)
    return text


def contains_placeholder(text):
    return bool(PLACEHOLDER_PATTERN.search(text))


def clean_metadata(value):
    if isinstance(value, str):
        return redact_pii(value)

    if isinstance(value, list):
        return [clean_metadata(item) for item in value]

    if isinstance(value, dict):
        return {
            key: clean_metadata(item)
            for key, item in value.items()
        }

    return value


def normalize_messages(record):
    messages = record.get("messages")

    if messages is None:
        messages = record.get("conversations")

    normalized = []

    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue

            role = message.get("role", message.get("from"))
            content = message.get(
                "content",
                message.get("value", message.get("text"))
            )

            if role in ("human", "user"):
                role = "user"
            elif role in ("gpt", "assistant", "bot"):
                role = "assistant"
            else:
                continue

            if not isinstance(content, str) or not content.strip():
                continue

            normalized.append({
                "role": role,
                "content": redact_pii(content.strip())
            })

    else:
        instruction = record.get("instruction")
        output = record.get("output", record.get("response"))

        if not isinstance(instruction, str):
            raise ValueError("Instruction manquante ou invalide.")

        if not isinstance(output, str):
            raise ValueError("Output manquant ou invalide.")

        if instruction.strip() and output.strip():
            normalized = [
                {
                    "role": "user",
                    "content": redact_pii(instruction.strip())
                },
                {
                    "role": "assistant",
                    "content": redact_pii(output.strip())
                }
            ]

    user_messages = [
        m for m in normalized if m["role"] == "user"
    ]

    assistant_messages = [
        m for m in normalized if m["role"] == "assistant"
    ]

    if len(user_messages) != 1 or len(assistant_messages) != 1:
        return []

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        user_messages[0],
        assistant_messages[0]
    ]


def conversation_hash(messages):
    content = json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def prepare_file(input_file):
    input_file = Path(input_file).resolve()

    if not input_file.exists():
        raise FileNotFoundError(f"Fichier introuvable : {input_file}")

    if input_file.suffix.lower() != ".jsonl":
        raise ValueError("Seuls les fichiers .jsonl sont acceptés.")

    source_hash = sha256_file(input_file)
    file_version = source_hash[:16]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        OUTPUT_DIR /
        f"{input_file.stem}_{file_version}_cleaned.jsonl"
    )

    report_file = (
        REPORT_DIR /
        f"{input_file.stem}_{file_version}_report.json"
    )

    if output_file.exists() and report_file.exists():
        print("[INFO] Ce fichier a déjà été préparé.")
        return json.loads(report_file.read_text(encoding="utf-8"))

    seen = set()
    prepared = []

    total = 0
    invalid = 0
    duplicates = 0
    placeholders_removed = 0

    with input_file.open("r", encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):

            if not line.strip():
                continue

            total += 1

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError(
                        "Chaque ligne doit être un objet JSON."
                    )

                messages = normalize_messages(record)

                if not messages:
                    invalid += 1
                    continue

                # Écarter toute conversation contenant un placeholder.
                if any(
                    contains_placeholder(message["content"])
                    for message in messages
                    if message["role"] in ("user", "assistant")
                ):
                    placeholders_removed += 1
                    continue

                fingerprint = conversation_hash(messages)

                if fingerprint in seen:
                    duplicates += 1
                    continue

                seen.add(fingerprint)

                prepared_record = {
                    "messages": messages
                }

                for key in (
                    "id",
                    "conversation_id",
                    "example_id",
                    "intent",
                    "category"
                ):
                    if key in record:
                        prepared_record[key] = clean_metadata(
                            record[key]
                        )

                prepared.append(prepared_record)

            except (
                json.JSONDecodeError,
                ValueError,
                TypeError
            ) as error:

                invalid += 1

                print(
                    f"[AVERTISSEMENT] Ligne {line_number} ignorée : {error}"
                )

    if not prepared:
        raise ValueError("Aucune conversation valide.")

    with output_file.open("w", encoding="utf-8") as destination:
        for record in prepared:
            destination.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    output_hash = sha256_file(output_file)

    report = {
        "source_file": str(input_file),
        "source_sha256": source_hash,
        "output_file": str(output_file),
        "output_sha256": output_hash,
        "dataset_version": file_version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_records": total,
        "valid_records": len(prepared),
        "invalid_records": invalid,
        "duplicates_removed": duplicates,
        "placeholders_removed": placeholders_removed,
        "system_prompt": SYSTEM_PROMPT,
        "format": ["system", "user", "assistant"],
        "status": "SUCCESS"
    }

    report_file.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n===== PREPARATION TERMINEE =====")
    print("Fichier source :", input_file.name)
    print("SHA256 source :", source_hash)
    print("Conversations lues :", total)
    print("Conversations valides :", len(prepared))
    print("Doublons supprimés :", duplicates)
    print("Placeholders supprimés :", placeholders_removed)
    print("Lignes invalides :", invalid)
    print("SHA256 préparé :", output_hash)
    print("Fichier préparé :", output_file)
    print("Rapport :", report_file)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    prepare_file(args.input)
```