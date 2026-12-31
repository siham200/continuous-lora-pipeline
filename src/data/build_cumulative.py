
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROCESSED_DIR / "cumulative"

OUTPUT_FILE = OUTPUT_DIR / "train_cumulative.jsonl"
REPORT_FILE = OUTPUT_DIR / "cumulative_report.json"

DEFAULT_INPUTS = [
    PROCESSED_DIR / "train_batch1.jsonl",
    PROCESSED_DIR / "train_batch2.jsonl",
]

# Détection des placeholders non résolus : {{Variable}}
PLACEHOLDER_PATTERN = re.compile(r"\{\{\s*[^{}]+\s*\}\}")


def calculate_sha256(path):
    """Calcule le SHA256 d'un fichier."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def contains_placeholder(record):
    """Détecte les placeholders dans les messages utilisateur et assistant."""

    for message in record.get("messages", []):
        if message.get("role") in ("user", "assistant"):
            content = message.get("content", "")

            if isinstance(content, str) and PLACEHOLDER_PATTERN.search(content):
                return True

    return False


def conversation_hash(record):
    """Calcule une empreinte basée sur les messages."""
    content = json.dumps(
        record["messages"],
        ensure_ascii=False,
        sort_keys=True
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def validate_record(record, file_name, line_number):
    """Vérifie le format d'une conversation."""

    if not isinstance(record, dict):
        raise ValueError(
            f"{file_name}, ligne {line_number}: objet JSON invalide."
        )

    messages = record.get("messages")

    if not isinstance(messages, list):
        raise ValueError(
            f"{file_name}, ligne {line_number}: messages manquants."
        )

    roles = []

    for message in messages:
        if not isinstance(message, dict):
            raise ValueError(
                f"{file_name}, ligne {line_number}: message invalide."
            )

        role = message.get("role")
        content = message.get("content")

        if role not in ("system", "user", "assistant"):
            raise ValueError(
                f"{file_name}, ligne {line_number}: rôle invalide."
            )

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"{file_name}, ligne {line_number}: contenu invalide."
            )

        roles.append(role)

    if roles != ["system", "user", "assistant"]:
        raise ValueError(
            f"{file_name}, ligne {line_number}: "
            "la conversation doit contenir system, user, assistant."
        )


def build_cumulative_dataset(input_files):
    """Fusionne les batches, supprime les doublons et les placeholders."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    seen_hashes = set()
    cumulative_records = []

    total_records = 0
    duplicates_removed = 0
    placeholders_removed = 0
    sources = []

    for input_file in input_files:

        input_file = Path(input_file)

        if not input_file.is_absolute():
            input_file = PROJECT_ROOT / input_file

        input_file = input_file.resolve()

        if not input_file.exists():
            raise FileNotFoundError(
                f"Fichier introuvable : {input_file}"
            )

        if input_file == OUTPUT_FILE.resolve():
            raise ValueError(
                "Le fichier cumulatif ne peut pas être une source."
            )

        file_count = 0
        file_duplicates = 0
        file_placeholders = 0

        with input_file.open(
            "r",
            encoding="utf-8-sig"
        ) as source:

            for line_number, line in enumerate(source, start=1):

                if not line.strip():
                    continue

                total_records += 1

                try:
                    record = json.loads(line)

                    validate_record(
                        record,
                        input_file.name,
                        line_number
                    )

                except (json.JSONDecodeError, ValueError) as error:
                    raise ValueError(
                        f"Erreur dans {input_file.name}, "
                        f"ligne {line_number}: {error}"
                    ) from error

                # Écarter les conversations contenant des placeholders.
                if contains_placeholder(record):
                    placeholders_removed += 1
                    file_placeholders += 1
                    continue

                fingerprint = conversation_hash(record)

                if fingerprint in seen_hashes:
                    duplicates_removed += 1
                    file_duplicates += 1
                    continue

                seen_hashes.add(fingerprint)
                cumulative_records.append(record)
                file_count += 1

        sources.append({
            "file": input_file.relative_to(
                PROJECT_ROOT
            ).as_posix()
            if input_file.is_relative_to(PROJECT_ROOT)
            else str(input_file),
            "records_kept": file_count,
            "duplicates_removed": file_duplicates,
            "placeholders_removed": file_placeholders,
            "sha256": calculate_sha256(input_file)
        })

        print(f"\nSource : {input_file.name}")
        print(f"Exemples conservés : {file_count}")
        print(f"Doublons supprimés : {file_duplicates}")
        print(f"Placeholders supprimés : {file_placeholders}")

    if not cumulative_records:
        raise ValueError(
            "Le dataset cumulatif est vide."
        )

    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    with temporary_file.open(
        "w",
        encoding="utf-8"
    ) as destination:

        for record in cumulative_records:
            destination.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    temporary_file.replace(OUTPUT_FILE)

    output_hash = calculate_sha256(OUTPUT_FILE)

    report = {
        "dataset_name": "train_cumulative",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "sources": sources,
        "total_records_read": total_records,
        "placeholders_removed": placeholders_removed,
        "duplicates_removed": duplicates_removed,
        "final_records": len(cumulative_records),
        "output_file": OUTPUT_FILE.relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "output_sha256": output_hash,
        "status": "SUCCESS"
    }

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n========== DATASET CUMULATIF ==========")
    print("Fichiers sources :", len(input_files))
    print("Exemples lus :", total_records)
    print("Placeholders supprimés :", placeholders_removed)
    print("Doublons supprimés :", duplicates_removed)
    print("Exemples finaux :", len(cumulative_records))
    print("SHA256 :", output_hash)
    print("Dataset :", OUTPUT_FILE)
    print("Rapport :", REPORT_FILE)
    print("Statut : SUCCESS")

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Construction du dataset cumulatif Customer Support."
    )

    parser.add_argument(
        "--inputs",
        nargs="+",
        help="Fichiers JSONL d'entraînement à fusionner."
    )

    args = parser.parse_args()

    input_files = (
        [Path(path) for path in args.inputs]
        if args.inputs
        else DEFAULT_INPUTS
    )

    build_cumulative_dataset(input_files)
