
import hashlib
import json
import time
from pathlib import Path
from datetime import datetime, timezone

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR / "data" / "raw"
PENDING_DIR = PROJECT_DIR / "jobs" / "pending"

POLL_SECONDS = 5


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def wait_until_stable(path):
    """Attend que la taille du fichier soit stable."""
    previous_size = -1
    stable_checks = 0

    while stable_checks < 3:
        if not path.exists():
            return False

        current_size = path.stat().st_size

        if current_size == previous_size and current_size > 0:
            stable_checks += 1
        else:
            stable_checks = 0

        previous_size = current_size
        time.sleep(2)

    return True


def create_job(path):
    file_hash = sha256_file(path)
    job_id = file_hash[:16]

    manifest_path = PENDING_DIR / f"job_{job_id}.json"

    if manifest_path.exists():
        return

    manifest = {
        "job_id": job_id,
        "source_file": str(path.relative_to(PROJECT_DIR)),
        "sha256": file_hash,
        "status": "PENDING",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": "Qwen/Qwen2.5-1.5B-Instruct"
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"[NOUVELLE DONNEE] {path.name}")
    print(f"[JOB CREE] {job_id}")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PENDING_DIR.mkdir(parents=True, exist_ok=True)

    print("Surveillance automatique démarrée.")
    print(f"Dossier surveillé : {RAW_DIR}")
    print("Ajoute un fichier JSONL dans data/raw/.")

    while True:
        for path in RAW_DIR.glob("*.jsonl"):
            try:
                if wait_until_stable(path):
                    create_job(path)
            except (PermissionError, OSError) as error:
                print(f"[ATTENTE] {path.name}: {error}")

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
