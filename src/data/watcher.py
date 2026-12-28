
import hashlib
import json
import subprocess
import shutil
import sys
import time

from pathlib import Path
from datetime import datetime, timezone
from threading import Lock

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from src.data.prepare import prepare_file


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PENDING_DIR = PROJECT_ROOT / "jobs" / "pending"

REGISTRY_FILE = (
    PROJECT_ROOT
    / "models"
    / "registry"
    / "adapter_registry.json"
)

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

STORAGE = "google_drive_colab"

COLAB_TRAINING_DIR = (
    "/content/drive/MyDrive/continuous-lora-pipeline/training/candidates"
)

SUPPORTED_EXTENSIONS = {".jsonl"}

processing_lock = Lock()
processing_files = set()
processed_files = set()


# ============================================================
# UTILITAIRES
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def wait_until_file_is_ready(path, checks=3, delay=2):
    previous_size = -1
    stable_count = 0

    for _ in range(60):

        if not path.exists():
            time.sleep(delay)
            continue

        current_size = path.stat().st_size

        if current_size > 0 and current_size == previous_size:
            stable_count += 1
        else:
            stable_count = 0

        if stable_count >= checks:
            return True

        previous_size = current_size
        time.sleep(delay)

    return False


def get_current_adapter():

    if not REGISTRY_FILE.exists():
        raise FileNotFoundError("Adapter Registry introuvable.")

    registry = load_json(REGISTRY_FILE)

    current_id = registry.get("current_adapter_id")

    if not current_id:
        raise ValueError("Aucun CURRENT défini dans le Registry.")

    current = registry["adapters"].get(current_id)

    if not current:
        raise ValueError("Adapter CURRENT introuvable.")

    if current.get("status") != "ACCEPTED":
        raise ValueError("L'adapter CURRENT n'est pas ACCEPTED.")

    if not current.get("adapter_path"):
        raise ValueError("Chemin du CURRENT manquant.")

    return current


def job_already_exists(source_hash):

    if not PENDING_DIR.exists():
        return False

    for manifest_path in PENDING_DIR.glob("job_*.json"):

        try:
            manifest = load_json(manifest_path)

            if manifest.get("sha256") == source_hash:
                return True

        except (OSError, json.JSONDecodeError):
            continue

    return False


# ============================================================
# VERSIONNEMENT DVC
# ============================================================

def version_dataset_with_dvc(dataset_path):

    dataset_path = Path(dataset_path)

    relative_path = dataset_path.relative_to(PROJECT_ROOT)

    if not shutil.which("dvc"):
        raise RuntimeError(
            "Commande DVC introuvable. Vérifie son installation "
            "dans ton environnement virtuel."
        )

    print("[DVC] Versionnement du dataset...")

    subprocess.run(
        ["dvc", "add", relative_path.as_posix()],
        cwd=PROJECT_ROOT,
        check=True
    )

    dvc_file = Path(str(dataset_path) + ".dvc")

    if not dvc_file.exists():
        raise RuntimeError("Fichier de suivi DVC non créé.")

    print("[DVC] Version créée :", dvc_file.name)

    return dvc_file


# ============================================================
# CREATION DU JOB
# ============================================================

def create_job(source_file, preparation_report):

    source_hash = sha256_file(source_file)
    job_id = source_hash[:16]

    PENDING_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = PENDING_DIR / f"job_{job_id}.json"

    if manifest_path.exists() or job_already_exists(source_hash):
        print("[INFO] Ce fichier possède déjà un job.")
        return

    current = get_current_adapter()

    dataset_path = Path(preparation_report["output_file"])

    if not dataset_path.exists():
        raise FileNotFoundError("Dataset préparé introuvable.")

    dataset_hash = sha256_file(dataset_path)

    if dataset_hash != preparation_report["output_sha256"]:
        raise ValueError("Le hash du dataset préparé ne correspond pas.")

    dvc_file = version_dataset_with_dvc(dataset_path)

    candidate_id = f"candidate-{job_id}"

    candidate_path = (
        f"{COLAB_TRAINING_DIR}/{candidate_id}/adapter"
    )

    manifest = {
        "schema_version": 2,
        "job_id": job_id,
        "job_type": "CONTINUOUS_LORA",
        "status": "READY_FOR_TRAINING",
        "ready_for_training": True,
        "created_at": datetime.now(timezone.utc).isoformat(),

        "model": MODEL_NAME,

        "source": {
            "file": str(source_file.relative_to(PROJECT_ROOT)),
            "sha256": source_hash
        },

        "dataset": {
            "file": str(dataset_path.relative_to(PROJECT_ROOT)),
            "sha256": dataset_hash,
            "dvc_file": str(dvc_file.relative_to(PROJECT_ROOT)),
            "version": preparation_report["dataset_version"],
            "records": preparation_report["valid_records"]
        },

        "preparation_report": str(
            (
                PROJECT_ROOT
                / "reports"
                / "data_preparation"
                / (
                    f"{Path(source_file).stem}_"
                    f"{source_hash[:16]}_report.json"
                )
            ).relative_to(PROJECT_ROOT)
        ),

        "current_adapter": {
            "adapter_id": current["adapter_id"],
            "version": current["version"],
            "adapter_path": current["adapter_path"]
        },

        "candidate": {
            "adapter_id": candidate_id,
            "adapter_path": candidate_path,
            "storage": STORAGE
        }
    }

    temporary_path = manifest_path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(manifest, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    temporary_path.replace(manifest_path)

    print("\n====================================")
    print("[JOB CREE]")
    print("Job ID       :", job_id)
    print("CURRENT      :", current["adapter_id"])
    print("CANDIDATE    :", candidate_id)
    print("Dataset      :", dataset_path.name)
    print("DVC          :", dvc_file.name)
    print("Status       : READY_FOR_TRAINING")
    print("====================================")


# ============================================================
# TRAITEMENT DU NOUVEAU FICHIER
# ============================================================

def process_file(file_path):

    file_path = Path(file_path)

    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return

    resolved_path = str(file_path.resolve())

    with processing_lock:

        if (
            resolved_path in processed_files
            or resolved_path in processing_files
        ):
            return

        processing_files.add(resolved_path)

    try:

        print("\n[NOUVELLE DONNEE DETECTEE]", file_path.name)

        if not wait_until_file_is_ready(file_path):
            raise TimeoutError("Fichier vide ou instable.")

        print("[INFO] Vérification du CURRENT...")

        get_current_adapter()

        source_hash = sha256_file(file_path)

        if job_already_exists(source_hash):
            print("[INFO] Job déjà existant. Aucun doublon créé.")
            processed_files.add(resolved_path)
            return

        print("[INFO] Préparation automatique...")

        report = prepare_file(file_path)

        if report.get("status") != "SUCCESS":
            raise RuntimeError("Préparation non confirmée.")

        create_job(file_path, report)

        processed_files.add(resolved_path)

        print("[SUCCES] Traitement local terminé.")

    except Exception as error:

        print("[ERREUR]", error)

    finally:

        with processing_lock:
            processing_files.discard(resolved_path)


# ============================================================
# WATCHDOG
# ============================================================

class NewDataHandler(FileSystemEventHandler):

    def on_created(self, event):

        if not event.is_directory:
            process_file(event.src_path)

    def on_moved(self, event):

        if not event.is_directory:
            process_file(event.dest_path)


# ============================================================
# MAIN
# ============================================================

def main():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("====================================")
    print(" CONTINUOUS LORA PIPELINE")
    print(" Surveillance automatique active")
    print(" Dossier :", RAW_DIR)
    print(" Format accepté : JSONL")
    print("====================================")

    get_current_adapter()

    observer = Observer()

    handler = NewDataHandler()

    observer.schedule(
        handler,
        str(RAW_DIR),
        recursive=False
    )

    observer.start()

    try:

        while True:
            time.sleep(1)

    except KeyboardInterrupt:

        print("\nArrêt de la surveillance...")

        observer.stop()

    observer.join()


if __name__ == "__main__":
    main()
