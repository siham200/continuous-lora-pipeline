
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PENDING_DIR = ROOT / "jobs" / "pending"
RUNNING_DIR = ROOT / "jobs" / "running"
COMPLETED_DIR = ROOT / "jobs" / "completed"
FAILED_DIR = ROOT / "jobs" / "failed"

LOG_DIR = ROOT / "logs"
LOG_FILE = LOG_DIR / "gpu_worker.log"

TRAIN_SCRIPT = ROOT / "src" / "training" / "train_job.py"
EVALUATION_SCRIPT = ROOT / "src" / "evaluation" / "run_candidate_evaluation.py"

PYTHON_EXE = ROOT / ".venv" / "Scripts" / "python.exe"

POLL_INTERVAL = 10


# ============================================================
# INITIALIZATION
# ============================================================

def initialize_directories() -> None:
    for directory in (
        PENDING_DIR,
        RUNNING_DIR,
        COMPLETED_DIR,
        FAILED_DIR,
        LOG_DIR,
        ROOT / "reports" / "dvc",
    ):
        directory.mkdir(parents=True, exist_ok=True)


initialize_directories()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)

logger = logging.getLogger("GPU_WORKER")


# ============================================================
# JSON AND FILE UTILITIES
# ============================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    temporary_path.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Le manifeste JSON doit contenir un objet.")

    return data


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def resolve_project_path(value: str) -> Path:
    path = Path(value)

    if not path.is_absolute():
        path = ROOT / path

    path = path.resolve()

    try:
        path.relative_to(ROOT.resolve())
    except ValueError:
        raise ValueError(
            f"Le chemin sort du dossier du projet : {path}"
        )

    return path


# ============================================================
# DVC VERSIONING
# ============================================================

def find_dvc_executable() -> str:
    dvc = shutil.which("dvc")

    if dvc:
        return dvc

    local_dvc = ROOT / ".venv" / "Scripts" / "dvc.exe"

    if local_dvc.exists():
        return str(local_dvc)

    raise FileNotFoundError(
        "DVC introuvable. Vérifie son installation dans .venv."
    )


def run_dvc_versioning(job_id: str) -> None:
    dvc_exe = find_dvc_executable()

    logger.info("[%s] Début du versionnement DVC.", job_id)

    result = subprocess.run(
        [dvc_exe, "add", "data/processed"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Échec de DVC add :\n"
            + result.stdout
            + "\n"
            + result.stderr
        )

    status_result = subprocess.run(
        [dvc_exe, "status"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if status_result.returncode != 0:
        raise RuntimeError(
            "Échec de DVC status :\n"
            + status_result.stdout
            + "\n"
            + status_result.stderr
        )

    report = {
        "job_id": job_id,
        "created_at": utc_now(),
        "dvc_add": result.stdout.strip(),
        "dvc_status": status_result.stdout.strip(),
    }

    save_json(
        ROOT / "reports" / "dvc" / f"{job_id}.json",
        report,
    )

    logger.info("[%s] Versionnement DVC terminé.", job_id)


# ============================================================
# JOB VALIDATION
# ============================================================

def validate_job(manifest: dict[str, Any]) -> tuple[str, Path]:
    job_id = str(manifest.get("job_id", "")).strip()

    if not job_id:
        raise ValueError("Le champ job_id est absent du manifeste.")

    dataset_value = manifest.get("dataset_path")

    if not dataset_value:
        raise ValueError("Le champ dataset_path est absent.")

    dataset_path = resolve_project_path(str(dataset_value))

    if not dataset_path.exists() or not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset introuvable : {dataset_path}"
        )

    actual_hash = calculate_sha256(dataset_path)
    expected_hash = manifest.get("dataset_sha256")

    if expected_hash and actual_hash.lower() != str(expected_hash).lower():
        raise ValueError(
            "Le SHA256 du dataset ne correspond pas au manifeste. "
            f"Attendu={expected_hash}, obtenu={actual_hash}"
        )

    manifest["dataset_sha256"] = actual_hash
    manifest["dataset_path"] = str(dataset_path.relative_to(ROOT))

    return job_id, dataset_path


# ============================================================
# TRAINING EXECUTION
# ============================================================

def execute_training(
    manifest_path: Path,
    manifest: dict[str, Any],
    job_id: str,
) -> None:

    if not PYTHON_EXE.exists():
        raise FileNotFoundError(
            f"Python du projet introuvable : {PYTHON_EXE}"
        )

    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(
            f"Script d'entraînement introuvable : {TRAIN_SCRIPT}"
        )

    manifest["status"] = "TRAINING"
    manifest["started_at"] = utc_now()
    manifest["worker"] = "windows_gpu_worker"

    save_json(manifest_path, manifest)

    job_log = LOG_DIR / f"training_{job_id}.log"

    command = [
        str(PYTHON_EXE),
        str(TRAIN_SCRIPT),
        "--job-file",
        str(manifest_path),
    ]

    logger.info("[%s] Lancement de l'entraînement.", job_id)
    logger.info("Commande : %s", subprocess.list2cmdline(command))

    with job_log.open("a", encoding="utf-8") as output:
        output.write(f"\n\n===== JOB {job_id} =====\n")
        output.flush()

        process = subprocess.run(
            command,
            cwd=ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    if process.returncode != 0:
        raise RuntimeError(
            f"Le script d'entraînement a échoué "
            f"(code de sortie : {process.returncode}). "
            f"Consulte le journal : {job_log}"
        )

    # Relire le manifeste : le script d'entraînement peut y avoir
    # ajouté des informations sur le candidat et son rapport.
    updated_manifest = load_json(manifest_path)

    updated_manifest["status"] = "TRAINED"
    updated_manifest["training_status"] = "TRAINED"
    updated_manifest["completed_at"] = utc_now()
    updated_manifest["training_exit_code"] = process.returncode
    updated_manifest["training_log"] = str(
        job_log.relative_to(ROOT)
    )

    save_json(manifest_path, updated_manifest)

    logger.info("[%s] Entraînement terminé avec succès.", job_id)


def execute_evaluation(
    manifest_path: Path,
    job_id: str,
) -> None:
    if not EVALUATION_SCRIPT.exists():
        raise FileNotFoundError(
            f"Script d'évaluation introuvable : {EVALUATION_SCRIPT}"
        )

    training_report = ROOT / "reports" / "training" / f"{job_id}_training.json"
    if not training_report.is_file():
        raise FileNotFoundError(
            f"Rapport d'entraînement introuvable : {training_report}"
        )

    report = load_json(training_report)
    candidate_path = report.get("adapter_candidate")
    if not candidate_path:
        raise ValueError("adapter_candidate absent du rapport d'entraînement.")

    evaluation_log = LOG_DIR / f"evaluation_{job_id}.log"
    command = [
        str(PYTHON_EXE),
        str(EVALUATION_SCRIPT),
        "--job-id",
        job_id,
        "--candidate-adapter",
        str(candidate_path),
        "--training-report",
        str(training_report),
    ]

    logger.info("[%s] Démarrage de l'évaluation et du Quality Gate.", job_id)
    logger.info("Commande : %s", subprocess.list2cmdline(command))

    with evaluation_log.open("a", encoding="utf-8") as output:
        output.write(f"\n\n===== EVALUATION {job_id} =====\n")
        output.flush()
        process = subprocess.run(
            command,
            cwd=ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    if process.returncode != 0:
        raise RuntimeError(
            f"Évaluation/Quality Gate échoué (code {process.returncode}). "
            f"Consulte : {evaluation_log}"
        )

    result_path = ROOT / "reports" / "metrics" / f"{job_id}_pipeline_result.json"
    if not result_path.is_file():
        raise FileNotFoundError(
            f"Résultat du Quality Gate introuvable : {result_path}"
        )

    result = load_json(result_path)
    final_status = result.get("job_status")
    if final_status not in ("ACCEPTED", "ON_HOLD", "REJECTED"):
        raise ValueError(
            f"Statut final du Quality Gate invalide : {final_status}"
        )

    updated_manifest = load_json(manifest_path)
    updated_manifest["training_status"] = "TRAINED"
    updated_manifest["status"] = final_status
    updated_manifest["quality_gate_decision"] = result.get("final_decision")
    updated_manifest["deployment_authorized"] = result.get(
        "deployment_authorized", False
    )
    updated_manifest["quality_gate_report"] = result.get("quality_gate_report")
    updated_manifest["evaluation_log"] = str(
        evaluation_log.relative_to(ROOT)
    )
    updated_manifest["evaluated_at"] = utc_now()
    save_json(manifest_path, updated_manifest)

    logger.info(
        "[%s] Quality Gate : %s | déploiement autorisé : %s",
        job_id,
        result.get("final_decision"),
        result.get("deployment_authorized"),
    )


# ============================================================
# PROCESS ONE JOB
# ============================================================

def process_job(pending_file: Path) -> None:
    running_file = RUNNING_DIR / pending_file.name
    completed_file = COMPLETED_DIR / pending_file.name
    failed_file = FAILED_DIR / pending_file.name

    # Atomic claim: un seul worker peut déplacer le fichier.
    try:
        pending_file.replace(running_file)
    except FileNotFoundError:
        return
    except PermissionError:
        logger.warning(
            "Impossible de récupérer le job : %s",
            pending_file.name,
        )
        return

    job_id = pending_file.stem
    manifest: dict[str, Any] = {}

    logger.info("================================================")
    logger.info("Nouveau job détecté : %s", pending_file.name)

    try:
        manifest = load_json(running_file)

        job_id, dataset_path = validate_job(manifest)

        logger.info("[%s] Dataset : %s", job_id, dataset_path)
        logger.info(
            "[%s] SHA256 : %s",
            job_id,
            manifest["dataset_sha256"],
        )

        manifest["status"] = "RUNNING"
        manifest["worker_started_at"] = utc_now()
        save_json(running_file, manifest)

        # Versionner les données avant de lancer le training.
        run_dvc_versioning(job_id)

        execute_training(
            running_file,
            manifest,
            job_id,
        )

        execute_evaluation(
            running_file,
            job_id,
        )

        running_file.replace(completed_file)

        logger.info(
            "[%s] Job déplacé vers jobs/completed.",
            job_id,
        )

    except Exception as error:
        logger.exception("[%s] Échec du job.", job_id)

        if manifest.get("mlflow_run_id"):
            try:
                from src.training.mlflow_tracking import mark_run_failed
                mark_run_failed(manifest, str(error))
            except Exception:
                logger.exception(
                    "[%s] Impossible de marquer le run MLflow comme FAILED.",
                    job_id,
                )

        try:
            if running_file.exists():
                try:
                    manifest = load_json(running_file)
                except Exception:
                    manifest = {}

                manifest["status"] = "FAILED"
                manifest["failed_at"] = utc_now()
                manifest["error"] = str(error)
                manifest["traceback"] = traceback.format_exc()

                save_json(running_file, manifest)
                running_file.replace(failed_file)

        except Exception:
            logger.exception(
                "Impossible d'enregistrer le statut FAILED."
            )


# ============================================================
# WORKER LOOP
# ============================================================

def main() -> None:
    logger.info("================================================")
    logger.info("WINDOWS GPU WORKER STARTED")
    logger.info("Project root : %s", ROOT)
    logger.info("Python       : %s", PYTHON_EXE)
    logger.info("Training     : %s", TRAIN_SCRIPT)
    logger.info("Polling      : %s seconds", POLL_INTERVAL)
    logger.info("================================================")

    while True:
        try:
            pending_jobs = sorted(
                PENDING_DIR.glob("*.json"),
                key=lambda path: path.stat().st_mtime,
            )

            if not pending_jobs:
                time.sleep(POLL_INTERVAL)
                continue

            for pending_file in pending_jobs:
                process_job(pending_file)

        except KeyboardInterrupt:
            logger.info("Arrêt demandé. GPU Worker arrêté.")
            break

        except Exception:
            logger.exception("Erreur dans la boucle principale.")
            time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
