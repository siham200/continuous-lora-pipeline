
import hashlib
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

from airflow import DAG
from airflow.operators.python import (
    PythonOperator,
    ShortCircuitOperator,
)
from airflow.sensors.python import PythonSensor


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path("/opt/project")

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

RAW_DIR = PROJECT_DIR / "data" / "raw" / "training"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
INCOMING_DIR = PROCESSED_DIR / "incoming"
CUMULATIVE_DIR = PROCESSED_DIR / "cumulative"

CUMULATIVE_DATASET = (
    CUMULATIVE_DIR / "train_cumulative.jsonl"
)

REGISTRY_FILE = (
    CUMULATIVE_DIR / "training_batches.json"
)

JOBS_DIR = PROJECT_DIR / "jobs"
PENDING_DIR = JOBS_DIR / "pending"
COMPLETED_DIR = JOBS_DIR / "completed"
FAILED_DIR = JOBS_DIR / "failed"

INITIAL_BATCHES = [
    PROCESSED_DIR / "train_batch1.jsonl",
    PROCESSED_DIR / "train_batch2.jsonl",
]

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

logger = logging.getLogger(__name__)


# ============================================================
# INITIALISATION DES DOSSIERS
# ============================================================

for directory in [
    RAW_DIR,
    INCOMING_DIR,
    CUMULATIVE_DIR,
    PENDING_DIR,
    COMPLETED_DIR,
    FAILED_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# UTILITAIRES
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    temporary.replace(path)


def load_json(path, default):
    if not path.exists():
        return default

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"JSON invalide dans {path}, ligne "
                    f"{line_number}: {error}"
                )

    return records


def is_file_stable(path):
    """Ignore les fichiers encore en cours de copie."""

    try:
        first_size = path.stat().st_size

        if first_size == 0:
            return False

        time.sleep(2)

        second_size = path.stat().st_size

        if first_size != second_size:
            return False

        age = time.time() - path.stat().st_mtime

        return age >= 30

    except FileNotFoundError:
        return False


# ============================================================
# TASK 1 : DETECT NEW BATCHES
# ============================================================

def detect_new_batches(**context):

    registry = load_json(
        REGISTRY_FILE,
        {"batches": []},
    )

    processed_hashes = {
        batch["source_sha256"]
        for batch in registry.get("batches", [])
    }

    new_batches = []

    for path in sorted(RAW_DIR.glob("*.jsonl")):

        if not is_file_stable(path):
            continue

        file_hash = sha256_file(path)

        if file_hash in processed_hashes:
            continue

        new_batches.append({
            "path": str(path),
            "sha256": file_hash,
            "name": path.name,
        })

    logger.info(
        "%s nouveau(x) batch(es) détecté(s).",
        len(new_batches),
    )

    return new_batches


# ============================================================
# TASK 2 : CHECK IF THERE IS NEW DATA
# ============================================================

def has_new_batches(**context):

    batches = context["ti"].xcom_pull(
        task_ids="detect_new_batches"
    )

    return bool(batches)


# ============================================================
# TASK 3 : PREPARE AND CLEAN DATA
# ============================================================

def prepare_and_clean_data(**context):

    from src.data.prepare import prepare_file

    batches = context["ti"].xcom_pull(
        task_ids="detect_new_batches"
    )

    prepared_batches = []

    for batch in batches:

        source = Path(batch["path"])

        logger.info("Préparation de %s", source.name)

        prepare_file(source)

        expected_output = (
            INCOMING_DIR
            / f"{source.stem}_{batch['sha256'][:16]}_cleaned.jsonl"
        )

        if not expected_output.exists():
            raise FileNotFoundError(
                f"Fichier nettoyé introuvable : {expected_output}"
            )

        prepared_batches.append({
            "source": str(source),
            "source_sha256": batch["sha256"],
            "prepared_file": str(expected_output),
            "name": source.name,
        })

    return prepared_batches


# ============================================================
# TASK 4 : DATA QUALITY VALIDATION
# ============================================================

def validate_data_quality(**context):

    prepared = context["ti"].xcom_pull(
        task_ids="prepare_and_clean_data"
    )

    total_examples = 0

    for batch in prepared:

        records = load_jsonl(
            Path(batch["prepared_file"])
        )

        if not records:
            raise ValueError(
                f"Batch vide : {batch['name']}"
            )

        for index, record in enumerate(records):

            messages = record.get("messages", [])

            roles = [
                message.get("role")
                for message in messages
            ]

            if roles != ["system", "user", "assistant"]:
                raise ValueError(
                    f"Format invalide dans {batch['name']}, "
                    f"exemple {index}"
                )

            for message in messages:
                if not isinstance(
                    message.get("content"), str
                ) or not message["content"].strip():
                    raise ValueError(
                        f"Message vide dans {batch['name']}"
                    )

        total_examples += len(records)

    if total_examples < 2:
        raise ValueError(
            "Nombre insuffisant d'exemples pour entraîner."
        )

    logger.info(
        "Qualité validée : %s nouveaux exemples.",
        total_examples,
    )

    return {
        "new_examples": total_examples,
        "validated_batches": len(prepared),
    }


# ============================================================
# TASK 5 : BUILD CUMULATIVE DATASET
# ============================================================

def build_cumulative_dataset_task(**context):

    from src.data.build_cumulative import (
        build_cumulative_dataset,
    )

    prepared = context["ti"].xcom_pull(
        task_ids="prepare_and_clean_data"
    )

    registry = load_json(
        REGISTRY_FILE,
        {"batches": []},
    )

    existing_hashes = {
        batch["source_sha256"]
        for batch in registry.get("batches", [])
    }

    # Conserver les deux premiers batches initiaux.
    for initial_batch in INITIAL_BATCHES:
        if not initial_batch.exists():
            raise FileNotFoundError(
                f"Batch initial introuvable : {initial_batch}"
            )

    input_files = list(INITIAL_BATCHES)

    for batch in registry.get("batches", []):
        input_files.append(
            Path(batch["prepared_file"])
        )

    # Ajouter les nouveaux batches.
    new_registry_entries = []

    for batch in prepared:

        if batch["source_sha256"] in existing_hashes:
            continue

        input_files.append(
            Path(batch["prepared_file"])
        )

        new_registry_entries.append({
            "name": batch["name"],
            "source_sha256": batch["source_sha256"],
            "prepared_file": batch["prepared_file"],
            "added_at": datetime.now(
                timezone.utc
            ).isoformat(),
        })

    # Fusion globale avec déduplication.
    report = build_cumulative_dataset(input_files)

    if not CUMULATIVE_DATASET.exists():
        raise FileNotFoundError(
            "Le dataset cumulatif n'a pas été créé."
        )

    cumulative_hash = sha256_file(
        CUMULATIVE_DATASET
    )

    # Mettre à jour le registre uniquement après la fusion.
    registry["batches"].extend(new_registry_entries)

    save_json(REGISTRY_FILE, registry)

    result = {
        "dataset_path": str(
            Path("data/processed/cumulative/train_cumulative.jsonl")
        ),
        "dataset_sha256": cumulative_hash,
        "report": report,
        "new_batches": len(new_registry_entries),
    }

    logger.info("Dataset cumulatif construit : %s", result)

    return result


# ============================================================
# TASK 6 : CREATE TRAINING JOB
# ============================================================

def create_training_job(**context):

    result = context["ti"].xcom_pull(
        task_ids="build_cumulative_dataset"
    )

    dataset_hash = result["dataset_sha256"]

    job_id = "job-" + dataset_hash[:16]

    # Éviter de créer deux fois le même job.
    possible_locations = [
        PENDING_DIR,
        COMPLETED_DIR,
        FAILED_DIR,
        JOBS_DIR / "running",
    ]

    for directory in possible_locations:

        if (directory / f"{job_id}.json").exists():
            raise ValueError(
                f"Job déjà existant : {job_id}. "
                "Aucun entraînement en double ne sera lancé."
            )

    manifest = {
        "job_id": job_id,
        "status": "PENDING",
        "model_name": MODEL_NAME,
        "dataset_path": result["dataset_path"],
        "dataset_sha256": dataset_hash,
        "dataset_report": result["report"],
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "training_strategy": "CUMULATIVE_FROM_ACCEPTED_ADAPTER",
    }

    save_json(
        PENDING_DIR / f"{job_id}.json",
        manifest,
    )

    logger.info("Job créé : %s", job_id)

    return job_id


# ============================================================
# TASK 7 : WAIT FOR WINDOWS GPU WORKER
# ============================================================

def wait_for_gpu_training(job_id, **context):

    completed = COMPLETED_DIR / f"{job_id}.json"
    failed = FAILED_DIR / f"{job_id}.json"

    return completed.exists() or failed.exists()


# ============================================================
# TASK 8 : CHECK TRAINING RESULT
# ============================================================

def check_training_result(job_id, **context):

    completed = COMPLETED_DIR / f"{job_id}.json"
    failed = FAILED_DIR / f"{job_id}.json"

    if failed.exists():

        manifest = load_json(failed, {})

        raise RuntimeError(
            "Échec du GPU Worker : "
            + str(manifest.get("error", "Erreur inconnue"))
        )

    if not completed.exists():
        raise FileNotFoundError(
            "Résultat du GPU Worker introuvable."
        )

    manifest = load_json(completed, {})

    if manifest.get("training_status") != "TRAINED":
        raise RuntimeError(
            "Le job n'a pas terminé son entraînement correctement."
        )

    if manifest.get("quality_gate_decision") not in ("ACCEPT", "HOLD", "REJECT"):
        raise RuntimeError(
            "Le job ne contient pas de décision Quality Gate valide."
        )

    logger.info(
        "Entraînement terminé : %s",
        job_id,
    )

    return manifest


# ============================================================
# TASK 9 : REPORT QUALITY GATE DECISION
# ============================================================

def check_quality_gate_result(job_id, **context):
    completed = COMPLETED_DIR / f"{job_id}.json"
    if not completed.is_file():
        raise FileNotFoundError("Manifeste final du job introuvable.")

    manifest = load_json(completed, {})
    decision = manifest.get("quality_gate_decision")
    status = manifest.get("status")

    if decision not in ("ACCEPT", "HOLD", "REJECT"):
        raise RuntimeError("Décision Quality Gate absente ou invalide.")

    logger.info(
        "QUALITY GATE | job=%s | decision=%s | status=%s | deployment_authorized=%s",
        job_id,
        decision,
        status,
        manifest.get("deployment_authorized", False),
    )
    return {
        "job_id": job_id,
        "decision": decision,
        "status": status,
        "deployment_authorized": manifest.get("deployment_authorized", False),
    }


# ============================================================
# DAG
# ============================================================

default_args = {
    "owner": "continuous-lora",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


with DAG(
    dag_id="continuous_lora_pipeline",
    description="Automated Continuous LoRA Fine-Tuning Pipeline",
    default_args=default_args,
    start_date=datetime(2026, 12, 1),
    schedule_interval="*/1 * * * *",
    catchup=False,
    max_active_runs=1,
    tags=[
        "LoRA",
        "QLoRA",
        "Customer-Support",
        "Continuous-Training",
    ],
) as dag:

    detect = PythonOperator(
        task_id="detect_new_batches",
        python_callable=detect_new_batches,
    )

    check_new_data = ShortCircuitOperator(
        task_id="check_new_data",
        python_callable=has_new_batches,
    )

    prepare = PythonOperator(
        task_id="prepare_and_clean_data",
        python_callable=prepare_and_clean_data,
    )

    validate = PythonOperator(
        task_id="validate_data_quality",
        python_callable=validate_data_quality,
    )

    cumulative = PythonOperator(
        task_id="build_cumulative_dataset",
        python_callable=build_cumulative_dataset_task,
    )

    create_job = PythonOperator(
        task_id="create_training_job",
        python_callable=create_training_job,
    )

    wait_training = PythonSensor(
        task_id="wait_for_gpu_training",
        python_callable=wait_for_gpu_training,
        op_kwargs={
            "job_id": (
                "{{ ti.xcom_pull(task_ids='create_training_job') }}"
            )
        },
        poke_interval=30,
        timeout=86400,
        mode="reschedule",
    )

    check_result = PythonOperator(
        task_id="check_training_result",
        python_callable=check_training_result,
        op_kwargs={
            "job_id": (
                "{{ ti.xcom_pull(task_ids='create_training_job') }}"
            )
        },
    )

    check_gate = PythonOperator(
        task_id="check_quality_gate_result",
        python_callable=check_quality_gate_result,
        op_kwargs={
            "job_id": (
                "{{ ti.xcom_pull(task_ids='create_training_job') }}"
            )
        },
    )

    (
        detect
        >> check_new_data
        >> prepare
        >> validate
        >> cumulative
        >> create_job
        >> wait_training
        >> check_result
        >> check_gate
    )
