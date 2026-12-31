
import hashlib
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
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
MLFLOW_EXPERIMENT_NAME = "continuous-lora-pipeline"
MLFLOW_API_URI = os.environ.get(
    "AIRFLOW_MLFLOW_TRACKING_URI",
    "http://mlflow:5000",
).rstrip("/")
WORKER_MLFLOW_TRACKING_URI = os.environ.get(
    "WORKER_MLFLOW_TRACKING_URI",
    "http://localhost:5000",
)

logger = logging.getLogger(__name__)


def _mlflow_api_request(method, endpoint, payload=None, query=None):
    url = MLFLOW_API_URI + endpoint
    if query:
        url += "?" + urllib.parse.urlencode(query)

    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        body = response.read().decode("utf-8")
        return json.loads(body) if body else {}


def create_mlflow_run(job_id, dataset_hash, source_files):
    """Crée ou retrouve le run MLflow associé à ce job Airflow."""
    last_error = None

    for attempt in range(6):
        try:
            try:
                experiment_response = _mlflow_api_request(
                    "GET",
                    "/api/2.0/mlflow/experiments/get-by-name",
                    query={"experiment_name": MLFLOW_EXPERIMENT_NAME},
                )
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                try:
                    experiment_response = _mlflow_api_request(
                        "POST",
                        "/api/2.0/mlflow/experiments/create",
                        {"name": MLFLOW_EXPERIMENT_NAME},
                    )
                except urllib.error.HTTPError as create_error:
                    if create_error.code != 409:
                        raise
                    experiment_response = _mlflow_api_request(
                        "GET",
                        "/api/2.0/mlflow/experiments/get-by-name",
                        query={"experiment_name": MLFLOW_EXPERIMENT_NAME},
                    )

            experiment = experiment_response.get("experiment", {})
            experiment_id = str(experiment.get("experiment_id") or "")
            if not experiment_id:
                experiment_id = str(experiment_response.get("experiment_id") or "")
            if not experiment_id:
                raise RuntimeError("MLflow n'a pas retourné d'experiment_id.")

            # Rend la création idempotente si Airflow relance la tâche.
            search_response = _mlflow_api_request(
                "POST",
                "/api/2.0/mlflow/runs/search",
                {
                    "experiment_ids": [experiment_id],
                    "filter": f"tags.job_id = '{job_id}'",
                    "max_results": 1,
                },
            )
            existing_runs = search_response.get("runs", [])
            if existing_runs:
                existing_id = existing_runs[0].get("info", {}).get("run_id")
                if existing_id:
                    logger.info("Run MLflow existant réutilisé : %s", existing_id)
                    return existing_id

            tags = [
                {"key": "job_id", "value": str(job_id)},
                {"key": "stage", "value": "DATA_READY"},
                {"key": "status", "value": "WAITING_FOR_GPU"},
                {"key": "model_name", "value": MODEL_NAME},
                {"key": "dataset_sha256", "value": str(dataset_hash)},
                {"key": "training_strategy", "value": "CUMULATIVE_DATASET"},
                {"key": "source_files", "value": ", ".join(source_files)[:450]},
            ]
            created = _mlflow_api_request(
                "POST",
                "/api/2.0/mlflow/runs/create",
                {
                    "experiment_id": experiment_id,
                    "start_time": int(time.time() * 1000),
                    "run_name": f"continuous-training-{job_id}",
                    "tags": tags,
                },
            )
            run_id = created.get("run", {}).get("info", {}).get("run_id")
            if not run_id:
                raise RuntimeError("MLflow n'a pas retourné de run_id.")
            logger.info("Run MLflow créé : %s", run_id)
            return run_id

        except (urllib.error.URLError, TimeoutError, RuntimeError, KeyError, ValueError) as error:
            last_error = error
            if attempt == 5:
                break
            logger.warning(
                "MLflow indisponible ou réponse invalide (tentative %s/6) : %s",
                attempt + 1,
                error,
            )
            time.sleep(5)

    raise RuntimeError(
        f"Impossible de créer/récupérer le run MLflow pour {job_id}: {last_error}"
    )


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

    # Autorise un nouvel entraînement sur le dataset cumulatif existant
    # lors d'un lancement manuel explicite du DAG.
    dag_run = context.get("dag_run")
    run_conf = (dag_run.conf or {}) if dag_run else {}
    retrain_current_dataset = bool(
        run_conf.get("retrain_current_dataset", False)
    )

    if retrain_current_dataset:
        logger.info(
            "Relance manuelle demandée : utilisation du dataset cumulatif existant."
        )
        return True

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

    # En mode relance, aucun nouveau fichier brut n'est nécessaire :
    # le dataset cumulatif déjà construit est validé directement.
    dag_run = context.get("dag_run")
    run_conf = (dag_run.conf or {}) if dag_run else {}
    retrain_current_dataset = bool(
        run_conf.get("retrain_current_dataset", False)
    )

    if not prepared and retrain_current_dataset:
        if not CUMULATIVE_DATASET.is_file():
            raise FileNotFoundError(
                f"Dataset cumulatif introuvable : {CUMULATIVE_DATASET}"
            )
        existing_records = load_jsonl(CUMULATIVE_DATASET)
        if len(existing_records) < 2:
            raise ValueError(
                "Dataset cumulatif insuffisant pour entraîner."
            )
        logger.info(
            "Relance sur dataset existant : %s exemples.",
            len(existing_records),
        )
        return {
            "new_examples": len(existing_records),
            "validated_batches": 0,
            "reused_cumulative_dataset": True,
        }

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

    # Identifiant déterministe par exécution Airflow :
    # un nouveau DAG run peut réentraîner le même dataset sans réutiliser
    # le manifeste, le dossier candidat ou le run MLflow d'un job précédent.
    dag_run = context.get("dag_run")
    airflow_run_id = str(
        getattr(dag_run, "run_id", None)
        or context.get("run_id")
        or context["ts"]
    )
    run_suffix = hashlib.sha256(
        airflow_run_id.encode("utf-8")
    ).hexdigest()[:12]
    job_id = "job-" + dataset_hash[:8] + "-" + run_suffix

    # Les retries de la même tâche conservent le même identifiant.
    possible_locations = [
        PENDING_DIR,
        JOBS_DIR / "running",
        COMPLETED_DIR,
        FAILED_DIR,
    ]

    for directory in possible_locations:
        existing_manifest = directory / f"{job_id}.json"
        if existing_manifest.exists():
            if directory.name != "failed":
                logger.info(
                    "Job de cette exécution Airflow déjà créé : %s",
                    job_id,
                )
                return job_id
            raise ValueError(
                f"Le job {job_id} a déjà échoué. "
                "Lance un nouveau DAG run pour créer un nouvel identifiant."
            )

    prepared_batches = context["ti"].xcom_pull(
        task_ids="prepare_and_clean_data"
    ) or []
    source_files = [
        str(batch.get("name") or Path(batch.get("source", "")).name)
        for batch in prepared_batches
    ]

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
        "source_files": source_files,
        "mlflow_tracking_uri": WORKER_MLFLOW_TRACKING_URI,
        "mlflow_experiment_name": MLFLOW_EXPERIMENT_NAME,
    }

    manifest["mlflow_run_id"] = create_mlflow_run(
        job_id=job_id,
        dataset_hash=dataset_hash,
        source_files=source_files,
    )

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
