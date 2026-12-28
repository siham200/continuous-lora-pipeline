
import argparse
import hashlib
import json
import re
import subprocess
import sys
import traceback

from datetime import datetime, timezone
from pathlib import Path

import mlflow


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
INCOMING_DIR = PROCESSED_DIR / "incoming"

JOBS_DIR = ROOT / "jobs" / "automatic"

REGISTRY_FILE = ROOT / "models" / "registry" / "adapter_registry.json"

DVC_FILE = ROOT / "data" / "processed.dvc"

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

MLFLOW_TRACKING_URI = "http://localhost:5000"
MLFLOW_EXPERIMENT = "continuous-lora-pipeline"


# ============================================================
# 2. UTILITAIRES
# ============================================================

def now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(data, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary.replace(path)


def load_json(path):

    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def run_command(command):

    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if result.returncode != 0:

        raise RuntimeError(
            f"Commande échouée : {' '.join(map(str, command))}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

    return result.stdout


# ============================================================
# 3. REGISTRY : LECTURE DU CURRENT
# ============================================================

def get_current_adapter():

    if not REGISTRY_FILE.exists():

        raise FileNotFoundError(
            f"Registry introuvable : {REGISTRY_FILE}"
        )

    registry = load_json(REGISTRY_FILE)

    # Prend en charge plusieurs structures possibles.
    current_id = registry.get("current_adapter_id")

    adapters = registry.get("adapters", {})

    if isinstance(adapters, list):

        adapters = {
            adapter.get("adapter_id"): adapter
            for adapter in adapters
        }

    if not current_id:

        for adapter_id, adapter in adapters.items():

            if adapter.get("status") == "CURRENT":

                current_id = adapter_id
                break

    if not current_id or current_id not in adapters:

        raise ValueError(
            "Impossible de retrouver l'adapter CURRENT dans le Registry. "
            "Vérifie la structure de adapter_registry.json."
        )

    current = adapters[current_id]

    if current.get("status") not in ("ACCEPTED", "CURRENT"):

        raise ValueError(
            f"L'adapter {current_id} n'est pas accepté."
        )

    return {
        "adapter_id": current_id,
        "version": current.get("version"),
        "adapter_path": (
            current.get("adapter_path")
            or current.get("path")
        )
    }


# ============================================================
# 4. RECHERCHE DES JOBS EXISTANTS
# ============================================================

def find_existing_job(source_hash):

    if not JOBS_DIR.exists():
        return None

    for manifest_path in JOBS_DIR.glob("job_*.json"):

        try:

            manifest = load_json(manifest_path)

            # Format actuel
            nested_hash = manifest.get(
                "source", {}
            ).get("sha256")

            # Ancien format
            old_hash = manifest.get("source_sha256")

            if (
                nested_hash == source_hash
                or old_hash == source_hash
            ):

                return manifest_path

        except (OSError, json.JSONDecodeError):

            continue

    return None


# ============================================================
# 5. PREPARATION DES DONNEES
# ============================================================

def prepare_dataset(source_file):

    source_file = Path(source_file).resolve()

    source_hash = sha256_file(source_file)

    INCOMING_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Chercher un dataset déjà préparé.
    pattern = (
        f"{source_file.stem}_"
        f"{source_hash[:16]}*_cleaned.jsonl"
    )

    existing_files = list(
        INCOMING_DIR.glob(pattern)
    )

    if existing_files:

        print(
            "Dataset déjà préparé : "
            "réutilisation du fichier."
        )

        return max(
            existing_files,
            key=lambda path: path.stat().st_mtime
        )

    # Exécuter le script de préparation existant.
    print("Exécution de prepare.py...")

    run_command([
        sys.executable,
        "-m",
        "src.data.prepare",
        "--input",
        str(source_file)
    ])

    # Chercher le résultat.
    created_files = list(
        INCOMING_DIR.glob(pattern)
    )

    if not created_files:

        raise RuntimeError(
            "prepare.py terminé, mais le dataset attendu "
            f"est introuvable : {pattern}"
        )

    return max(
        created_files,
        key=lambda path: path.stat().st_mtime
    )


# ============================================================
# 6. VERSIONNEMENT DVC
# ============================================================

def version_dataset():

    print("Exécution de DVC...")

    run_command([
        "dvc",
        "add",
        "data/processed"
    ])

    if not DVC_FILE.exists():

        raise FileNotFoundError(
            "data/processed.dvc introuvable."
        )

    # DVC génère un fichier YAML.
    # On récupère le hash sans le lire comme du JSON.
    content = DVC_FILE.read_text(
        encoding="utf-8"
    )

    match = re.search(
        r"^\s*-\s*md5:\s*(\S+)",
        content,
        re.MULTILINE
    )

    if not match:

        raise ValueError(
            "Impossible de récupérer le hash DVC."
        )

    return {
        "dvc_file": str(
            DVC_FILE.relative_to(ROOT)
        ),
        "dvc_hash": match.group(1)
    }


# ============================================================
# 7. CREATION DU MANIFESTE JOB
# ============================================================

def create_job(
    source_file,
    source_hash,
    prepared_file,
    current,
    dvc_info
):

    job_id = source_hash[:16]

    manifest_path = (
        JOBS_DIR / f"job_{job_id}.json"
    )

    manifest = {

        "job_id": job_id,

        "status": "DATA_READY",

        "created_at": now(),

        "updated_at": now(),

        "source": {

            "file": str(
                source_file.relative_to(ROOT)
            ),

            "sha256": source_hash
        },

        "dataset": {

            "file": str(
                prepared_file.relative_to(ROOT)
            ),

            "sha256": sha256_file(
                prepared_file
            ),

            "dvc_file": dvc_info["dvc_file"],

            "dvc_hash": dvc_info["dvc_hash"]
        },

        "model": {

            "base_model": BASE_MODEL,

            "current_adapter_id": current["adapter_id"],

            "current_adapter_version": current["version"],

            "current_adapter_path": current["adapter_path"]
        },

        "candidate": None,

        "training": {

            "status": "WAITING_FOR_GPU",

            "platform": "Google Colab",

            "training_completed": False
        },

        "evaluation": {

            "status": "NOT_STARTED"
        },

        "quality_gate": {

            "decision": "NOT_EVALUATED",

            "deployment_authorized": False
        },

        "mlflow_run_id": None
    }

    save_json(
        manifest,
        manifest_path
    )

    return manifest, manifest_path


# ============================================================
# 8. MLFLOW
# ============================================================

def log_to_mlflow(
    manifest,
    manifest_path
):

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT
    )

    with mlflow.start_run(
        run_name=f"data-preparation-{manifest['job_id']}"
    ) as run:

        mlflow.set_tags({

            "job_id": manifest["job_id"],

            "stage": "DATA_READY",

            "status": "WAITING_FOR_GPU",

            "source_file": manifest["source"]["file"],

            "current_adapter": (
                manifest["model"]["current_adapter_id"]
            )
        })

        mlflow.log_params({

            "base_model": (
                manifest["model"]["base_model"]
            ),

            "current_adapter_id": (
                manifest["model"]["current_adapter_id"]
            ),

            "source_sha256": (
                manifest["source"]["sha256"]
            ),

            "dataset_sha256": (
                manifest["dataset"]["sha256"]
            ),

            "dvc_hash": str(
                manifest["dataset"]["dvc_hash"]
            )
        })

        mlflow.log_artifact(
            str(manifest_path)
        )

        mlflow.log_dict(
            manifest,
            "job_manifest.json"
        )

        return run.info.run_id


# ============================================================
# 9. REPRISE D'UN JOB
# ============================================================

def resume_existing_job(manifest_path):

    manifest = load_json(manifest_path)

    print(
        "Job existant détecté :",
        manifest["job_id"]
    )

    if manifest.get("mlflow_run_id"):

        print(
            "Ce job possède déjà un Run ID MLflow :",
            manifest["mlflow_run_id"]
        )

        print(
            "Statut actuel :",
            manifest.get("status")
        )

        return

    print("Reprise de l'enregistrement MLflow...")

    run_id = log_to_mlflow(
        manifest,
        manifest_path
    )

    manifest["mlflow_run_id"] = run_id

    manifest["status"] = "DATA_READY"

    manifest["updated_at"] = now()

    save_json(
        manifest,
        manifest_path
    )

    print("Reprise réussie !")

    print("Job ID :", manifest["job_id"])

    print("MLflow Run ID :", run_id)

    print("Statut : DATA_READY")


# ============================================================
# 10. PIPELINE CENTRAL
# ============================================================

def run_pipeline(input_file):

    source_file = Path(input_file).resolve()

    if not source_file.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : {source_file}"
        )

    if source_file.suffix.lower() != ".jsonl":

        raise ValueError(
            "Seuls les fichiers JSONL sont acceptés."
        )

    if not source_file.is_relative_to(ROOT):

        raise ValueError(
            "Le fichier source doit être situé dans le projet."
        )

    print("\n========== CONTINUOUS LORA PIPELINE ==========")

    print("Source :", source_file.name)

    source_hash = sha256_file(source_file)

    # 1. Vérifier si le job existe déjà.
    existing_job = find_existing_job(
        source_hash
    )

    if existing_job:

        resume_existing_job(
            existing_job
        )

        return

    job_manifest_path = None

    try:

        # 2. Lire le CURRENT.
        current = get_current_adapter()

        print(
            "Adapter CURRENT :",
            current["adapter_id"]
        )

        # 3. Préparer les données.
        print("\n[1/5] Préparation des données...")

        prepared_file = prepare_dataset(
            source_file
        )

        print(
            "Dataset préparé :",
            prepared_file
        )

        # 4. Versionner avec DVC.
        print("\n[2/5] Versionnement DVC...")

        dvc_info = version_dataset()

        print("DVC :", dvc_info)

        # 5. Créer le manifeste.
        print("\n[3/5] Création du job...")

        manifest, job_manifest_path = create_job(
            source_file,
            source_hash,
            prepared_file,
            current,
            dvc_info
        )

        print(
            "Manifeste créé :",
            job_manifest_path
        )

        # 6. Enregistrer dans MLflow.
        print("\n[4/5] Enregistrement MLflow...")

        run_id = log_to_mlflow(
            manifest,
            job_manifest_path
        )

        manifest["mlflow_run_id"] = run_id

        manifest["status"] = "DATA_READY"

        manifest["updated_at"] = now()

        save_json(
            manifest,
            job_manifest_path
        )

        # 7. Résultat.
        print("\n[5/5] Pipeline terminé.")

        print("Job ID :", manifest["job_id"])

        print("MLflow Run ID :", run_id)

        print("Manifest :", job_manifest_path)

        print("Statut : DATA_READY")

        print(
            "Entraînement : WAITING_FOR_GPU"
        )

    except Exception as error:

        print("\nPIPELINE ERROR :", error)

        if job_manifest_path and job_manifest_path.exists():

            try:

                manifest = load_json(
                    job_manifest_path
                )

                manifest["status"] = "FAILED"

                manifest["error"] = str(error)

                manifest["updated_at"] = now()

                save_json(
                    manifest,
                    job_manifest_path
                )

            except Exception:

                pass

        traceback.print_exc()

        raise


# ============================================================
# 11. EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Continuous LoRA Pipeline"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Chemin du fichier JSONL à traiter"
    )

    args = parser.parse_args()

    run_pipeline(
        args.input
    )
