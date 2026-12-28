
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "dvc"


def version_dataset(job_id, dataset_path):
    """
    Met à jour le suivi DVC du dossier data/processed.
    Utilise la configuration DVC existante du projet.
    """

    dataset_path = Path(dataset_path)

    if not dataset_path.is_absolute():
        dataset_path = ROOT / dataset_path

    dataset_path = dataset_path.resolve()

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset cumulatif introuvable : {dataset_path}"
        )

    expected_dataset = (
        DATA_DIR / "cumulative" / "train_cumulative.jsonl"
    ).resolve()

    if dataset_path != expected_dataset:
        raise ValueError(
            "Le job ne référence pas le dataset cumulatif attendu."
        )

    if not (ROOT / ".dvc").exists():
        raise RuntimeError(
            "Configuration DVC introuvable dans le projet."
        )

    dvc_file = ROOT / "data" / "processed.dvc"

    if not dvc_file.exists():
        raise RuntimeError(
            "Le fichier data/processed.dvc est introuvable."
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("DVC : mise à jour du dataset cumulatif...")

    add_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dvc",
            "add",
            "data/processed"
        ],
        cwd=ROOT,
        capture_output=True,
        text=True
    )

    if add_result.stdout:
        print(add_result.stdout)

    if add_result.stderr:
        print(add_result.stderr)

    if add_result.returncode != 0:
        raise RuntimeError(
            "Échec de la mise à jour DVC : "
            + add_result.stderr
        )

    status_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dvc",
            "status"
        ],
        cwd=ROOT,
        capture_output=True,
        text=True
    )

    status_output = (
        status_result.stdout + status_result.stderr
    ).strip()

    if status_result.returncode != 0:
        raise RuntimeError(
            "Échec de la vérification DVC : "
            + status_output
        )

    report = {
        "job_id": job_id,
        "dataset": str(dataset_path.relative_to(ROOT)),
        "dvc_file": "data/processed.dvc",
        "versioned_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "dvc_status": status_output,
        "status": "SUCCESS"
    }

    report_path = REPORT_DIR / f"{job_id}.json"

    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("Versionnement DVC terminé.")
    print(status_output)

    return report
