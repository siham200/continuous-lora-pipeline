from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_NAME = "continuous-lora-pipeline"
DEFAULT_TRACKING_URI = "http://localhost:5000"
IMPORT_KEY = "colab-original-five-cycles-v1"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def as_number(value: Any) -> float | None:
    if value is None or str(value).strip() in {"", "nan", "NaN", "None"}:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def log_if_number(client: MlflowClient, run_id: str, key: str, value: Any) -> None:
    number = as_number(value)
    if number is not None:
        client.log_metric(run_id, key, number)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Importe une seule fois dans MLflow les résultats historiques "
            "du notebook Colab des cinq cycles, sans relancer l'entraînement."
        )
    )
    parser.add_argument(
        "--training-dir",
        default="imports/colab_original/training",
        help="Dossier exporté depuis Drive contenant cycle_comparison.csv et accepted_adapter/.",
    )
    parser.add_argument(
        "--splits-dir",
        default="imports/colab_original/dataset_v3_full/splits",
        help="Dossier exporté depuis Drive contenant train/validation/test et batch_01..05.",
    )
    parser.add_argument(
        "--notebook",
        default="",
        help="Chemin du notebook (facultatif; recherche automatique dans notebooks/ sinon).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    )
    args = parser.parse_args()

    training_dir = Path(args.training_dir)
    splits_dir = Path(args.splits_dir)
    if not training_dir.is_absolute():
        training_dir = PROJECT_ROOT / training_dir
    if not splits_dir.is_absolute():
        splits_dir = PROJECT_ROOT / splits_dir
    training_dir = training_dir.resolve()
    splits_dir = splits_dir.resolve()

    comparison_path = training_dir / "cycle_comparison.csv"
    if not comparison_path.is_file():
        raise FileNotFoundError(
            f"Rapport absent : {comparison_path}. "
            "Copiez le dossier training/ issu du Google Drive du notebook."
        )
    if not splits_dir.is_dir():
        raise FileNotFoundError(
            f"Splits absents : {splits_dir}. "
            "Copiez dataset_v3_full/splits depuis le Google Drive du notebook."
        )

    rows = read_csv_rows(comparison_path)
    cycle_rows = []
    for row in rows:
        cycle_name = str(row.get("cycle", "")).strip().lower()
        if cycle_name in {f"cycle_{i:02d}" for i in range(1, 6)}:
            cycle_rows.append(row)
    cycle_rows.sort(key=lambda row: str(row.get("cycle", "")))

    expected = [f"cycle_{i:02d}" for i in range(1, 6)]
    found = [str(row.get("cycle", "")).strip().lower() for row in cycle_rows]
    if found != expected:
        raise ValueError(
            f"Le CSV doit contenir les cinq cycles {expected}; cycles trouvés : {found}"
        )

    notebook_path: Path | None = None
    if args.notebook:
        notebook_path = Path(args.notebook)
        if not notebook_path.is_absolute():
            notebook_path = PROJECT_ROOT / notebook_path
        notebook_path = notebook_path.resolve()
        if not notebook_path.is_file():
            raise FileNotFoundError(f"Notebook introuvable : {notebook_path}")
    else:
        candidates = sorted(
            (PROJECT_ROOT / "notebooks").glob(
                "02_dataset_split_and_continuous_qlora_training*.ipynb"
            ),
            key=lambda path: ("(3)" not in path.name, path.name),
        )
        notebook_path = candidates[0] if candidates else None

    client = MlflowClient(tracking_uri=args.tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(EXPERIMENT_NAME)
    )

    existing = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.historical_import_key = '{IMPORT_KEY}'",
        max_results=1,
    )
    if existing:
        print("Historique Colab déjà importé dans MLflow.")
        print("Run parent :", existing[0].info.run_id)
        print("Aucun doublon créé.")
        return 0

    parent = client.create_run(
        experiment_id=experiment_id,
        run_name="colab-original-five-cycles",
        tags={
            "historical_import_key": IMPORT_KEY,
            "run_type": "HISTORICAL_COLAB_IMPORT",
            "source_notebook": notebook_path.name if notebook_path else "notebook-not-found",
            "training_strategy": "sequential_five_batches",
            "dataset_total_examples": "26872",
            "train_examples": "21497",
            "validation_examples": "2687",
            "test_examples": "2688",
            "batch_sizes": "5000,5000,5000,5000,1497",
            "training_reexecuted": "false",
        },
    )
    parent_id = parent.info.run_id

    try:
        for key, value in {
            "dataset_total_examples": 26872,
            "train_examples": 21497,
            "validation_examples": 2687,
            "test_examples": 2688,
            "number_of_cycles": 5,
            "batch_size_target": 5000,
            "seed": 42,
        }.items():
            client.log_param(parent_id, key, value)

        client.log_artifacts(parent_id, str(training_dir), artifact_path="colab_training")
        client.log_artifacts(parent_id, str(splits_dir), artifact_path="dataset_splits")
        if notebook_path:
            client.log_artifact(parent_id, str(notebook_path), artifact_path="source_notebook")

        for row in cycle_rows:
            cycle = str(row["cycle"]).strip().lower()
            cycle_number = int(cycle[-2:])
            run = client.create_run(
                experiment_id=experiment_id,
                run_name=f"colab-{cycle}",
                tags={
                    "mlflow.parentRunId": parent_id,
                    "run_type": "HISTORICAL_CYCLE",
                    "cycle": str(cycle_number),
                    "cycle_status": str(row.get("status", "UNKNOWN")),
                    "training_strategy": "sequential_batch_from_last_accepted_adapter",
                    "source_notebook": notebook_path.name if notebook_path else "notebook-not-found",
                    "historical_import_key": f"{IMPORT_KEY}-{cycle}",
                },
            )
            run_id = run.info.run_id
            client.log_param(run_id, "cycle", cycle_number)
            client.log_param(run_id, "base_model", "Qwen/Qwen2.5-1.5B-Instruct")
            client.log_param(run_id, "dataset_total_examples", 26872)
            client.log_param(run_id, "train_batch_size_examples", int(as_number(row.get("examples_used")) or 0))
            client.log_param(run_id, "learning_rate", row.get("learning_rate", "0.0001"))
            for metric in (
                "examples_used",
                "training_loss",
                "validation_loss",
                "perplexity",
                "learning_rate",
                "duration_seconds",
                "gpu_peak_memory_gb",
            ):
                log_if_number(client, run_id, metric, row.get(metric))
            client.set_terminated(run_id, status="FINISHED")
            print(f"{cycle} : run_id={run_id} | status={row.get('status')}")

        adapter_dir = training_dir / "accepted_adapter"
        if adapter_dir.is_dir():
            client.log_artifacts(parent_id, str(adapter_dir), artifact_path="final_accepted_adapter")
            client.set_tag(parent_id, "final_adapter_artifact", "final_accepted_adapter/")
        else:
            client.set_tag(parent_id, "final_adapter_artifact", "not-in-exported-training-folder")

        client.set_tag(parent_id, "import_status", "COMPLETED")
        client.set_terminated(parent_id, status="FINISHED")
    except Exception as exc:
        client.set_tag(parent_id, "import_status", "FAILED")
        client.set_tag(parent_id, "import_error", str(exc)[:450])
        client.set_terminated(parent_id, status="FAILED")
        raise

    print("\nIMPORT COLAB TERMINE")
    print("Run parent :", parent_id)
    print("MLflow     :", args.tracking_uri)
    print("Cycles     : 5 runs historiques")
    print("Artefacts  : notebook, splits, rapports et adaptateur final si exporté")
    print("Aucun entraînement relancé; aucun registre modifié.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
