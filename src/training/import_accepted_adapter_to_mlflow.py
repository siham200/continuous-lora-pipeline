from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACKING_URI = "http://localhost:5000"
EXPERIMENT_NAME = "continuous-lora-pipeline"
IMPORT_TAG = "historical_import_key"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"JSON invalide : {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Importe l'adaptateur actuellement accepté dans MLflow sans entraînement."
    )
    parser.add_argument(
        "--adapter-path",
        default="models/accepted_adapter",
        help="Dossier local de l'adaptateur accepté.",
    )
    parser.add_argument(
        "--registry-path",
        default="models/registry/adapter_registry.json",
        help="Fichier du registre (lecture seule).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    )
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_path)
    if not adapter_dir.is_absolute():
        adapter_dir = PROJECT_ROOT / adapter_dir
    adapter_dir = adapter_dir.resolve()

    registry_path = Path(args.registry_path)
    if not registry_path.is_absolute():
        registry_path = PROJECT_ROOT / registry_path
    registry_path = registry_path.resolve()

    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adaptateur introuvable : {adapter_dir}")
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"adapter_config.json absent dans {adapter_dir}; "
            "ce dossier ne semble pas être un adaptateur PEFT."
        )
    if not registry_path.is_file():
        raise FileNotFoundError(f"Registre introuvable : {registry_path}")

    registry = load_json(registry_path)
    adapter_id = str(registry.get("current_adapter_id") or "").strip()
    adapters = registry.get("adapters", {})
    if not adapter_id or adapter_id not in adapters:
        raise ValueError("Le registre ne contient pas d'adaptateur courant valide.")

    current = adapters[adapter_id]
    if current.get("status") != "ACCEPTED":
        raise ValueError(
            f"L'adaptateur courant {adapter_id} n'est pas ACCEPTED "
            f"(statut={current.get('status')})."
        )

    adapter_config = load_json(adapter_dir / "adapter_config.json")
    base_model = (
        adapter_config.get("base_model_name_or_path")
        or current.get("base_model")
        or "Qwen/Qwen2.5-1.5B-Instruct"
    )
    import_key = f"accepted_adapter:{adapter_id}"

    client = MlflowClient(tracking_uri=args.tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = client.create_experiment(EXPERIMENT_NAME)
    else:
        experiment_id = experiment.experiment_id

    existing = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.{IMPORT_TAG} = '{import_key}'",
        max_results=1,
    )
    if existing:
        print("IMPORT DEJA PRESENT DANS MLFLOW")
        print("Adapter ID :", adapter_id)
        print("Run ID     :", existing[0].info.run_id)
        print("Aucun doublon créé; registre et adaptateur inchangés.")
        return 0

    tags = {
        "run_type": "HISTORICAL_REFERENCE",
        "stage": "HISTORICAL_ADAPTER_IMPORTED",
        "adapter_id": adapter_id,
        "adapter_version": str(current.get("version", "unknown")),
        "adapter_status": "ACCEPTED",
        "adapter_source": str(current.get("source", "INITIAL_ADAPTER")),
        "quality_gate_decision": str(current.get("quality_gate_decision", "UNKNOWN")),
        "base_model": str(base_model),
        IMPORT_TAG: import_key,
        "registry_path": str(registry_path),
        "adapter_path": str(adapter_dir),
        "import_note": "Historical snapshot only; no training or registry mutation.",
    }

    run = client.create_run(
        experiment_id=experiment_id,
        tags=tags,
        run_name=f"historical-{adapter_id}",
    )
    run_id = run.info.run_id

    try:
        client.log_param(run_id, "base_model", str(base_model))
        client.log_param(run_id, "adapter_id", adapter_id)
        client.log_param(run_id, "adapter_version", str(current.get("version", "unknown")))
        client.log_param(run_id, "adapter_source", str(current.get("source", "INITIAL_ADAPTER")))
        client.log_artifacts(run_id, str(adapter_dir), artifact_path="accepted_adapter")
        client.log_artifact(run_id, str(registry_path), artifact_path="registry_snapshot")
        client.set_terminated(run_id, status="FINISHED")
    except Exception as exc:
        client.set_tag(run_id, "stage", "HISTORICAL_IMPORT_FAILED")
        client.set_tag(run_id, "import_error", str(exc)[:450])
        client.set_terminated(run_id, status="FAILED")
        raise

    print("ADAPTATEUR HISTORIQUE IMPORTE DANS MLFLOW")
    print("Adapter ID :", adapter_id)
    print("Version    :", current.get("version", "unknown"))
    print("Run ID     :", run_id)
    print("MLflow URI :", args.tracking_uri)
    print("Artifacts  : accepted_adapter/ + registry_snapshot/")
    print("Registre et poids originaux inchangés.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
