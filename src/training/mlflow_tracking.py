from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Iterable

from mlflow.tracking import MlflowClient


DEFAULT_TRACKING_URI = "http://localhost:5000"
EXPERIMENT_NAME = "continuous-lora-pipeline"


def get_client(job: dict[str, Any] | None = None) -> MlflowClient:
    job = job or {}
    tracking_uri = (
        job.get("mlflow_tracking_uri")
        or os.environ.get("MLFLOW_TRACKING_URI")
        or DEFAULT_TRACKING_URI
    )
    return MlflowClient(tracking_uri=str(tracking_uri))


def require_run_id(job: dict[str, Any]) -> str:
    run_id = str(job.get("mlflow_run_id") or "").strip()
    if not run_id:
        raise ValueError(
            "mlflow_run_id absent du manifeste/rapport : "
            "le job ne peut pas être suivi dans MLflow."
        )
    return run_id


def _log_metric(
    client: MlflowClient,
    run_id: str,
    key: str,
    value: Any,
) -> None:
    if isinstance(value, bool) or value is None:
        return
    try:
        number = float(value)
    except (TypeError, ValueError):
        return
    if math.isfinite(number):
        client.log_metric(run_id, key, number)


def _log_param(
    client: MlflowClient,
    run_id: str,
    key: str,
    value: Any,
) -> None:
    if value is not None:
        client.log_param(run_id, key, str(value))


def log_training_run(
    job: dict[str, Any],
    report: dict[str, Any],
    adapter_dir: Path,
    report_path: Path,
    manifest_path: Path,
) -> str:
    """Ajoute les métriques et artefacts d'entraînement au run créé par Airflow."""
    run_id = require_run_id(job)
    client = get_client(job)
    client.get_run(run_id)

    params = {
        "base_model": report.get("model"),
        "training_strategy": report.get("training_strategy"),
        "dataset_path": report.get("dataset"),
        "validation_dataset": report.get("validation_dataset"),
        "dataset_sha256": job.get("dataset_sha256"),
        "previous_adapter": report.get("previous_adapter"),
        "gpu": report.get("gpu"),
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "max_length": 640,
        "learning_rate": 0.0001,
        "epochs": 1,
        "train_batch_size": 1,
        "gradient_accumulation_steps": 8,
    }
    for key, value in params.items():
        _log_param(client, run_id, key, value)

    metrics = {
        "training_loss": report.get("training_loss"),
        "validation_loss": report.get("validation_loss"),
        "perplexity": report.get("perplexity"),
        "global_steps": report.get("global_steps"),
        "duration_seconds": report.get("duration_seconds"),
        "gpu_peak_memory_gb": report.get("gpu_peak_memory_gb"),
        "dataset_examples": report.get("dataset_examples"),
        "usable_training_examples": report.get("usable_training_examples"),
        "excluded_training_examples": report.get("excluded_training_examples"),
        "usable_validation_examples": report.get("usable_validation_examples"),
        "excluded_validation_examples": report.get("excluded_validation_examples"),
    }
    for key, value in metrics.items():
        _log_metric(client, run_id, key, value)

    client.set_tags(
        run_id,
        {
            "stage": "TRAINING_COMPLETED",
            "training_status": "TRAINED",
            "job_id": str(report.get("job_id", "")),
            "candidate_adapter_path": str(adapter_dir),
        },
    )

    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter candidat introuvable : {adapter_dir}")
    if not report_path.is_file():
        raise FileNotFoundError(f"Rapport d'entraînement introuvable : {report_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifeste du job introuvable : {manifest_path}")

    # Les poids LoRA sont réellement téléversés dans le stockage d'artefacts MLflow.
    client.log_artifacts(
        run_id,
        str(adapter_dir),
        artifact_path="candidate_adapter",
    )
    client.log_artifact(
        run_id,
        str(report_path),
        artifact_path="training",
    )
    client.log_artifact(
        run_id,
        str(manifest_path),
        artifact_path="job",
    )
    return run_id


def log_evaluation_run(
    job: dict[str, Any],
    gate_input: dict[str, Any],
    gate_report: dict[str, Any],
    artifact_paths: Iterable[Path],
) -> str:
    """Journalise les résultats comparatifs et les décisions du Quality Gate."""
    run_id = require_run_id(job)
    client = get_client(job)
    client.get_run(run_id)

    decision = str(gate_report.get("final_decision", "UNKNOWN"))
    authorized = gate_report.get("deployment_authorized", False)
    client.set_tags(
        run_id,
        {
            "stage": "QUALITY_GATE_COMPLETED",
            "quality_gate_decision": decision,
            "deployment_authorized": str(bool(authorized)).lower(),
        },
    )

    checks = gate_report.get("checks", {})
    for name, result in checks.items():
        if isinstance(result, dict) and result.get("status"):
            client.set_tag(
                run_id,
                f"quality_gate.{name}",
                str(result["status"]),
            )

    validation = gate_input.get("validation", {})
    _log_metric(client, run_id, "validation.current_loss", validation.get("current_loss"))
    _log_metric(client, run_id, "validation.candidate_loss", validation.get("candidate_loss"))

    for section in ("general_benchmark", "customer_support"):
        comparison = gate_input.get(section, {})
        for model in ("current", "candidate"):
            stats = comparison.get(model, {})
            for field in ("total", "pass", "fail", "hold", "not_checked"):
                _log_metric(
                    client,
                    run_id,
                    f"{section}.{model}.{field}",
                    stats.get(field),
                )
        _log_metric(
            client,
            run_id,
            f"{section}.regression_count",
            len(comparison.get("regressions", [])),
        )

    safety = gate_input.get("safety", {})
    _log_metric(
        client,
        run_id,
        "safety.critical_failures",
        safety.get("critical_failures"),
    )
    _log_metric(
        client,
        run_id,
        "quality_gate.deployment_authorized",
        1 if authorized is True else 0,
    )

    for artifact in artifact_paths:
        path = Path(artifact)
        if path.is_file():
            client.log_artifact(
                run_id,
                str(path),
                artifact_path="evaluation",
            )

    return run_id


def finish_run(job: dict[str, Any], status: str = "FINISHED") -> None:
    run_id = require_run_id(job)
    client = get_client(job)
    client.set_terminated(run_id, status=status)


def mark_run_failed(job: dict[str, Any], error: str) -> None:
    run_id = str(job.get("mlflow_run_id") or "").strip()
    if not run_id:
        return
    client = get_client(job)
    client.set_tag(run_id, "stage", "FAILED")
    client.set_tag(run_id, "error", str(error)[:450])
    client.set_terminated(run_id, status="FAILED")
