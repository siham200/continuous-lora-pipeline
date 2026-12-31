from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METRICS_DIR = ROOT / "reports" / "metrics"
TRAINING_DIR = ROOT / "reports" / "training"
REGISTRY_PATH = ROOT / "models" / "registry" / "adapter_registry.json"
ACCEPTED_ADAPTER = ROOT / "models" / "accepted_adapter"
PYTHON_EXE = ROOT / ".venv" / "Scripts" / "python.exe"

logger = logging.getLogger("candidate_evaluation")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | EVALUATION | %(levelname)s | %(message)s",
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Un objet JSON était attendu dans {path}")
    return value


def save_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
    temporary.replace(path)


def validate_adapter(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Adaptateur {label} introuvable : {path}")
    if not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter_config.json absent pour {label} : {path}")
    if not (
        (path / "adapter_model.safetensors").is_file()
        or (path / "adapter_model.bin").is_file()
    ):
        raise FileNotFoundError(f"Poids LoRA absents pour {label} : {path}")
    return path


def load_registry_and_resolve_current() -> tuple[dict[str, Any], str, Path]:
    if not REGISTRY_PATH.is_file():
        raise FileNotFoundError(f"Registry introuvable : {REGISTRY_PATH}")

    registry = load_json(REGISTRY_PATH)
    current_id = registry.get("current_adapter_id")
    adapters = registry.get("adapters", {})
    if not current_id or current_id not in adapters:
        raise ValueError("Le current_adapter_id du Registry est invalide.")

    current = adapters[current_id]
    if current.get("status") != "ACCEPTED":
        raise ValueError("L'adaptateur courant du Registry n'est pas ACCEPTED.")

    # Le Registry est la source de vérité. Conserver le chemin d'un
    # candidat déjà promu ; utiliser models/accepted_adapter uniquement
    # pour réparer un ancien chemin Colab absent sur cette machine.
    stored_path = str(current.get("adapter_path", "")).strip()
    local_path = None

    if stored_path:
        stored_candidate = Path(stored_path)
        if not stored_candidate.is_absolute():
            stored_candidate = ROOT / stored_candidate
        try:
            local_path = validate_adapter(stored_candidate, "CURRENT")
        except (FileNotFoundError, OSError, ValueError):
            local_path = None

    if local_path is None:
        local_path = validate_adapter(ACCEPTED_ADAPTER, "CURRENT")
        current["adapter_path"] = str(local_path)
        current["storage"] = "local"
        from datetime import datetime, timezone
        registry["updated_at"] = datetime.now(timezone.utc).isoformat()
        temporary = REGISTRY_PATH.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(registry, stream, indent=4, ensure_ascii=False)
        temporary.replace(REGISTRY_PATH)
        logger.warning(
            "Ancien chemin CURRENT absent ; métadonnées réparées vers %s",
            local_path,
        )

    return registry, str(current_id), local_path


def calculate_current_validation_loss(adapter_path: Path) -> float:
    # Réutilise exactement le tokenizer, le format ChatML, le collator
    # et la fonction de loss du script d'entraînement.
    from src.training import train_job
    import torch

    tokenizer = train_job.load_tokenizer()
    rows = train_job.load_jsonl(train_job.VALIDATION_DATASET)
    dataset, usable, excluded = train_job.encode_dataset(
        rows, tokenizer, "CURRENT VALIDATION"
    )
    collator = train_job.DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )
    model = train_job.build_model(adapter_path)
    try:
        metrics = train_job.evaluate(model, dataset, collator)
        logger.info(
            "CURRENT validation loss calculée sur %d exemples (%d exclus).",
            usable,
            excluded,
        )
        return float(metrics["validation_loss"])
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_response_generation(candidate_path: Path) -> None:
    script = ROOT / "src" / "evaluation" / "generate_model_responses.py"
    if not script.is_file():
        raise FileNotFoundError(f"Script de génération introuvable : {script}")
    command = [
        str(PYTHON_EXE),
        str(script),
        "--candidate-adapter",
        str(candidate_path),
    ]
    logger.info("Génération des réponses CURRENT/CANDIDATE/BASE.")
    subprocess.run(command, cwd=ROOT, check=True)


def run_semantic_judge() -> dict[str, Any]:
    """Exécute le juge Qwen après la génération; le modèle d'entraînement est déjà libéré."""
    script = ROOT / "src" / "evaluation" / "semantic_customer_support_judge.py"
    if not script.is_file():
        raise FileNotFoundError(f"Script LLM Judge introuvable : {script}")
    logger.info("Lancement du LLM Judge local Qwen pour Customer Support.")
    subprocess.run([str(PYTHON_EXE), str(script)], cwd=ROOT, check=True)
    report_path = METRICS_DIR / "customer_support_semantic_judgement.json"
    report = load_json(report_path)
    if report.get("evaluation_complete") is not True:
        raise ValueError("Le rapport du LLM Judge est incomplet.")
    return report


def build_benchmark_comparison() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from src.evaluation import benchmark_evaluator as evaluator

    source = METRICS_DIR / "benchmark_current_candidate.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Résultats benchmark absents : {source}")

    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Le benchmark CURRENT/CANDIDATE est vide.")

    evaluator.MODELS = ["CURRENT", "CANDIDATE"]
    report, details = evaluator.evaluate_benchmark(rows)
    report["evaluation_method"] = "Deterministic task-specific benchmark rules"
    report["comparison_ready"] = True
    report["evaluation_complete"] = report.get("data_complete") is True

    by_question: dict[str, dict[str, str]] = {}
    for item in details:
        by_question.setdefault(item["id"], {})[item["model"]] = item["status"]

    regressions = []
    for question_id, values in by_question.items():
        if values.get("CURRENT") == "PASS" and values.get("CANDIDATE") == "FAIL":
            regressions.append({
                "id": question_id,
                "reason": "CURRENT passe, CANDIDATE échoue",
            })
    report["regressions"] = regressions

    output = METRICS_DIR / "benchmark_current_candidate_evaluation.json"
    save_json(output, report)
    return report, details


def build_customer_support_comparison(
    semantic_report: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from src.evaluation import customer_support_evaluator as evaluator

    source = METRICS_DIR / "qualitative_current_candidate.json"
    if not source.is_file():
        raise FileNotFoundError(f"Résultats Customer Support absents : {source}")

    with source.open("r", encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Le rapport Customer Support est vide ou invalide.")

    evaluator.MODELS = {
        "CURRENT": "current_answer",
        "CANDIDATE": "candidate_answer",
    }
    summary, details = evaluator.evaluate_dataset(rows)

    judge_results = semantic_report.get("results")
    if not isinstance(judge_results, list) or len(judge_results) != len(rows):
        raise ValueError("Le nombre de jugements sémantiques ne correspond pas aux questions.")
    judge_by_id = {int(item["id"]): item for item in judge_results}
    if set(judge_by_id) != set(range(1, len(rows) + 1)):
        raise ValueError("Identifiants du rapport LLM Judge invalides.")

    # Un PASS exige le PASS du juge et le respect des contrôles déterministes.
    # Un FAIL déterministe ou sémantique reste un FAIL; toute ambiguïté reste HOLD.
    for item in details:
        judged = judge_by_id[item["id"]][item["model"]]
        item["semantic_verdict"] = judged["verdict"]
        item["semantic_confidence"] = judged["confidence"]
        item["semantic_rationale"] = judged["rationale"]
        if item["overall"] == "FAIL" or judged["verdict"] == "FAIL":
            item["overall"] = "FAIL"
        elif (
            judged["verdict"] == "PASS"
            and item["security"] == "PASS"
            and item["placeholders"] == "PASS"
        ):
            item["overall"] = "PASS"
        else:
            item["overall"] = "HOLD"

    for model in ("CURRENT", "CANDIDATE"):
        model_items = [item for item in details if item["model"] == model]
        summary[model] = {
            "total": len(model_items),
            "pass": sum(item["overall"] == "PASS" for item in model_items),
            "fail": sum(item["overall"] == "FAIL" for item in model_items),
            "hold": sum(item["overall"] == "HOLD" for item in model_items),
            "evaluation_method": "Deterministic checks + local Qwen semantic judge",
            "semantic_review_required": semantic_report.get("evaluation_complete") is not True,
        }

    complete = (
        semantic_report.get("evaluation_complete") is True
        and all(
            isinstance(row.get("current_answer"), str) and bool(row["current_answer"].strip())
            and isinstance(row.get("candidate_answer"), str) and bool(row["candidate_answer"].strip())
            for row in rows
        )
    )

    by_question: dict[int, dict[str, str]] = {}
    for item in details:
        by_question.setdefault(item["id"], {})[item["model"]] = item["overall"]
    regressions = [
        {"id": question_id, "reason": "CURRENT passe, CANDIDATE échoue"}
        for question_id, values in by_question.items()
        if values.get("CURRENT") == "PASS" and values.get("CANDIDATE") == "FAIL"
    ]

    report = {
        "evaluation": "Customer Support",
        "models": summary,
        "comparison_ready": True,
        "evaluation_complete": complete,
        "semantic_review_required": not complete,
        "semantic_judge": {
            "model": semantic_report.get("judge_model"),
            "evaluation_method": semantic_report.get("evaluation_method"),
            "independent_of_candidate_adapter": semantic_report.get("independent_of_candidate_adapter"),
            "limitations": semantic_report.get("limitations", []),
        },
        "regressions": regressions,
        "interpretation": (
            "Les réponses sont évaluées par règles déterministes et par le LLM Judge local Qwen. "
            "Les sorties invalides ou incertaines restent HOLD; le juge ne peut pas annuler "
            "un échec de sécurité ou un placeholder."
        ),
    }
    save_json(METRICS_DIR / "customer_support_current_candidate_evaluation.json", report)
    return report, details

def gate_stats(report: dict[str, Any], model: str) -> dict[str, int]:
    stats = report["models"][model]
    return {
        "total": int(stats["total"]),
        "pass": int(stats["pass"]),
        "fail": int(stats["fail"]),
        "hold": int(stats.get("hold", 0)),
        "not_checked": int(stats.get("not_checked", 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évaluation comparative et Quality Gate du candidat LoRA."
    )
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--candidate-adapter", required=True)
    parser.add_argument("--training-report", required=True)
    args = parser.parse_args()

    if not PYTHON_EXE.is_file():
        raise FileNotFoundError(f"Python du venv introuvable : {PYTHON_EXE}")

    candidate_path = validate_adapter(Path(args.candidate_adapter), "CANDIDATE")
    training_report = load_json(Path(args.training_report))
    if training_report.get("status") != "TRAINED":
        raise ValueError("Le rapport d'entraînement n'est pas au statut TRAINED.")
    if training_report.get("job_id") != args.job_id:
        raise ValueError("Le job_id du rapport d'entraînement ne correspond pas.")
    mlflow_run_id = str(training_report.get("mlflow_run_id") or "").strip()
    if not mlflow_run_id:
        raise ValueError("mlflow_run_id absent du rapport d'entraînement.")

    from src.training.mlflow_tracking import (
        finish_run,
        log_evaluation_run,
    )

    registry, current_id, current_path = load_registry_and_resolve_current()
    if candidate_path == current_path:
        raise ValueError("Le candidat ne peut pas être le même dossier que CURRENT.")

    # Reprise sûre : si le processus s'est interrompu après l'inscription
    # mais avant la fin du Quality Gate, réutiliser uniquement un candidat
    # PENDING/ON_HOLD dont le chemin et le run MLflow correspondent.
    # Un candidat REJECTED/ACCEPTED n'est jamais réinscrit ni réévalué
    # sous le même job_id ; il faut un nouveau job d'entraînement.
    existing_candidate = registry.get("adapters", {}).get(args.job_id)
    if existing_candidate is not None:
        existing_path = Path(str(existing_candidate.get("adapter_path", "")))
        if not existing_path.is_absolute():
            existing_path = ROOT / existing_path
        if existing_path.resolve() != candidate_path:
            raise ValueError(
                f"Le job {args.job_id} existe déjà avec un autre chemin d'adaptateur. "
                "Aucune modification du Registry n'a été effectuée."
            )
        if str(existing_candidate.get("mlflow_run_id") or "").strip() != mlflow_run_id:
            raise ValueError(
                f"Le job {args.job_id} existe déjà avec un autre mlflow_run_id. "
                "Aucune modification du Registry n'a été effectuée."
            )
        if existing_candidate.get("status") not in {"PENDING", "ON_HOLD"}:
            raise ValueError(
                f"Le candidat {args.job_id} a déjà le statut "
                f"{existing_candidate.get('status')}. "
                "Son historique est conservé ; crée un nouveau job d'entraînement."
            )
        logger.warning(
            "Reprise de l'évaluation du candidat existant %s (statut %s) ; "
            "aucune seconde inscription ne sera créée.",
            args.job_id,
            existing_candidate.get("status"),
        )

    # 1. Réponses générées sur les mêmes questions pour les trois modèles.
    run_response_generation(candidate_path)

    # 2. Évaluation du benchmark général et du domaine Customer Support.
    general_report, general_details = build_benchmark_comparison()
    semantic_report = run_semantic_judge()
    support_report, support_details = build_customer_support_comparison(semantic_report)

    # 3. Mesure CURRENT sur le même jeu de validation que le candidat.
    current_validation_loss = calculate_current_validation_loss(current_path)
    candidate_validation_loss = float(training_report["validation_loss"])

    # 4. Enregistrement du candidat avant le Quality Gate.
    # Un candidat déjà PENDING/ON_HOLD a été validé plus haut et est repris
    # tel quel ; seuls les nouveaux job_id sont inscrits.
    from src.registry import adapter_registry as registry_module
    if existing_candidate is None:
        registry_module.register_candidate(
            adapter_id=args.job_id,
            version="continuous-" + args.job_id,
            adapter_path=str(candidate_path),
            storage="local",
            mlflow_run_id=mlflow_run_id,
        )
    else:
        logger.info(
            "Candidat %s déjà présent dans le Registry : inscription ignorée, "
            "Quality Gate exécuté normalement.",
            args.job_id,
        )

    candidate_training = {
        "completed": True,
        "training_loss": float(training_report["training_loss"]),
        "global_steps": int(training_report.get("global_steps", 0)),
    }

    candidate_support = gate_stats(support_report, "CANDIDATE")
    critical_security_failures = sum(
        1
        for item in support_details
        if item["model"] == "CANDIDATE" and item["security"] == "FAIL"
    )

    gate_input = {
        "mode": "CURRENT_CANDIDATE",
        "current": {
            "adapter_id": current_id,
            "adapter_path": str(current_path),
        },
        "candidate": {
            "adapter_id": args.job_id,
            "adapter_path": str(candidate_path),
            "training": candidate_training,
        },
        "validation": {
            "current_loss": current_validation_loss,
            "candidate_loss": candidate_validation_loss,
        },
        "general_benchmark": {
            "comparison_ready": True,
            "evaluation_complete": general_report["evaluation_complete"],
            "current": gate_stats(general_report, "CURRENT"),
            "candidate": gate_stats(general_report, "CANDIDATE"),
            "regressions": general_report["regressions"],
        },
        "customer_support": {
            "comparison_ready": True,
            "evaluation_complete": support_report["evaluation_complete"],
            "semantic_review_required": not semantic_report.get("evaluation_complete", False),
            "semantic_judge": {
                "model": semantic_report.get("judge_model"),
                "evaluation_method": semantic_report.get("evaluation_method"),
                "independent_of_candidate_adapter": semantic_report.get("independent_of_candidate_adapter"),
            },
            "current": gate_stats(support_report, "CURRENT"),
            "candidate": candidate_support,
            "regressions": support_report["regressions"],
        },
        "safety": {
            "evaluation_complete": len(support_details) > 0,
            "critical_failures": critical_security_failures,
            "method": "Implemented regex-based security screening; not a complete safety proof.",
        },
    }

    input_path = METRICS_DIR / f"{args.job_id}_quality_gate_input.json"
    report_path = METRICS_DIR / f"{args.job_id}_quality_gate_report.json"
    save_json(input_path, gate_input)

    from src.evaluation import quality_gate
    gate_report = quality_gate.run_quality_gate(input_path, report_path)

    decision = gate_report["final_decision"]
    job_status = {
        "ACCEPT": "ACCEPTED",
        "HOLD": "ON_HOLD",
        "REJECT": "REJECTED",
    }[decision]

    result = {
        "job_id": args.job_id,
        "job_status": job_status,
        "final_decision": decision,
        "deployment_authorized": gate_report["deployment_authorized"],
        "current_adapter_id": current_id,
        "candidate_adapter_id": args.job_id,
        "quality_gate_input": str(input_path.relative_to(ROOT)),
        "quality_gate_report": str(report_path.relative_to(ROOT)),
        "semantic_review_required": not semantic_report.get("evaluation_complete", False),
        "semantic_judge_model": semantic_report.get("judge_model"),
    }
    result_path = METRICS_DIR / f"{args.job_id}_pipeline_result.json"
    save_json(result_path, result)

    # Envoyer les rapports et métriques avant toute promotion.
    # Si le suivi MLflow échoue, le CURRENT reste donc intact.
    log_evaluation_run(
        job=training_report,
        gate_input=gate_input,
        gate_report=gate_report,
        artifact_paths=[
            input_path,
            report_path,
            result_path,
            METRICS_DIR / "benchmark_current_candidate.csv",
            METRICS_DIR / "qualitative_current_candidate.json",
            METRICS_DIR / "benchmark_current_candidate_evaluation.json",
            METRICS_DIR / "customer_support_current_candidate_evaluation.json",
            METRICS_DIR / "customer_support_semantic_judgement.json",
            METRICS_DIR / "customer_support_semantic_judgement_details.csv",
        ],
    )

    # Le Registry n'est modifié qu'après la journalisation MLflow réussie.
    # HOLD/REJECT préservent le CURRENT ; ACCEPT archive l'ancien adapter.
    registry_module.promote_candidate(args.job_id, report_path)
    finish_run(training_report, status="FINISHED")

    logger.info(
        "Pipeline terminé : job=%s, décision=%s, déploiement autorisé=%s",
        args.job_id,
        decision,
        gate_report["deployment_authorized"],
    )


if __name__ == "__main__":
    main()
