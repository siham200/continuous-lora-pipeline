
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = ROOT / "reports" / "metrics"

BENCHMARK_REPORT = METRICS_DIR / "benchmark_evaluation_report.json"
CUSTOMER_SUPPORT_REPORT = (
    METRICS_DIR / "customer_support_evaluation_report.json"
)

OUTPUT_FILE = METRICS_DIR / "quality_gate_input.json"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Rapport introuvable : {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def convert_stats(stats):
    """Convertit les statistiques vers le format du Quality Gate."""
    return {
        "TOTAL": stats.get("total", 0),
        "PASS": stats.get("pass", 0),
        "FAIL": stats.get("fail", 0),
        "HOLD": stats.get("hold", 0),
        "NOT_CHECKED": stats.get("not_checked", 0),
    }


def build_input():
    benchmark = load_json(BENCHMARK_REPORT)
    customer_support = load_json(CUSTOMER_SUPPORT_REPORT)

    # Les rapports BASE / ADAPTER ne représentent pas
    # nécessairement CURRENT / CANDIDATE.
    # On conserve donc les résultats sans inventer de comparaison.

    gate_input = {
        "mode": "BASE_ADAPTER_PRELIMINARY",

        "current": {
            "adapter_id": "adapter-cycle-05",
            "adapter_path": None
        },

        "candidate": {
            "adapter_id": "adapter-cycle-06",
            "adapter_path": None,
            "training": {
                "completed": None,
                "training_loss": None,
                "global_steps": None
            }
        },

        "general_benchmark": {
            "evaluation_complete": benchmark.get(
                "data_complete", False
            ),
            "base": convert_stats(
                benchmark["models"]["BASE"]
            ),
            "adapter": convert_stats(
                benchmark["models"]["ADAPTER"]
            ),
            "regressions": [],
            "comparison_ready": False
        },

        "customer_support": {
            "evaluation_complete": False,
            "base": convert_stats(
                customer_support["models"]["BASE"]
            ),
            "adapter": convert_stats(
                customer_support["models"]["ADAPTER"]
            ),
            "semantic_review_required": (
                customer_support.get("models", {})
                .get("ADAPTER", {})
                .get("semantic_review_required", True)
            ),
            "comparison_ready": False
        },

        "safety": {
            "evaluation_complete": False,
            "critical_failures": None
        }
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(gate_input, file, indent=4, ensure_ascii=False)

    print("Quality Gate input generated successfully.")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    build_input()
