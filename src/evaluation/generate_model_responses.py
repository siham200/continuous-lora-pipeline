import argparse
import csv
import gc
import json
import logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

DATASET_FILE = ROOT / "data" / "processed" / "cumulative" / "train_cumulative.jsonl"
ACCEPTED_ADAPTER = ROOT / "models" / "accepted_adapter"
REGISTRY_FILE = ROOT / "models" / "registry" / "adapter_registry.json"

METRICS_DIR = ROOT / "reports" / "metrics"
BENCHMARK_INPUT = METRICS_DIR / "benchmark_comparison.csv"
CUSTOMER_INPUT = METRICS_DIR / "qualitative_results.json"

BENCHMARK_OUTPUT = METRICS_DIR / "benchmark_current_candidate.csv"
CUSTOMER_OUTPUT = METRICS_DIR / "qualitative_current_candidate.json"

MAX_NEW_TOKENS = 256

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("response_generator")


def load_current_adapter():
    """Résout l'adaptateur CURRENT depuis le Registry, source de vérité."""

    if not REGISTRY_FILE.is_file():
        raise FileNotFoundError(
            f"Registry introuvable : {REGISTRY_FILE}"
        )

    with REGISTRY_FILE.open("r", encoding="utf-8") as file:
        registry = json.load(file)

    current_id = registry.get("current_adapter_id")
    adapters = registry.get("adapters", {})
    current = adapters.get(current_id, {})

    if not current_id or current.get("status") != "ACCEPTED":
        raise ValueError(
            "Le Registry ne contient pas d'adaptateur CURRENT ACCEPTED valide."
        )

    adapter_path = Path(current.get("adapter_path", "")).resolve()

    if not adapter_path.is_dir():
        raise FileNotFoundError(
            f"Adaptateur CURRENT introuvable : {adapter_path}"
        )

    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"adapter_config.json absent : {adapter_path}"
        )

    if not (
        (adapter_path / "adapter_model.safetensors").is_file()
        or (adapter_path / "adapter_model.bin").is_file()
    ):
        raise FileNotFoundError(
            f"Poids LoRA absents : {adapter_path}"
        )

    return adapter_path


def load_system_prompt():
    """Récupère le message système utilisé dans les données d'entraînement."""

    if not DATASET_FILE.is_file():
        raise FileNotFoundError(
            f"Dataset d'entraînement introuvable : {DATASET_FILE}"
        )

    with DATASET_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            messages = record.get("messages")

            if not isinstance(messages, list):
                continue

            for message in messages:
                if (
                    isinstance(message, dict)
                    and message.get("role") == "system"
                    and isinstance(message.get("content"), str)
                    and message["content"].strip()
                ):
                    return message["content"].strip()

    raise ValueError(
        "Aucun message système valide trouvé dans le dataset cumulatif."
    )


def load_tokenizer():
    logger.info("Chargement du tokenizer : %s", MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    if tokenizer.chat_template is None:
        raise RuntimeError("Le tokenizer ne possède aucun chat_template.")

    return tokenizer


def load_model(adapter_path=None):
    """Charge BASE ou BASE + un adaptateur LoRA, en 4 bits."""

    if not torch.cuda.is_available():
        raise RuntimeError("Aucun GPU CUDA disponible.")

    logger.info("GPU détecté : %s", torch.cuda.get_device_name(0))

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    logger.info("Chargement du modèle de base...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    if adapter_path is not None:
        adapter_path = Path(adapter_path).resolve()

        if not adapter_path.is_dir():
            raise FileNotFoundError(
                f"Adaptateur introuvable : {adapter_path}"
            )

        if not (adapter_path / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"adapter_config.json absent : {adapter_path}"
            )

        if not (adapter_path / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(
                f"adapter_model.safetensors absent : {adapter_path}"
            )

        logger.info("Chargement de l'adaptateur : %s", adapter_path)

        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=False,
        )

    model.eval()
    model.config.use_cache = True

    return model


def generate_answer(model, tokenizer, system_prompt, question):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    inputs = inputs.to("cuda")
    input_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    generated_tokens = output[0][input_length:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

    return answer


def load_benchmark_questions():
    if not BENCHMARK_INPUT.is_file():
        raise FileNotFoundError(
            f"Benchmark introuvable : {BENCHMARK_INPUT}"
        )

    with BENCHMARK_INPUT.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("Le fichier benchmark ne contient aucune question.")

    required = {"id", "category", "question", "expected"}

    missing = required - set(rows[0].keys())

    if missing:
        raise ValueError(
            f"Colonnes manquantes dans le benchmark : {sorted(missing)}"
        )

    return rows


def load_customer_questions():
    if not CUSTOMER_INPUT.is_file():
        raise FileNotFoundError(
            f"Questions Customer Support introuvables : {CUSTOMER_INPUT}"
        )

    with CUSTOMER_INPUT.open("r", encoding="utf-8-sig") as file:
        rows = json.load(file)

    if not isinstance(rows, list) or not rows:
        raise ValueError(
            "Le fichier Customer Support doit contenir une liste non vide."
        )

    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not row.get("question"):
            raise ValueError(
                f"Question Customer Support invalide à l'index {index}."
            )

    return rows


def save_benchmark(rows, results):
    output_rows = []

    for row in rows:
        item = {
            "id": row["id"],
            "category": row["category"],
            "question": row["question"],
            "expected": row["expected"],
        }

        item.update(results.get(row["question"], {}))
        output_rows.append(item)

    columns = [
        "id",
        "category",
        "question",
        "expected",
        "BASE",
        "CURRENT",
        "CANDIDATE",
    ]

    with BENCHMARK_OUTPUT.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(output_rows)

    logger.info("Benchmark enregistré : %s", BENCHMARK_OUTPUT)


def save_customer(rows, results):
    output_rows = []

    for row in rows:
        item = {
            "question": row["question"],
            "base_answer": results.get(row["question"], {}).get("BASE", ""),
            "current_answer": results.get(row["question"], {}).get(
                "CURRENT", ""
            ),
            "candidate_answer": results.get(row["question"], {}).get(
                "CANDIDATE", ""
            ),
        }
        output_rows.append(item)

    with CUSTOMER_OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(
            output_rows,
            file,
            ensure_ascii=False,
            indent=2,
        )

    logger.info("Customer Support enregistré : %s", CUSTOMER_OUTPUT)


def main():
    parser = argparse.ArgumentParser(
        description="Génération comparative BASE / CURRENT / CANDIDATE."
    )

    parser.add_argument(
        "--candidate-adapter",
        type=str,
        default=None,
        help="Chemin vers le nouvel adaptateur candidat.",
    )

    parser.add_argument("--max-questions", type=int, default=None, help="Limiter le nombre de questions pour un test.")
    args = parser.parse_args()

    current_adapter = load_current_adapter()

    if args.candidate_adapter:
        candidate_path = Path(args.candidate_adapter).resolve()

        if not candidate_path.is_dir():
            raise FileNotFoundError(
                f"Adaptateur candidat introuvable : {candidate_path}"
            )
    else:
        candidate_path = None

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    system_prompt = load_system_prompt()
    tokenizer = load_tokenizer()

    benchmark_rows = load_benchmark_questions()
    customer_rows = load_customer_questions()

    all_questions = [
        row["question"] for row in benchmark_rows
    ] + [
        row["question"] for row in customer_rows
    ]

    if args.max_questions is not None:
        if args.max_questions < 1:
            raise ValueError("--max-questions doit être supérieur à zéro.")
        all_questions = all_questions[:args.max_questions]

    results = {
        question: {}
        for question in all_questions
    }

    models_to_run = [
        ("BASE", None),
        ("CURRENT", current_adapter),
    ]

    if candidate_path is not None:
        models_to_run.append(("CANDIDATE", candidate_path))

    logger.info("Nombre de questions à traiter : %d", len(all_questions))
    logger.info(
        "Modèles à comparer : %s",
        ", ".join(name for name, _ in models_to_run),
    )

    for model_name, adapter_path in models_to_run:
        logger.info("=" * 60)
        logger.info("Évaluation du modèle : %s", model_name)
        logger.info("=" * 60)

        model = load_model(adapter_path)

        try:
            for index, question in enumerate(all_questions, start=1):
                logger.info(
                    "%s : question %d/%d",
                    model_name,
                    index,
                    len(all_questions),
                )

                answer = generate_answer(
                    model,
                    tokenizer,
                    system_prompt,
                    question,
                )

                results[question][model_name] = answer

        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()

        # Sauvegarde après chaque modèle pour conserver les résultats
        # déjà générés si un modèle suivant rencontre une erreur.
        save_benchmark(benchmark_rows, results)
        save_customer(customer_rows, results)

    logger.info("=" * 60)
    logger.info("GÉNÉRATION TERMINÉE")
    logger.info("Benchmark : %s", BENCHMARK_OUTPUT)
    logger.info("Customer Support : %s", CUSTOMER_OUTPUT)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()