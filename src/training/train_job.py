import argparse
import gc
import json
import logging
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


# ============================================================
# CONFIGURATION GENERALE
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.mlflow_tracking import log_training_run

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

MAX_LENGTH = 640
SEED = 42

CUMULATIVE_DATASET = (
    ROOT / "data" / "processed" / "cumulative" / "train_cumulative.jsonl"
)

VALIDATION_DATASET = (
    ROOT / "data" / "processed" / "validation.jsonl"
)

REGISTRY_FILE = (
    ROOT / "models" / "registry" / "adapter_registry.json"
)

LOCAL_ACCEPTED_ADAPTER = (
    ROOT / "models" / "accepted_adapter"
)

CANDIDATES_DIR = ROOT / "models" / "candidates"
REPORTS_DIR = ROOT / "reports" / "training"


LORA_CONFIG = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | TRAINING | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# UTILITAIRES
# ============================================================

def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path):
    rows = []

    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                row = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSON invalide à la ligne {line_number}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"Exemple invalide à la ligne {line_number}: "
                    "un objet JSON était attendu."
                )

            rows.append(row)

    if not rows:
        raise ValueError(f"Le fichier est vide : {path}")

    return rows


def resolve_path(value):
    path = Path(value)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


# ============================================================
# VERIFICATION DU DATASET CUMULATIF
# ============================================================

def find_dataset(job):

    expected_path = CUMULATIVE_DATASET.resolve()

    value = job.get("dataset_path")

    if value:
        dataset_path = resolve_path(value)

        if dataset_path != expected_path:
            raise ValueError(
                "Le job ne pointe pas vers le dataset cumulatif attendu.\n"
                f"Dataset reçu : {dataset_path}\n"
                f"Dataset attendu : {expected_path}"
            )

    else:
        dataset_path = expected_path

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset cumulatif introuvable : {dataset_path}"
        )

    if not dataset_path.is_file():
        raise ValueError(
            f"Le chemin du dataset n'est pas un fichier : {dataset_path}"
        )

    return dataset_path


# ============================================================
# VERIFICATION DES MESSAGES
# ============================================================

def normalize_messages(row):

    messages = row.get("messages")

    if not isinstance(messages, list):
        raise ValueError(
            "Champ 'messages' absent ou invalide."
        )

    roles = []

    for item in messages:

        if not isinstance(item, dict):
            raise ValueError("Un message n'est pas un objet JSON.")

        role = item.get("role")
        content = item.get("content")

        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Role non autorisé : {role}")

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"Contenu vide ou invalide pour le rôle {role}."
            )

        roles.append(role)

    if roles != ["system", "user", "assistant"]:
        raise ValueError(
            "Format attendu : system / user / assistant. "
            f"Format reçu : {roles}"
        )

    return messages


# ============================================================
# TOKENIZER
# ============================================================

def load_tokenizer():

    logger.info("Chargement du tokenizer : %s", MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    if tokenizer.chat_template is None:
        raise RuntimeError(
            "Le chat template du tokenizer est absent."
        )

    return tokenizer


# ============================================================
# ENCODAGE DES EXEMPLES
# ============================================================

def encode_record(row, tokenizer):

    messages = normalize_messages(row)

    prefix = tokenizer.apply_chat_template(
        messages[:2],
        tokenize=True,
        add_generation_prompt=True,
    )

    full = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )

    if full[:len(prefix)] != prefix:
        raise ValueError(
            "Le préfixe system/user ne correspond pas "
            "au début de la conversation complète."
        )

    # Les exemples trop longs sont exclus pour éviter
    # une troncature incorrecte des réponses assistant.
    if len(full) > MAX_LENGTH:
        return None

    labels = (
        [-100] * len(prefix)
        + full[len(prefix):]
    )

    if not any(token != -100 for token in labels):
        return None

    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": labels,
    }


def encode_dataset(rows, tokenizer, dataset_name):

    encoded = []
    excluded = 0

    for index, row in enumerate(rows, 1):

        try:
            item = encode_record(row, tokenizer)

        except Exception as exc:
            raise ValueError(
                f"Erreur dans {dataset_name}, exemple {index}: {exc}"
            ) from exc

        if item is None:
            excluded += 1
        else:
            encoded.append(item)

    if not encoded:
        raise ValueError(
            f"Aucun exemple utilisable dans {dataset_name}."
        )

    logger.info(
        "%s : %s exemples utilisables, %s exclus.",
        dataset_name,
        len(encoded),
        excluded,
    )

    return Dataset.from_list(encoded), len(encoded), excluded


# ============================================================
# RECUPERATION DE L'ADAPTER ACCEPTE
# ============================================================

def find_accepted_adapter():

    registry_adapter_path = None
    current_adapter_id = None

    if REGISTRY_FILE.exists():

        try:
            registry = load_json(REGISTRY_FILE)

            current_adapter_id = registry.get(
                "current_adapter_id"
            )

            adapters = registry.get("adapters", {})

            current_adapter = adapters.get(
                current_adapter_id,
                {},
            )

            if current_adapter.get("status") == "ACCEPTED":

                value = current_adapter.get("adapter_path")

                if value:
                    registry_adapter_path = resolve_path(value)

                    if (
                        registry_adapter_path.exists()
                        and (
                            registry_adapter_path
                            / "adapter_config.json"
                        ).exists()
                    ):
                        logger.info(
                            "Adapter accepté trouvé dans le registre : %s",
                            registry_adapter_path,
                        )

                        return registry_adapter_path

        except Exception as exc:
            logger.warning(
                "Impossible de lire correctement le registre : %s",
                exc,
            )

    # Le registre actuel contient un ancien chemin Google Drive/Colab.
    # On utilise alors la copie locale de l'adapter accepté.

    if (
        LOCAL_ACCEPTED_ADAPTER.exists()
        and (
            LOCAL_ACCEPTED_ADAPTER
            / "adapter_config.json"
        ).exists()
    ):

        logger.info(
            "Utilisation de l'adapter accepté local : %s",
            LOCAL_ACCEPTED_ADAPTER,
        )

        return LOCAL_ACCEPTED_ADAPTER

    logger.warning(
        "Aucun adapter accepté local valide trouvé. "
        "Le prochain entraînement commencera depuis le modèle de base."
    )

    return None


# ============================================================
# CHARGEMENT DU MODELE QLoRA
# ============================================================

def load_base_model():

    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU CUDA indisponible. "
            "Le GPU NVIDIA doit être accessible depuis Windows."
        )

    logger.info(
        "GPU détecté : %s",
        torch.cuda.get_device_name(0),
    )

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    model.config.use_cache = False

    return model


def build_model(previous_adapter=None):

    model = load_base_model()

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    if previous_adapter is not None:

        logger.info(
            "Reprise depuis l'adapter accepté : %s",
            previous_adapter,
        )

        model = PeftModel.from_pretrained(
            model,
            str(previous_adapter),
            is_trainable=True,
        )

    else:

        logger.info(
            "Création d'un nouvel adapter LoRA."
        )

        model = get_peft_model(
            model,
            LORA_CONFIG,
        )

    model.config.use_cache = False

    model.print_trainable_parameters()

    return model


# ============================================================
# EVALUATION
# ============================================================

def evaluate(model, dataset, collator):

    logger.info(
        "Evaluation sur %s exemples.",
        len(dataset),
    )

    model.eval()

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
    )

    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():

        for batch in loader:

            batch = {
                key: value.to("cuda")
                for key, value in batch.items()
            }

            outputs = model(**batch)

            loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "La validation a produit une loss non finie."
                )

            total_loss += loss.item()
            total_examples += 1

    if total_examples == 0:
        raise RuntimeError(
            "Aucun exemple disponible pour l'évaluation."
        )

    average_loss = total_loss / total_examples

    perplexity = float(
        np.exp(min(average_loss, 20))
    )

    return {
        "validation_loss": float(average_loss),
        "perplexity": perplexity,
        "validation_examples": total_examples,
    }


# ============================================================
# ENTRAINEMENT PRINCIPAL
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Entraînement continu QLoRA"
    )

    parser.add_argument(
        "--job-file",
        required=True,
        help="Chemin du manifeste du job.",
    )

    args = parser.parse_args()

    job_path = resolve_path(args.job_file)

    if not job_path.exists():
        raise FileNotFoundError(
            f"Manifeste du job introuvable : {job_path}"
        )

    job = load_json(job_path)

    if not str(job.get("mlflow_run_id") or "").strip():
        raise ValueError(
            "mlflow_run_id absent du manifeste : le job doit être créé par Airflow avec son run MLflow."
        )

    job_id = str(
        job.get("job_id")
        or job.get("id")
        or job_path.stem
    )

    dataset_path = find_dataset(job)

    validation_path = VALIDATION_DATASET.resolve()

    if not validation_path.exists():
        raise FileNotFoundError(
            f"Fichier de validation introuvable : {validation_path}"
        )

    output_dir = CANDIDATES_DIR / job_id

    report_path = REPORTS_DIR / f"{job_id}_training.json"

    if output_dir.exists():
        raise FileExistsError(
            f"Le dossier candidat existe déjà : {output_dir}"
        )

    logger.info("=" * 60)
    logger.info("DEMARRAGE DE L'ENTRAINEMENT CONTINU")
    logger.info("=" * 60)

    logger.info("Job : %s", job_id)
    logger.info("Modèle : %s", MODEL_NAME)
    logger.info("Dataset cumulatif : %s", dataset_path)
    logger.info("Dataset validation : %s", validation_path)

    # Reproductibilité

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.cuda.reset_peak_memory_stats()

    start_time = time.time()

    # Chargement des données

    tokenizer = load_tokenizer()

    training_rows = load_jsonl(dataset_path)
    validation_rows = load_jsonl(validation_path)

    train_ds, train_usable, train_excluded = encode_dataset(
        training_rows,
        tokenizer,
        "TRAINING",
    )

    validation_ds, validation_usable, validation_excluded = (
        encode_dataset(
            validation_rows,
            tokenizer,
            "VALIDATION",
        )
    )

    logger.info(
        "Exemples d'entraînement : %s",
        train_usable,
    )

    logger.info(
        "Exemples de validation : %s",
        validation_usable,
    )

    # Collator

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

    # Reprise depuis le dernier adapter accepté

    previous_adapter = find_accepted_adapter()

    model = build_model(previous_adapter)

    # Création du dossier candidat

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # Paramètres d'entraînement

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),

        num_train_epochs=1,

        learning_rate=1e-4,

        per_device_train_batch_size=1,

        gradient_accumulation_steps=8,

        weight_decay=0.01,

        warmup_ratio=0.03,

        lr_scheduler_type="cosine",

        logging_steps=10,

        save_strategy="no",

        fp16=True,

        bf16=False,

        gradient_checkpointing=True,

        max_grad_norm=0.3,

        optim="paged_adamw_8bit",

        report_to="none",

        seed=SEED,

        data_seed=SEED,

        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    # Entraînement

    logger.info("Début de l'entraînement QLoRA.")

    train_result = trainer.train()

    logger.info(
        "Entraînement terminé. Loss : %.6f",
        train_result.training_loss,
    )

    # Evaluation sur le fichier fixe validation.jsonl

    validation_metrics = evaluate(
        trainer.model,
        validation_ds,
        collator,
    )

    # Sauvegarde du candidat

    adapter_dir = output_dir / "adapter"

    logger.info(
        "Sauvegarde du nouvel adapter candidat : %s",
        adapter_dir,
    )

    trainer.model.save_pretrained(
        adapter_dir,
    )

    tokenizer.save_pretrained(
        adapter_dir,
    )

    if not (
        adapter_dir / "adapter_config.json"
    ).exists():

        raise RuntimeError(
            "La sauvegarde de l'adapter est incomplète."
        )

    if not (
        adapter_dir / "adapter_model.safetensors"
    ).exists() and not (
        adapter_dir / "adapter_model.bin"
    ).exists():

        raise RuntimeError(
            "Le fichier des poids de l'adapter est absent."
        )

    # Rapport d'entraînement

    report = {
        "job_id": job_id,

        "mlflow_run_id": str(job["mlflow_run_id"]),

        "mlflow_tracking_uri": job.get("mlflow_tracking_uri"),

        "status": "TRAINED",

        "model": MODEL_NAME,

        "training_strategy": "CUMULATIVE_DATASET",

        "previous_adapter": (
            str(previous_adapter)
            if previous_adapter
            else None
        ),

        "dataset": str(dataset_path),

        "validation_dataset": str(validation_path),

        "dataset_examples": len(training_rows),

        "usable_training_examples": train_usable,

        "excluded_training_examples": train_excluded,

        "usable_validation_examples": validation_usable,

        "excluded_validation_examples": validation_excluded,

        "training_loss": float(
            train_result.training_loss
        ),

        "global_steps": int(train_result.global_step),

        **validation_metrics,

        "adapter_candidate": str(adapter_dir),

        "gpu": torch.cuda.get_device_name(0),

        "gpu_peak_memory_gb": float(
            torch.cuda.max_memory_allocated()
            / (1024 ** 3)
        ),

        "duration_seconds": float(
            time.time() - start_time
        ),

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    save_json(
        report_path,
        report,
    )

    mlflow_run_id = log_training_run(
        job=job,
        report=report,
        adapter_dir=adapter_dir,
        report_path=report_path,
        manifest_path=job_path,
    )
    logger.info("Métriques et adapter candidat envoyés à MLflow : %s", mlflow_run_id)

    # Nettoyage mémoire

    del trainer
    del model

    gc.collect()

    torch.cuda.empty_cache()

    logger.info("=" * 60)
    logger.info("ENTRAINEMENT TERMINE AVEC SUCCES")
    logger.info("=" * 60)

    logger.info(
        "Adapter candidat : %s",
        adapter_dir,
    )

    logger.info(
        "Rapport : %s",
        report_path,
    )

    logger.info(
        "Validation loss : %.6f",
        validation_metrics["validation_loss"],
    )

    logger.info(
        "Perplexity : %.6f",
        validation_metrics["perplexity"],
    )

    logger.info(
        "L'adapter accepté n'a pas été modifié."
    )


if __name__ == "__main__":

    try:
        main()

    except Exception:

        logger.exception(
            "ECHEC DE L'ENTRAINEMENT"
        )

        raise