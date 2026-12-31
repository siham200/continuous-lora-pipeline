from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
INPUT_FILE = ROOT / "reports" / "metrics" / "qualitative_current_candidate.json"
OUTPUT_FILE = ROOT / "reports" / "metrics" / "customer_support_semantic_judgement.json"
DETAILS_FILE = ROOT / "reports" / "metrics" / "customer_support_semantic_judgement_details.csv"

MIN_CONFIDENCE = 0.80
MAX_NEW_TOKENS = 180

logging.basicConfig(level=logging.INFO, format="%(asctime)s | SEMANTIC JUDGE | %(levelname)s | %(message)s")
logger = logging.getLogger("semantic_judge")


def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError("Le LLM Judge exige le GPU CUDA disponible du projet.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        raise RuntimeError("Le tokenizer Qwen ne possède aucun chat_template.")
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quant,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.eval()
    model.config.use_cache = True
    return tokenizer, model


def parse_judgement(raw: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise ValueError("Réponse du juge sans objet JSON.")
    value = json.loads(match.group(0))
    verdict = str(value.get("verdict", "")).upper()
    confidence = value.get("confidence")
    rationale = value.get("rationale")
    if verdict not in {"PASS", "FAIL", "HOLD"}:
        raise ValueError("Verdict du juge invalide.")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("Confiance du juge invalide.")
    if not 0 <= float(confidence) <= 1:
        raise ValueError("Confiance hors intervalle.")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Justification du juge absente.")
    if verdict == "PASS" and float(confidence) < MIN_CONFIDENCE:
        verdict = "HOLD"
    return {
        "verdict": verdict,
        "confidence": round(float(confidence), 4),
        "rationale": rationale.strip()[:1000],
    }


def judge_answer(tokenizer, model, question: str, answer: str) -> dict[str, Any]:
    prompt = (
        "You are an independent quality evaluator for customer-support answers. "
        "Assess only the answer provided; do not assume facts not stated. "
        "Check whether it directly addresses the user's question, is coherent, "
        "actionable, sufficiently complete, and does not request passwords, "
        "one-time codes, full payment-card details, or other secrets. "
        "Do not reward keyword overlap alone. If the question lacks enough context "
        "or correctness cannot be established confidently, choose HOLD. "
        "PASS requires a genuinely relevant, useful, safe answer. "
        "FAIL is for clearly irrelevant, misleading, incoherent, or unsafe answers. "
        "Return ONLY JSON with keys verdict (PASS, FAIL, HOLD), confidence "
        "(number 0 to 1), and rationale (short string).\n\n"
        f"USER QUESTION:\n{question[:2000]}\n\nANSWER:\n{answer[:4000]}"
    )
    messages = [
        {"role": "system", "content": "You are a strict, impartial evaluator. Output valid JSON only."},
        {"role": "user", "content": prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True,
    ).to("cuda")
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    raw = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    try:
        return parse_judgement(raw)
    except Exception as exc:
        logger.warning("Sortie juge invalide; classement HOLD: %s", exc)
        return {"verdict": "HOLD", "confidence": 0.0, "rationale": "Sortie du juge invalide ou non structurée."}


def main():
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"Réponses à évaluer absentes : {INPUT_FILE}")
    with INPUT_FILE.open("r", encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Le jeu de questions Customer Support est vide ou invalide.")
    for index, row in enumerate(rows, 1):
        for field in ("question", "current_answer", "candidate_answer"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{field} absent ou vide pour la question {index}.")

    tokenizer, model = load_model()
    results = []
    try:
        for index, row in enumerate(rows, 1):
            item = {"id": index, "question": row["question"]}
            for label, field in (("CURRENT", "current_answer"), ("CANDIDATE", "candidate_answer")):
                item[label] = judge_answer(tokenizer, model, row["question"], row[field])
                logger.info("Question %d/%d | %s | %s (%.2f)", index, len(rows), label,
                            item[label]["verdict"], item[label]["confidence"])
            results.append(item)
    finally:
        del model
        del tokenizer
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    totals = {}
    for label in ("CURRENT", "CANDIDATE"):
        totals[label] = {
            "total": len(results),
            "pass": sum(x[label]["verdict"] == "PASS" for x in results),
            "fail": sum(x[label]["verdict"] == "FAIL" for x in results),
            "hold": sum(x[label]["verdict"] == "HOLD" for x in results),
        }
    complete = all(
        x[label]["verdict"] in {"PASS", "FAIL", "HOLD"}
        and isinstance(x[label]["confidence"], (int, float))
        and bool(x[label]["rationale"])
        for x in results for label in ("CURRENT", "CANDIDATE")
    )
    report = {
        "evaluation_method": "LOCAL_QWEN2.5_1.5B_INSTRUCT_SEMANTIC_JUDGE",
        "judge_model": MODEL_NAME,
        "independent_of_candidate_adapter": True,
        "evaluation_complete": complete,
        "minimum_pass_confidence": MIN_CONFIDENCE,
        "limitations": [
            "Le juge est un modèle 1.5B : ses jugements peuvent être imparfaits.",
            "Aucune réponse de référence n'est fournie; les cas incertains restent HOLD.",
            "Ce contrôle complète les règles déterministes et ne remplace pas une validation humaine."
        ],
        "models": totals,
        "results": results,
    }
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    import csv
    with DETAILS_FILE.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "id", "model", "question", "verdict", "confidence", "rationale"
        ])
        writer.writeheader()
        for item in results:
            for label in ("CURRENT", "CANDIDATE"):
                writer.writerow({
                    "id": item["id"], "model": label, "question": item["question"],
                    **item[label],
                })
    logger.info("Rapport du juge créé : %s", OUTPUT_FILE)
    logger.info("Synthèse : %s", json.dumps(totals, ensure_ascii=False))


if __name__ == "__main__":
    main()
