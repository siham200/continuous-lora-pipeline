
# Continuous LoRA Fine-Tuning Pipeline

## Project Overview

This project implements a continuous fine-tuning pipeline for a Large Language Model (LLM) specialized in Customer Support.

The objective is to continuously improve the model using new instruction datasets while ensuring that general capabilities do not regress.

## Base Model

- Model: Qwen2.5-1.5B-Instruct
- Fine-tuning: QLoRA
- Quantization: 4-bit
- Domain: Customer Support

## Pipeline Architecture

1. Data Ingestion
2. Data Processing
3. Tokenization & Data Versioning
4. QLoRA Fine-Tuning
5. Model Evaluation
6. Quality Gate
7. Model Registry & Versioning
8. Deployment

## Continuous Training Strategy

Two successive training cycles:

- Cycle 1: First training dataset (400 examples)
- Cycle 2: New training dataset (200 examples)

Validation dataset: 100 examples.

Test dataset: 100 examples.

## Evaluation Metrics

- Exact Match
- BERTScore
- LLM-as-Judge
- General Capability Regression

## MLOps Tools

- Git & GitHub
- Google Colab
- DVC
- MLflow
- Python
- Hugging Face
- GitHub Actions

## Project Structure

- `data/`: datasets
- `notebooks/`: Google Colab notebooks
- `src/`: reusable Python modules
- `configs/`: training configurations
- `reports/`: evaluation reports
- `models/`: model metadata and adapter references
- `tests/`: automated tests

## Dataset

Source: [Bitext Customer Support Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

The dataset is synthetic and in English.

## Execution Environment

Development: Windows + VS Code.

GPU training: Google Colab.

## Project Status

Currently implementing the data preparation and versioning stages.

## Continuous candidate evaluation and deployment gate

After the Windows GPU worker completes QLoRA training, it launches
src/evaluation/run_candidate_evaluation.py. The evaluation stage:

1. Resolves the current accepted adapter from the adapter registry.
2. Generates BASE, CURRENT, and CANDIDATE answers against the same benchmark
   and Customer Support questions.
3. Compares CURRENT with CANDIDATE using the existing deterministic benchmark
   and preliminary Customer Support evaluators.
4. Compares validation loss and checks training integrity, general benchmark
   regressions, Customer Support improvement, and the implemented security
   rules.
5. Runs the Quality Gate and updates the adapter registry.

The Airflow DAG waits until training and evaluation finish, then reports
the final gate decision.

**Important safety behavior:** the current Customer Support evaluator is
rule-based and explicitly requires semantic review. Therefore the pipeline
sets semantic_review_required=true; the Quality Gate returns HOLD until
a genuine semantic review is completed. A lexical overlap score is not treated
as proof of answer correctness. The current accepted adapter remains unchanged
for both HOLD and REJECT. Only an ACCEPT decision with deployment authorization
can promote the candidate.

The registry is the source of truth for the CURRENT adapter path. This allows
future accepted adapters to remain under their versioned candidate folders
without silently reverting to an older models/accepted_adapter directory.

