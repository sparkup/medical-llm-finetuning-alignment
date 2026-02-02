# Medical LLM Fine-Tuning and Preference Alignment (SFT & DPO)

This project focuses on developing a bilingual (French/English) medical language model through supervised fine-tuning (SFT) and direct preference optimization (DPO). It covers the full ML lifecycle including data preparation, model training, alignment, evaluation, and deployment.

> ⚠️ Disclaimer  
> This project is for research and educational purposes only.
> It is not intended for clinical use or medical decision-making.

## Project Structure

- `data/` — Raw and processed bilingual medical datasets
- `models/` — Trained SFT and DPO models and adapters
- `notebooks/` — Jupyter notebooks for data processing, training, and evaluation
- `src/` — Core scripts for training, inference, and utilities
- `artifacts/` — Evaluation results and metrics
- `app.py` — FastAPI backend for serving models

## What This Project Is / Is Not

**This project is:**

- A practical demonstration of fine-tuning and aligning LLMs for medical applications
- A comparison between SFT and DPO approaches
- An end-to-end pipeline from data to deployment

**This project is not:**

- A production-ready medical device or clinical decision support system
- A comprehensive medical knowledge base or expert system
- An exploration of advanced serving technologies like vLLM (planned for future work)

## How to Explore This Repository

1. Review `notebooks/` for step-by-step data preparation, training, and evaluation workflows.
2. Inspect `src/` for implementation details of training and inference.
3. Examine `artifacts/evaluation/` for quantitative and qualitative results comparing SFT and DPO.
4. Use `app.py` to run the FastAPI service locally for model inference.

## Key Learnings and Failure Modes

- Effective bilingual data normalization and anonymization are critical for medical NLP.
- SFT provides a strong baseline, but DPO can better align model outputs with clinical preferences.
- Balancing clinical accuracy, style, and safety remains challenging.
- Model merging and LoRA adapters simplify experimentation but require careful tuning.
- Evaluation metrics must be interpretable and clinically relevant.

## Skills Demonstrated

- Data engineering and anonymization of sensitive medical text
- Fine-tuning large language models with PEFT and LoRA
- Implementing preference-based alignment methods (DPO)
- Designing reproducible MLOps pipelines with versioned datasets and models
- Building RESTful APIs with FastAPI for model serving
- Conducting comprehensive, interpretable model evaluations

## Hugging Face Resources

Models and datasets are published on Hugging Face Hub for reproducibility and ease of use:

- Models:
    - `dworsleytonks/medical-llm-finetuning-alignment-sft` (SFT baseline)
    - `dworsleytonks/medical-llm-finetuning-alignment-dpo` (DPO aligned)

- Datasets:
    - `dworsleytonks/medical-llm-finetuning-alignment-original-dataset` (raw bilingual data)
    - `dworsleytonks/medical-llm-finetuning-alignment-processed-dataset` (cleaned and anonymized)

> 💡 The API is designed to be deployable on Hugging Face Spaces.
>
> A public Space is not currently running, as the model requires a dedicated GPU
> (e.g. NVIDIA A10G, ~24 GB VRAM), which incurs a non-trivial operational cost.
>
> The service can be started on demand within a few minutes.
> Please contact me if you would like a live demo or further details.

## Deployment and Local Execution

To run the API locally using Docker:

```bash
cp .env.example .env
docker compose up --build
```

The API will be available at `http://localhost:7860`.

## Dependencies and Environment Setup

Dependencies are managed via `pyproject.toml`. This project uses the [`uv`](https://github.com/astral-sh/uv) tool for fast Python environment management.

To set up your environment and install dependencies:

```bash
uv sync
```

To run training or other scripts:

```bash
uv run python src/train.py
```

---

This repository demonstrates practical techniques for medical LLM fine-tuning and alignment, with a focus on reproducibility and clinical relevance.

## License

MIT License

This project is licensed under the MIT License. You are free to use, modify, and distribute this software, provided that the original copyright notice and license terms are included.
