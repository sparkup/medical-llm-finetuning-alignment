"""
app.py - FastAPI endpoint for the clinical fine-tuned model (SFT + DPO)

- Loads the merged model from disk (SFT or DPO, depending on an env variable).
- Exposes two routes:
    * GET  /health     → quick check that the API and model are ready
    * POST /generate   → clinical response generation from a prompt

This file is designed to run in your HF Space Docker container:
    WORKDIR /app
    models saved in /app/models/...
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download


# ============================================================================
# 1. Global configuration
# ============================================================================

# HuggingFace Hub repositories
MODEL_REPO_SFT = os.getenv("MODEL_REPO_SFT", "dworsleytonks/projet14-llm-sft")
MODEL_REPO_DPO = os.getenv("MODEL_REPO_DPO", "dworsleytonks/projet14-llm-dpo")

# Create a temporary directory to hold the downloaded files
from tempfile import TemporaryDirectory
tmp_dir = TemporaryDirectory()
tmp_path = Path(tmp_dir.name)

# Create subdirectories tokenizer/, model_sft/, and model_dpo/
TOKENIZER_DIR = tmp_path / "tokenizer"
MODEL_DIR_SFT = tmp_path / "model_sft"
MODEL_DIR_DPO = tmp_path / "model_dpo"
TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR_SFT.mkdir(parents=True, exist_ok=True)
MODEL_DIR_DPO.mkdir(parents=True, exist_ok=True)

# Download tokenizer files from SFT repo
tokenizer_files = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
]
import shutil

for filename in tokenizer_files:
    file_path = hf_hub_download(MODEL_REPO_SFT, filename=filename)
    shutil.copy(file_path, TOKENIZER_DIR / filename)

# Download model files from SFT repo
try:
    model_file_sft = hf_hub_download(MODEL_REPO_SFT, filename="model.safetensors")
except Exception:
    model_file_sft = hf_hub_download(MODEL_REPO_SFT, filename="pytorch_model.bin")
shutil.copy(model_file_sft, MODEL_DIR_SFT / model_file_sft.split("/")[-1])

config_file_sft = hf_hub_download(MODEL_REPO_SFT, filename="config.json")
shutil.copy(config_file_sft, MODEL_DIR_SFT / "config.json")

# Download model files from DPO repo
try:
    model_file_dpo = hf_hub_download(MODEL_REPO_DPO, filename="model.safetensors")
except Exception:
    model_file_dpo = hf_hub_download(MODEL_REPO_DPO, filename="pytorch_model.bin")
shutil.copy(model_file_dpo, MODEL_DIR_DPO / model_file_dpo.split("/")[-1])

config_file_dpo = hf_hub_download(MODEL_REPO_DPO, filename="config.json")
shutil.copy(config_file_dpo, MODEL_DIR_DPO / "config.json")

# Device choice
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# 2. Loading tokenizer + models at startup
# ============================================================================
print(f"[startup] Loading tokenizer from: {TOKENIZER_DIR}")
tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

print(f"[startup] Loading SFT model from: {MODEL_DIR_SFT}")
model_sft = AutoModelForCausalLM.from_pretrained(
    str(MODEL_DIR_SFT),
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map="auto" if DEVICE == "cuda" else None,
)

print(f"[startup] Loading DPO model from: {MODEL_DIR_DPO}")
model_dpo = AutoModelForCausalLM.from_pretrained(
    str(MODEL_DIR_DPO),
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map="auto" if DEVICE == "cuda" else None,
)

# If not using device_map="auto", move models to device
if DEVICE != "cuda":
    model_sft.to(DEVICE)
    model_dpo.to(DEVICE)

model_sft.eval()
model_dpo.eval()

print(f"[startup] Models loaded on device = {DEVICE}")

# ============================================================================
# 3. Pydantic schemas for the API
# ============================================================================
class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="Medical question or clinical case.")
    max_new_tokens: int = Field(
        256, ge=1, le=512,
        description="Maximum number of tokens to generate."
    )
    temperature: float = Field(
        0.7, ge=0.0, le=2.0,
        description="Sampling temperature (0 = deterministic)."
    )
    top_p: float = Field(
        0.9, ge=0.0, le=1.0,
        description="Top-p (nucleus sampling)."
    )

class GenerateResponse(BaseModel):
    answer: str
    used_max_new_tokens: int
    temperature: float
    top_p: float

# ============================================================================
# 4. FastAPI initialization
# ============================================================================
app = FastAPI(
    title="Project 14 - Clinical endpoint SFT + DPO",
    description=(
        "Demo API for the Qwen 1.7B model "
        "fine-tuned (SFT + DPO) on a bilingual medical corpus."
    ),
    version="1.0.0",
)


# ============================================================================
# 5. Utility generation functions
# ============================================================================
def _clean_anonymization_tokens(text: str) -> str:
    """Replace anonymization tokens with natural formulations."""
    return (
        text.replace("<PERSON>", "a person")
            .replace("<LOCATION>", "a place")
            .replace("<DATE_TIME>", "a date")
    )


def generate_answer(
    model,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """Minimal generation pipeline from raw prompt."""

    # Tokenization
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Generation
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Remove the prompt to keep only the answer
    generated_only = output[0][inputs["input_ids"].shape[-1]:]
    text = tokenizer.decode(generated_only, skip_special_tokens=True)

    # Clean anonymization tokens
    text = _clean_anonymization_tokens(text)

    return text.strip()


# ============================================================================
# 6. API routes
# ============================================================================
@app.get("/")
def root():
    return {"status": "ok", "message": "API running. Try /health or /generate/sft or /generate/dpo."}

@app.get("/health")
def health_check():
    """Simple health route to verify the API is running."""
    return {
        "status": "ok",
        "models_available": {
            "sft": True,
            "dpo": True,
        },
        "device": DEVICE,
        "tokenizer_dir": str(TOKENIZER_DIR),
        "model_dir_sft": str(MODEL_DIR_SFT),
        "model_dir_dpo": str(MODEL_DIR_DPO),
    }

@app.post("/generate/sft", response_model=GenerateResponse)
def generate_sft(req: GenerateRequest):
    """Generate a clinical response from a prompt using the SFT model."""

    answer = generate_answer(
        model_sft,
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
    )

    return GenerateResponse(
        answer=answer,
        used_max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
    )

@app.post("/generate/dpo", response_model=GenerateResponse)
def generate_dpo(req: GenerateRequest):
    """Generate a clinical response from a prompt using the DPO model."""

    answer = generate_answer(
        model_dpo,
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
    )

    return GenerateResponse(
        answer=answer,
        used_max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
    )