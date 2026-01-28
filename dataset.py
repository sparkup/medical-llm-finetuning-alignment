from datasets import load_dataset, DatasetDict
import pandas as pd
from pathlib import Path

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
HF_REPO = "dworsleytonks/project14-llm-original-dataset"
RAW_DIR = Path("/data/raw") 

# ------------------------------------------------------------------
# 1. MediQAL
# ------------------------------------------------------------------
mediqal_mcqm = load_dataset(
    "json",
    data_files={
        "train": str(RAW_DIR / "mediqal/mcqm/train.json"),
        "validation": str(RAW_DIR / "mediqal/mcqm/validation.json"),
        "test": str(RAW_DIR / "mediqal/mcqm/test.json"),
    }
)

mediqal_mcqu = load_dataset(
    "json",
    data_files={
        "train": str(RAW_DIR / "mediqal/mcqu/train.json"),
        "validation": str(RAW_DIR / "mediqal/mcqu/validation.json"),
        "test": str(RAW_DIR / "mediqal/mcqu/test.json"),
    }
)

mediqal_oeq = load_dataset(
    "json",
    data_files={
        "test": str(RAW_DIR / "mediqal/oeq/test.json"),
    }
)

# ------------------------------------------------------------------
# 2. FrenchMedMCQA
# ------------------------------------------------------------------
frenchmed = load_dataset(
    "json",
    data_files={
        "train": str(RAW_DIR / "frenchmedmcqa/train.json"),
        "validation": str(RAW_DIR / "frenchmedmcqa/validation.json"),
        "test": str(RAW_DIR / "frenchmedmcqa/test.json"),
    }
)

# ------------------------------------------------------------------
# 3. MedQuAD (CSV → Dataset)
# ------------------------------------------------------------------
medquad_path = RAW_DIR / "medquad/medquad.csv"
medquad = load_dataset("csv", data_files=str(medquad_path))

# ------------------------------------------------------------------
# 4. UltraMedical-Preference (DPO)
# ------------------------------------------------------------------
ultra_pref = load_dataset(
    "json",
    data_files={
        "train": str(RAW_DIR / "ultra_pref/train.json"),
        "validation": str(RAW_DIR / "ultra_pref/dev.json"),
        "test": str(RAW_DIR / "ultra_pref/test.json"),
    }
)

# ------------------------------------------------------------------
# 5. PUSH TO HUB (un sous-dataset = un config)
# ------------------------------------------------------------------
datasets_to_push = {
    "mediqal_mcqm": mediqal_mcqm,
    "mediqal_mcqu": mediqal_mcqu,
    "mediqal_oeq": mediqal_oeq,
    "frenchmedmcqa": frenchmed,
    "medquad": DatasetDict({"train": medquad["train"]}),
    "ultramedical_preference": ultra_pref,
}

for name, ds in datasets_to_push.items():
    print(f"Pushing {name} to HF Hub...")
    ds.push_to_hub(
        HF_REPO,
        config_name=name,
    )

print("All original datasets successfully pushed.")