"""
Converters to transform raw medical datasets (MediQAL, FrenchMedMCQA, MedQuad, UltraMed)
into unified SFT and DPO formats for Project 14.

This file fixes identified issues:
- Clinical case "None"
- Source normalization
- Correct addition of metadata for MedQuAD
- Correct extraction of assistant responses for UltraMed (DPO)
- Strict language normalization
"""

from typing import Dict, Any, List
from datasets import Dataset, DatasetDict

from src.metadata import make_empty_metadata, SFT_COLUMNS, DPO_COLUMNS

# -------------------------------------------------------------------------
# Internal utils
# -------------------------------------------------------------------------

def _clean_text(x):
    """Returns a clean string or an empty string."""
    return x if isinstance(x, str) else ""

def _clean_clinical_case(case):
    """Removes 'None' in MediQAL clinical cases."""
    if case is None:
        return ""
    if isinstance(case, str) and case.strip().lower() == "none":
        return ""
    return case

def _extract_assistant(messages: List[Dict[str, Any]]) -> str:
    """
    Extracts the first message with role 'assistant'.
    If no assistant is found, returns an empty string.
    """
    for msg in messages:
        if msg.get("role") == "assistant":
            return msg.get("content", "")
    return ""

# -------------------------------------------------------------------------
# 1. MediQAL → SFT
# -------------------------------------------------------------------------
def convert_mediqal_to_sft(ds: DatasetDict) -> Dataset:
    split = "train" if "train" in ds else list(ds.keys())[0]
    d = ds[split]

    def _map(row):
        # Clean clinical case
        clinical = _clean_clinical_case(row.get("clinical_case", ""))

        # Build choices
        answers = []
        for letter in ["a", "b", "c", "d", "e"]:
            key = f"answer_{letter}"
            if key in row and row[key]:
                answers.append(f"{letter.upper()}) {row[key]}")
        answers_text = "\n".join(answers)

        # SFT instruction
        instruction = (
            f"Clinical case: {clinical}\n\n"
            f"Question: {row.get('question', '')}\n\n"
            f"Possible choices:\n{answers_text}\n\n"
            "Respond by indicating the best option and a brief justification."
        )

        # Response
        correct = str(row.get("correct_answers", "")).strip().upper()
        ck = f"answer_{correct.lower()}" if correct else None
        correct_text = row.get(ck, "") if ck else ""
        response = f"Correct answer: {correct}. {correct_text}"

        meta = make_empty_metadata(language="fr", source="MediQAL", task_type="mcq")

        return {"instruction": instruction, "response": response, **meta}

    mapped = d.map(_map, remove_columns=d.column_names)
    mapped = mapped.remove_columns([c for c in mapped.column_names if c not in SFT_COLUMNS])
    return mapped

# -------------------------------------------------------------------------
# 2. FrenchMedMCQA → SFT
# -------------------------------------------------------------------------
def convert_frenchmed_to_sft(ds: DatasetDict) -> Dataset:
    split = "train" if "train" in ds else list(ds.keys())[0]
    d = ds[split]

    def _map(row):
        answers = []
        for letter in ["a", "b", "c", "d", "e"]:
            key = f"answer_{letter}"
            if key in row and row[key]:
                answers.append(f"{letter.upper()}) {row[key]}")
        answers_text = "\n".join(answers)

        instruction = (
            f"Medical question: {row.get('question', '')}\n\n"
            f"Possible choices:\n{answers_text}\n\n"
            "Respond by indicating the best option and a concise justification."
        )

        correct = str(row.get("correct_answers", "")).strip().upper()
        ck = f"answer_{correct.lower()}" if correct else None
        correct_text = row.get(ck, "") if ck else ""
        response = f"Correct answer: {correct}. {correct_text}"

        meta = make_empty_metadata(language="fr", source="FrenchMedMCQA", task_type="mcq")

        return {"instruction": instruction, "response": response, **meta}

    mapped = d.map(_map, remove_columns=d.column_names)
    mapped = mapped.remove_columns([c for c in mapped.column_names if c not in SFT_COLUMNS])
    return mapped

# -------------------------------------------------------------------------
# 3. MedQuAD → SFT
# -------------------------------------------------------------------------
def convert_medquad_to_sft(ds):
    # Case 1: MedQuAD is a DatasetDict → explicitly take the train split
    if isinstance(ds, dict):
        ds = ds["train"]

    def _map(row):
        return {
            "instruction": _clean_text(row.get("Question")),
            "response": _clean_text(row.get("Answer")),
            "language": "en",
            "source": "medquad",
            "qtype": row.get("qtype"),
        }

    mapped = ds.map(
        _map,
        remove_columns=ds.column_names
    )

    return mapped

# -------------------------------------------------------------------------
# 4. UltraMed → DPO
# -------------------------------------------------------------------------
def convert_ultramed_to_dpo(ds: DatasetDict) -> Dataset:
    split = "train" if "train" in ds else list(ds.keys())[0]
    d = ds[split]

    def _map(row):
        prompt = _clean_text(row.get("prompt", ""))

        # Correct extraction of assistant responses
        chosen = _extract_assistant(row.get("chosen", []))
        rejected = _extract_assistant(row.get("rejected", []))

        return {
            "prompt": prompt,
            "chosen": _clean_text(chosen),
            "rejected": _clean_text(rejected),
            "language": "en",
            "source": "UltraMedical-Preference",
            "task_type": "dpo",
        }

    mapped = d.map(_map, remove_columns=d.column_names)
    mapped = mapped.remove_columns([c for c in mapped.column_names if c not in DPO_COLUMNS])
    return mapped