from typing import Dict, Any

SEED = 42
# =============================================================================
# Unified SFT Schema (Supervised Fine-Tuning)
# ---------------------------------------------------------------------------
# This schema is used to standardize all textual data
# intended for SFT training.
#
# Fields:
# - instruction : instruction given to the model (clinical case, question, etc.)
# - response    : expected answer (justification, explanation, correct option)
# - language    : language of the sample ("fr" or "en")
# - source      : name of the original dataset
# - symptoms    : list or string describing symptoms
# - antecedents : relevant history or context
# - findings    : findings / results / examinations
# - confidence  : confidence level (0–1, default: 0.7)
# - task_type   : type of task (MCQ, QA, preference, etc.)
#
# These fields enable homogeneous structuring of heterogeneous medical corpora
# and facilitate preprocessing and training.
# =============================================================================
SFT_COLUMNS = [
    "instruction",
    "response",
    "language",
    "source",
    "symptoms",
    "antecedents",
    "findings",
    "confidence",
    "task_type",
]

# =============================================================================
# DPO Schema (Direct Preference Optimization)
# ---------------------------------------------------------------------------
# Used for preference data containing:
# - prompt   : the initial instruction
# - chosen   : the preferred answer (correct answer / better quality)
# - rejected : the less good answer
# - language : language of the sample ("fr" or "en")
# - source   : original dataset
# - task_type: type of task
#
# This format is used during preference alignment training.
# =============================================================================
DPO_COLUMNS = [
    "prompt", 
    "chosen", 
    "rejected", 
    "language", 
    "source", 
    "task_type"
]

# =============================================================================
# List of PII Entities (Personally Identifiable Information)
# ---------------------------------------------------------------------------
# These entities are detected and anonymized by Presidio to comply with
# GDPR requirements.
#
# Examples:
# - PERSON          : person names
# - LOCATION        : places, addresses
# - ORG             : organizations, hospitals, institutions
# - EMAIL_ADDRESS   : email addresses
# - PHONE_NUMBER    : phone numbers
# - DATE_TIME       : dates, times, temporal events
# - MEDICAL_LICENSE : RPPS number or medical license
#
# This list can be extended if other types of sensitive entities
# are identified in medical corpora.
# =============================================================================
PII_ENTITIES = [
    "PERSON",
    "LOCATION",
    "ORG",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "DATE_TIME",
    "MEDICAL_LICENSE",  # just in case
]

def make_empty_metadata(language: str, source: str, task_type: str) -> Dict[str, Any]:
    """
    Creates an initial metadata dictionary for an instruction/response pair.
    At this stage, only language, source, and task type are filled.
    Clinical fields can be enriched later.
    """
    return {
        "language": language,
        "source": source,
        "symptoms": "",
        "antecedents": "",
        "findings": "",
        "confidence": 0.7,  # arbitrary value for example
        "task_type": task_type,
    }