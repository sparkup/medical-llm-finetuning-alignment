"""
Utilities for anonymizing textual data using Microsoft Presidio.
This module is used in Project 14 - Part 1 to remove personal data (PII)
from SFT and DPO datasets.  
The analysis and anonymization engines are initialized in `engine.py` and imported here.
"""
from src.metadata import PII_ENTITIES
from src.engine import analyzer, anonymizer

# -------------------------------------------------------------------------
# 1. Anonymize a text
# -------------------------------------------------------------------------
def anonymize_text(text: str, language: str = "en") -> str:
    """
    Anonymizes a text using Microsoft Presidio.

    Args:
        text (str): The text to anonymize.
        language (str): Language of the text ("en" or "fr"). Default: "en".

    Returns:
        str: The anonymized text, where PII entities have been replaced.

    Notes:
        - Only entities listed in `PII_ENTITIES` are detected.
        - If an unrecognized language code is provided, English is used by default.
    """
    # Ensure the language is valid. Default to English if unsupported.
    lang = language if language in ["fr", "en"] else "en"

    # Detect PII entities in the text.
    results = analyzer.analyze(
        text=text,
        entities=PII_ENTITIES,
        language=lang,
    )
    # Replace detected entities with Presidio anonymized tokens.
    anonymized = anonymizer.anonymize(
        text=text,
        analyzer_results=results,
    )
    return anonymized.text

# -------------------------------------------------------------------------
# 2. Anonymize an SFT row
# -------------------------------------------------------------------------
"""
Applies anonymization to a row of an SFT dataset.
Anonymized fields: instruction, response.
"""
def anonymize_sft_row(row):
    lang = row.get("language", "en")

    return {
        **row,
        "instruction": anonymize_text(row.get("instruction", ""), lang),
        "response": anonymize_text(row.get("response", ""), lang),
    }

# -------------------------------------------------------------------------
# 3. Anonymize a DPO row
# -------------------------------------------------------------------------
"""
Applies anonymization to a row of a DPO dataset.
Anonymized fields: prompt, chosen, rejected.
"""
def anonymize_dpo_row(row):
    lang = row.get("language", "en")

    return {
        **row,
        "prompt": anonymize_text(row.get("prompt", ""), lang),
        "chosen": anonymize_text(row.get("chosen", ""), lang),
        "rejected": anonymize_text(row.get("rejected", ""), lang),
    }