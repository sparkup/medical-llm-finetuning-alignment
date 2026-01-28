"""
Engine module for configuring NLP tools dedicated to the detection and 
anonymization of PII with Presidio.
"""

# =============================================================================
# This module configures and initializes the NLP engines used by Presidio to:
#   - automatically detect personally identifiable information (PII)
#   - anonymize or mask this sensitive information
# It prepares two main engines:
#   * AnalyzerEngine: identifies sensitive entities (names, addresses, dates…)
#   * AnonymizerEngine: applies the desired anonymization on the detected text
# =============================================================================

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider

# -----------------------------------------------------------------------------
# Configuration of the NLP engine (spaCy) used by Presidio.
# Here we specify which language models to load for each supported language.
# These models are essential to enable PII detection in FR and EN.
# -----------------------------------------------------------------------------
nlp_configuration = {
    # The NLP engine used: spaCy (natively supported by Presidio)
    "nlp_engine_name": "spacy",               # Name of the NLP engine to use
    # List of spaCy models to load (here: English + French)
    "models": [
        {
            # Configuration of the EN / FR model used by spaCy to analyze text
            "lang_code": "en",                # Language code for English
            "model_name": "en_core_web_sm",   # Name of the spaCy model for English
            "model_path": "en_core_web_sm"    # Path or identifier of the English model
        },
        {
            # Configuration of the EN / FR model used by spaCy to analyze text
            "lang_code": "fr",                # Language code for French
            "model_name": "fr_core_news_sm",  # Name of the spaCy model for French
            "model_path": "fr_core_news_sm"   # Path or identifier of the French model
        },
    ],
}

# -----------------------------------------------------------------------------
# Creation of the spaCy NLP engine via Presidio.
# NlpEngineProvider handles initializing all the models configured above.
# -----------------------------------------------------------------------------
provider = NlpEngineProvider(nlp_configuration=nlp_configuration)
nlp_engine = provider.create_engine()

# -----------------------------------------------------------------------------
# Initialization of the main Presidio engines:
#   - AnalyzerEngine: detects sensitive entities in a text
#   - AnonymizerEngine: applies anonymization rules (masking, hashing…)
# These instances are intended to be imported and reused throughout the project.
# -----------------------------------------------------------------------------
analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en", "fr"])
anonymizer = AnonymizerEngine()