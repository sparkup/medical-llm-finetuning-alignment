"""
===============================================================================
Training utilities for SFT (Supervised Fine-Tuning)
===============================================================================

This module prepares SFT datasets for training by:

1. Building a full prompt in "chat" format via the tokenizer template.
2. Combining user instruction + assistant response into a single sequence.
3. Tokenizing the entire conversation.
4. Masking ALL prompt tokens with -100 so that the model only learns
    to predict the assistant's response.
5. Providing datasets ready for the HuggingFace Trainer.

IMPORTANT:
- Compatible with Qwen, Mistral, Llama-3, and any chat/instruct model.
- Compatible with existing notebooks.
- Padding is not done here: it will be handled by the DataCollator.
===============================================================================
"""

from typing import Dict, Any
from datasets import Dataset
from transformers import PreTrainedTokenizer


# =============================================================================
# Utility function: build a "chat" formatted prompt
# =============================================================================

def build_chat_prompt(tokenizer: PreTrainedTokenizer, instruction: str, response: str) -> Dict[str, str]:
    """
    Builds a prompt according to the tokenizer's chat template.

    Returns:
        - prompt_text : conversation up to the "assistant" role,
            but WITHOUT the final response (used to identify the area to mask).
        - full_text   : full conversation INCLUDING the assistant's response.

    Arguments:
        tokenizer  : HuggingFace tokenizer of the used model.
        instruction : user text.
        response    : assistant's response (ground truth).

    Return:
        dict → {"prompt_text": str, "full_text": str}
    """

    # Standard conversational format (user → assistant)
    messages = [
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response},
    ]

    # Full version = instruction + assistant response
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    # "Prompt only" version = without assistant response, with generation token
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],                # only the user message
        tokenize=False,
        add_generation_prompt=True    # prepares the model to generate the response
    )

    return {
        "prompt_text": prompt_text,
        "full_text": full_text,
    }


# =============================================================================
# Function: encode a single SFT example
# =============================================================================

def encode_single_example(
    example: Dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    max_length: int
) -> Dict[str, Any]:
    """
    Tokenizes an SFT example and applies prompt token masking.

    Output:
        {
            "input_ids": [...],
            "attention_mask": [...],
            "labels": [...]
        }

    Labels:
        - prompt tokens are replaced by -100 (ignored in the loss)
        - only the response tokens should be predicted by the model
    """

    instruction = example["instruction"]
    response = example["response"]

    # Build the full conversation + maskable prompt
    texts = build_chat_prompt(tokenizer, instruction, response)
    prompt_text = texts["prompt_text"]
    full_text   = texts["full_text"]

    # --------------------------------------------------------------
    # Tokenization of the full conversation
    # --------------------------------------------------------------
    encoded = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors=None,
    )

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    # --------------------------------------------------------------
    # Tokenization of the prompt only (used to determine the mask area)
    # --------------------------------------------------------------
    prompt_ids = tokenizer(
        prompt_text,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors=None,
        add_special_tokens=False,
    )["input_ids"]

    prompt_len = len(prompt_ids)

    # --------------------------------------------------------------
    # Create labels: mask the prompt
    # --------------------------------------------------------------
    labels = input_ids.copy()

    for i in range(min(prompt_len, len(labels))):
        labels[i] = -100  # ignored by CE loss

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


# =============================================================================
# Main function: encode SFT splits (train / validation / test)
# =============================================================================

def encode_sft_dataset(
    sft_splits: Dict[str, Dataset],
    tokenizer: PreTrainedTokenizer,
    max_length: int = 1024
):
    """
    Encodes the three splits of the SFT dataset.

    Arguments:
        sft_splits : dictionary containing the HF splits
                    {"train": ..., "validation": ..., "test": ...}
        tokenizer  : HuggingFace tokenizer
        max_length : maximum allowed length

    Return:
        (train_encoded, val_encoded, test_encoded)
    """

    def _encode(batch):
        return encode_single_example(batch, tokenizer, max_length)

    # Apply preprocessing on each split
    train = sft_splits["train"].map(_encode, remove_columns=sft_splits["train"].column_names)
    val   = sft_splits["validation"].map(_encode, remove_columns=sft_splits["validation"].column_names)
    test  = sft_splits["test"].map(_encode, remove_columns=sft_splits["test"].column_names)

    return train, val, test