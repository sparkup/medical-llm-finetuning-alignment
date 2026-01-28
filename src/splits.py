"""
# =============================================================================
# Module : splits.py
# Purpose :
#   Provides utility functions to properly split a HuggingFace Dataset
#   into different subsets (train / validation / test),
#   in order to prepare data for SFT or DPO steps.
#
#   - make_splits      → splits into train / validation / test
#   - make_splits_dpo  → splits into train / validation (specific to DPO)
#
# The splits are reproducible thanks to SEED, and use prior shuffling
# to ensure an unbiased random distribution.
# =============================================================================
"""
# This module provides functions for splitting datasets into train, validation, and test subsets.
# It is intended to be used for preparing data for machine learning workflows, supporting both
# standard (train/val/test) and DPO (Direct Preference Optimization, train/val only) splitting strategies.

from src.metadata import SEED
from datasets import Dataset, DatasetDict

# -----------------------------------------------------------------------------
# Function : make_splits
# Role :
#   - Shuffle the dataset
#   - Calculate split sizes according to the given ratios
#   - Return a DatasetDict containing train / validation / test
# Usage :
#   useful for SFT or any step requiring 3 subsets.
# -----------------------------------------------------------------------------
def make_splits(dataset: Dataset, train_ratio=0.8, val_ratio=0.1, seed=SEED) -> DatasetDict:
    """
    Split a dataset into train, validation, and test sets according to the specified ratios.

    Parameters:
        dataset (Dataset): The input HuggingFace Dataset to be split.
        train_ratio (float): Proportion of the data to use for training. Default is 0.8.
        val_ratio (float): Proportion of the data to use for validation. Default is 0.1.
        seed (int): Random seed for shuffling the dataset to ensure reproducibility. Default is SEED.

    Returns:
        DatasetDict: A dictionary containing 'train', 'validation', and 'test' datasets, each
                    as a HuggingFace Dataset object.

    The dataset is shuffled before splitting to randomize the allocation of samples.
    The sizes of each split are determined by the provided ratios, with the test set
    receiving the remainder to ensure all samples are used.
    """
    # Shuffle the dataset to prevent the original order from influencing the splits.
    dataset = dataset.shuffle(seed=seed)
    # Calculate the sizes of each split based on the provided ratios.
    n = len(dataset)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val  # Assign the remainder to the test set

    # Indexed selections → actual splitting into 3 subsets.
    train_ds = dataset.select(range(0, n_train))
    val_ds = dataset.select(range(n_train, n_train + n_val))
    test_ds = dataset.select(range(n_train + n_val, n))

    # Return the splits in a DatasetDict
    return DatasetDict(
        train=train_ds,
        validation=val_ds,
        test=test_ds,
    )

# -----------------------------------------------------------------------------
# Function : make_splits_dpo
# Role :
#   - Simplified version intended for DPO fine-tuning
#   - Creates only train + validation (no test)
# -----------------------------------------------------------------------------
def make_splits_dpo(dataset: Dataset, train_ratio=0.9, seed=SEED) -> DatasetDict:
    """
    Split a dataset into train and validation sets for Direct Preference Optimization (DPO) workflows.

    Parameters:
        dataset (Dataset): The input HuggingFace Dataset to be split.
        train_ratio (float): Proportion of the data to use for training. Default is 0.9.
        seed (int): Random seed for shuffling the dataset to ensure reproducibility. Default is SEED.

    Returns:
        DatasetDict: A dictionary containing 'train' and 'validation' datasets, each as a HuggingFace Dataset object.

    This split is intended for DPO fine-tuning, where only training and validation splits are required.
    The dataset is shuffled before splitting, and the validation set receives the remaining samples after
    the training set is assigned according to the specified ratio.
    """
    # Shuffle the dataset to prevent the original order from influencing the splits.
    dataset = dataset.shuffle(seed=seed)
    # Calculate the number of examples for the training split according to the given ratio.
    n = len(dataset)
    n_train = int(n * train_ratio)
    # Select indices for the train and validation splits.
    train_ds = dataset.select(range(0, n_train))
    val_ds = dataset.select(range(n_train, n))
    # Return the splits as a DatasetDict.
    return DatasetDict(train=train_ds, validation=val_ds)