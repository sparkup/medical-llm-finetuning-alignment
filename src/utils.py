def show_schema(name: str, ds: dict, n: int = 1):
    """
    Displays a standardized preview of the dataset:
    - Shows available splits (train/validation/test)
    - Indicates the number of rows and columns
    - Displays n examples per split (default: 1)

    Parameters
    ----------
    name : str
        Name of the dataset (for display purposes).
    ds : dict
        A HuggingFace DatasetDict (e.g., {"train": ..., "validation": ...}).
    n : int
        Number of examples to display per split.
    """
    print(f"\n=== {name} ===")
    for split, data in ds.items():
        print(f"- split: {split}, rows: {len(data)}, columns: {data.column_names}")
        display(data.select(range(min(n, len(data)))))