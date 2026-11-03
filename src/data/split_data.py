from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.data.load_data import load_h2


RANDOM_SEED = 42


def create_split(data):
    groups = data.groupby(
        data.columns.tolist(),
        dropna=False,
        sort=False,
    ).ngroup()

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=RANDOM_SEED,
    )

    development_indices, test_indices = next(
        first_split.split(data, groups=groups)
    )

    development = data.iloc[development_indices]
    development_groups = groups.iloc[development_indices]

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15 / 0.85,
        random_state=RANDOM_SEED,
    )

    train_local, validation_local = next(
        second_split.split(development, groups=development_groups)
    )

    train_indices = development_indices[train_local]
    validation_indices = development_indices[validation_local]

    membership = pd.DataFrame({
        "RowId": range(len(data)),
        "DuplicateGroup": groups.to_numpy(),
        "Split": "test",
    })

    membership.loc[train_indices, "Split"] = "train"
    membership.loc[validation_indices, "Split"] = "validation"

    if membership.groupby("DuplicateGroup")["Split"].nunique().max() != 1:
        raise ValueError("An identical-row group crosses partitions.")

    return membership


if __name__ == "__main__":
    data = load_h2()
    membership = create_split(data)

    project_folder = Path(__file__).resolve().parents[2]
    output_path = project_folder / "data" / "split_membership.csv"

    if output_path.exists():
        existing = pd.read_csv(output_path)
        if not existing.equals(membership):
            raise ValueError("The saved split differs. Investigate before replacing it.")

    membership.to_csv(output_path, index=False)

    for partition in ["train", "validation", "test"]:
        count = int(membership["Split"].eq(partition).sum())
        print(f"{partition}: {count:,} rows ({count / len(data):.2%})")
