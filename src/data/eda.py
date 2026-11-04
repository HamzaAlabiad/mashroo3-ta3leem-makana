from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.data.load_data import load_h2


PROJECT_FOLDER = Path(__file__).resolve().parents[2]


def load_training_data():
    data = load_h2()
    membership = pd.read_csv(
        PROJECT_FOLDER / "data" / "split_membership.csv"
    )

    if membership["RowId"].tolist() != list(range(len(data))):
        raise ValueError("Split membership does not align with dataset rows.")

    training_ids = membership.loc[
        membership["Split"].eq("train"), "RowId"
    ]

    return data.iloc[training_ids].copy()


def summarize_training_data(train):
    rows = []

    for column in train.columns:
        values = train[column]

        null_count = 0
        if pd.api.types.is_string_dtype(values.dtype):
            null_count = int(values.eq("NULL").sum())

        rows.append({
            "Column": column,
            "Type": str(values.dtype),
            "Missing": int(values.isna().sum()),
            "MissingPercent": round(
                float(values.isna().mean() * 100), 4
            ),
            "DistinctNonMissing": int(values.nunique(dropna=True)),
            "LiteralNULL": null_count,
        })

    return pd.DataFrame(rows)


def summarize_numeric_data(train):
    numeric = train.select_dtypes(include="number")

    summary = numeric.agg(["min", "median", "mean", "max"]).T
    summary.columns = ["Minimum", "Median", "Mean", "Maximum"]

    summary["Q1"] = numeric.quantile(0.25)
    summary["Q3"] = numeric.quantile(0.75)

    summary = summary[
        ["Minimum", "Q1", "Median", "Mean", "Q3", "Maximum"]
    ]
    summary.index.name = "Column"

    return summary.reset_index()


def summarize_extreme_records(train):
    context = [
        "ADR",
        "LeadTime",
        "Adults",
        "Children",
        "Babies",
        "StaysInWeekendNights",
        "StaysInWeekNights",
    ]

    tables = []

    for column in ["ADR", "LeadTime", "Babies"]:
        largest = train.nlargest(3, column)[context].copy()

        largest.insert(0, "RowId", largest.index)
        largest.insert(0, "CheckedColumn", column)

        tables.append(largest)

    return pd.concat(tables, ignore_index=True)


def summarize_quality_checks(train):
    total_guests = train[["Adults", "Children", "Babies"]].sum(
        axis=1,
        min_count=3,
    )

    total_nights = train[
        ["StaysInWeekendNights", "StaysInWeekNights"]
    ].sum(
        axis=1,
        min_count=2,
    )

    checks = {
        "Zero ADR": train["ADR"].eq(0),
        "Zero total guests": total_guests.eq(0),
        "Zero total nights": total_nights.eq(0),
        "Unknown total guests": total_guests.isna(),
    }

    rows = []

    for name, condition in checks.items():
        count = int(condition.sum())

        rows.append({
            "Check": name,
            "Count": count,
            "Percent": round(count / len(train) * 100, 4),
        })

    return pd.DataFrame(rows)


def summarize_duplicates(train):
    group_sizes = train.groupby(
        train.columns.tolist(),
        dropna=False,
        sort=False,
    ).size()

    return pd.DataFrame({
        "Measure": [
            "Training bookings",
            "Distinct source rows",
            "Repeated rows beyond the first occurrence",
            "Bookings in groups with repeated rows",
        ],
        "Count": [
            len(train),
            len(group_sizes),
            len(train) - len(group_sizes),
            int(group_sizes[group_sizes.gt(1)].sum()),
        ],
    })


def summarize_categories(train):
    columns = train.select_dtypes(include="str").columns.tolist()
    columns += ["IsCanceled", "IsRepeatedGuest"]

    tables = []

    for column in columns:
        counts = (
            train[column]
            .value_counts(dropna=False)
            .rename_axis("Category")
            .reset_index(name="Count")
        )

        counts.insert(0, "Column", column)
        counts["Percent"] = (
            counts["Count"] / len(train) * 100
        ).round(4)

        tables.append(counts)

    return pd.concat(tables, ignore_index=True)


def summarize_lead_time_relationships(train):
    analysis = train.assign(
        LeadTimeBand=pd.cut(
            train["LeadTime"],
            bins=[-1, 30, 90, 180, float("inf")],
            labels=["0-30", "31-90", "91-180", "181+"],
        )
    )

    summary = analysis.groupby(
        "LeadTimeBand", observed=True
    ).agg(
        Bookings=("IsCanceled", "size"),
        MedianADR=("ADR", "median"),
        CancellationPercent=("IsCanceled", "mean"),
    )

    summary["CancellationPercent"] *= 100

    return summary.reset_index()


def plot_lead_time_relationships(summary, output_folder):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))

    charts = [
        ("MedianADR", "Median ADR (dataset units)", "%.2f"),
        ("CancellationPercent", "Canceled bookings (%)", "%.1f"),
    ]

    for axis, (column, title, number_format) in zip(axes, charts):
        bars = axis.bar(
            summary["LeadTimeBand"].astype(str),
            summary[column].astype(float),
        )
        axis.bar_label(bars, fmt=number_format, padding=3)
        axis.set_title(title)
        axis.set_xlabel("LeadTime band (days)")
        axis.margins(y=0.15)

    axes[1].set_ylim(0, 100)

    figure.tight_layout()
    figure.savefig(
        output_folder / "training_lead_time_relationships.png",
        dpi=150,
    )
    plt.close(figure)


def plot_category_frequencies(train, output_folder):
    charts = {
        "Meal": "training_meal_categories.png",
        "MarketSegment": "training_market_segment_categories.png",
        "CustomerType": "training_customer_type_categories.png",
    }

    for column, filename in charts.items():
        counts = train[column].value_counts(dropna=False)

        figure, axis = plt.subplots(figsize=(8, 4))

        bars = axis.barh(
            counts.index.astype(str),
            counts.to_numpy(),
        )

        axis.invert_yaxis()
        axis.bar_label(bars, fmt="%d", padding=3)
        axis.set_xlim(0, counts.max() * 1.20)
        axis.set_title(f"{column}: training category frequencies")
        axis.set_xlabel("Training bookings")

        figure.tight_layout()
        figure.savefig(output_folder / filename, dpi=150)
        plt.close(figure)


def plot_training_histograms(train, output_folder):
    adr = train["ADR"].dropna().astype(float)
    zoom_limit = float(adr.quantile(0.99))

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(adr, bins=40)
    axes[0].set_title("ADR: full training range")

    axes[1].hist(
        adr,
        bins=40,
        range=(float(adr.min()), zoom_limit),
    )
    axes[1].set_title(
        f"ADR: through training 99th percentile ({zoom_limit:.2f})\n"
        "Display zoom only"
    )

    for axis in axes:
        axis.set_xlabel("ADR (dataset units)")
        axis.set_ylabel("Training bookings")

    figure.tight_layout()
    figure.savefig(
        output_folder / "training_adr_histogram.png",
        dpi=150,
    )
    plt.close(figure)

    lead_time = train["LeadTime"].dropna().astype(float)

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(lead_time, bins=40)
    axis.set_title("LeadTime: training distribution")
    axis.set_xlabel("LeadTime (days)")
    axis.set_ylabel("Training bookings")

    figure.tight_layout()
    figure.savefig(
        output_folder / "training_leadtime_histogram.png",
        dpi=150,
    )
    plt.close(figure)


if __name__ == "__main__":
    train = load_training_data()

    summaries = {
        "training_data_summary.csv": summarize_training_data(train),
        "training_numeric_summary.csv": summarize_numeric_data(train),
        "training_quality_checks.csv": summarize_quality_checks(train),
        "training_category_frequencies.csv": summarize_categories(train),
        "training_duplicate_summary.csv": summarize_duplicates(train),
        "training_extreme_records.csv": summarize_extreme_records(train),
        "training_lead_time_relationships.csv": (
            summarize_lead_time_relationships(train)
        ),
    }

    output_folder = PROJECT_FOLDER / "outputs"
    output_folder.mkdir(exist_ok=True)

    print(f"Training bookings analyzed: {len(train):,}")

    for filename, table in summaries.items():
        table.to_csv(output_folder / filename, index=False)
        print(f"Saved outputs/{filename}")

    plot_training_histograms(train, output_folder)
    print("Saved outputs/training_adr_histogram.png")
    print("Saved outputs/training_leadtime_histogram.png")

    plot_category_frequencies(train, output_folder)
    print("Saved outputs/training_meal_categories.png")
    print("Saved outputs/training_market_segment_categories.png")
    print("Saved outputs/training_customer_type_categories.png")

    plot_lead_time_relationships(
        summaries["training_lead_time_relationships.csv"],
        output_folder,
    )
    print("Saved outputs/training_lead_time_relationships.png")
