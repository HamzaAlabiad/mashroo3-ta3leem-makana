from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "Meal", "Country",
    "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
    "ReservedRoomType", "AssignedRoomType", "BookingChanges",
    "DepositType", "Agent", "Company", "DaysInWaitingList",
    "CustomerType", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests", "ReservationStatus",
    "ReservationStatusDate",
]


INTEGER_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
    "BookingChanges", "DaysInWaitingList",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]


def load_h2():
    project_folder = Path(__file__).resolve().parents[2]
    data_path = project_folder / "data" / "H2.csv"

    data = pd.read_csv(
        data_path,
        dtype=str,
        keep_default_na=False,
    )

    data = data.apply(lambda column: column.str.strip())

    if data.shape != (79330, 31):
        raise ValueError(f"Unexpected H2 dimensions: {data.shape}")

    if data.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError("H2 column names or order do not match.")

    for column in INTEGER_COLUMNS:
        values = data[column]

        if column == "Children":
            values = values.replace("NA", pd.NA)

        data[column] = pd.to_numeric(values, errors="raise").astype("Int64")

    data["ADR"] = pd.to_numeric(data["ADR"], errors="raise").astype("Float64")

    data["ReservationStatusDate"] = pd.to_datetime(
        data["ReservationStatusDate"],
        format="%Y-%m-%d",
        errors="raise",
    )

    arrival_text = (
        data["ArrivalDateYear"].astype(str)
        + "-"
        + data["ArrivalDateMonth"]
        + "-"
        + data["ArrivalDateDayOfMonth"].astype(str)
    )

    arrival_dates = pd.to_datetime(
        arrival_text,
        format="%Y-%B-%d",
        errors="raise",
    )

    if data["ReservationStatusDate"].isna().any() or arrival_dates.isna().any():
        raise ValueError("Missing reservation-status or arrival dates.")

    if (
        arrival_dates.min() != pd.Timestamp("2015-07-01")
        or arrival_dates.max() != pd.Timestamp("2017-08-31")
    ):
        raise ValueError("Arrival-date coverage does not match the specification.")

    return data


if __name__ == "__main__":
    data = load_h2()
    print(f"H2 verified: {data.shape[0]:,} rows, {data.shape[1]} columns.")
    print("Original column names and order match.")
