"""Display labels only. Model input columns retain their original names."""
import re

import pandas as pd

FIELDS = {
    "ArrivalDateMonth":"Arrival month", "LeadTime":"Days booked in advance",
    "StaysInWeekNights":"Weekday nights", "StaysInWeekendNights":"Weekend nights",
    "ReservedRoomType":"Reserved room", "Meal":"Meal plan", "Country":"Country code",
    "PreviousCancellations":"Previous cancellations", "PreviousBookingsNotCanceled":"Previous bookings kept",
    "RequiredCarParkingSpaces":"Parking spaces", "TotalOfSpecialRequests":"Special requests",
    "CustomerType":"Booking type", "MarketSegment":"Booking segment",
    "DistributionChannel":"Booking channel", "IsRepeatedGuest":"Returning guest",
    "Agent":"Agency reference", "Company":"Company reference", "IsCanceled":"Cancellation status",
    "ADR":"Average daily rate", "PercentOfBookings":"Share (%)", "RowId":"Booking reference",
    "K":"Clusters", "Davies_Bouldin":"Davies–Bouldin", "FitSeconds":"Fit time (s)",
    "MinSamples":"Minimum samples", "Epsilon":"Radius", "PC1":"First component", "PC2":"Second component",
    "SelectedConfiguration":"Selected", "BestSilhouette":"Selected", "Metric":"Distance",
    "r2":"R²", "mse":"MSE", "mae":"MAE", "rmse":"RMSE", "cv_best_mae":"Best CV MAE",
    "f1":"F1", "roc_auc":"ROC-AUC", "pr_auc":"PR-AUC", "false_positives":"False alarms",
    "false_negatives":"Missed cancellations", "fit_seconds":"Fit time (s)", "search_seconds":"Search time (s)",
    "pca_components":"PCA components", "explained_variance_ratio":"Variance retained",
    "mean_cv_mae":"Mean CV MAE", "std_cv_score":"Score deviation","mean_fit_seconds":"Mean fit time (s)",
    "NoisePercentage":"Noise (%)", "EvaluationBookings":"Bookings scored"
}
MEALS = {"BB":"Bed and breakfast", "HB":"Half board", "FB":"Full board", "SC":"Self catering"}
CHANNELS = {"TA/TO":"Travel agencies", "GDS":"Global distribution", "Undefined":"Other"}
MARKETS = {"Online TA":"Online agency", "Offline TA/TO":"Offline agency",
           "Complementary":"Complimentary", "Undefined":"Other"}
VARIANTS = {"baseline":"Baseline", "tuned":"Optimized", "pca":"PCA", "lda":"LDA"}


def label(key):
    if key in FIELDS:
        return FIELDS[key]
    if " " in key or key.isupper() or key[:1].isupper() and key[1:].islower():
        return key
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", key).replace("_", " ")
    return words.capitalize()


def display_table(frame):
    return frame.rename(columns=label).copy()


SETTINGS = {
    "iterations": ("Boosting rounds", "Number of successive trees"),
    "n_estimators": ("Trees", "Number of trees in the forest"),
    "max_depth": ("Maximum depth", "Limits how deep each tree can grow"),
    "depth": ("Tree depth", "Controls the complexity of each tree"),
    "learning_rate": ("Learning rate", "Contribution of each new tree"),
    "min_samples_leaf": ("Minimum leaf size", "Fewest bookings allowed in a leaf"),
    "max_features": ("Features per split", "Share of available inputs considered at each split"),
    "max_samples": ("Sample per tree", "Share of training rows drawn for each tree"),
    "C": ("Inverse penalty strength", "Smaller values apply stronger regularization"),
    "alpha": ("Ridge penalty", "Larger values shrink coefficients more strongly"),
    "max_iter": ("Maximum rounds", "Upper limit on boosting rounds"),
    "l2_regularization": ("L2 penalty", "Discourages large leaf values"),
    "max_leaf_nodes": ("Maximum leaves", "Limits terminal nodes in each tree"),
    "class_weights": ("Class weights", "Relative influence of kept and canceled bookings"),
}


def setting_rows(settings):
    rows = []
    for raw, value in settings.items():
        key = raw.split("__")[-1]
        name, purpose = SETTINGS.get(key, (label(key), "Model configuration"))
        if key == "class_weights":
            value = f"Kept {value[0]} · Canceled {value[1]}"
        elif value is None:
            value = "Unlimited"
        elif key in ("max_features", "max_samples") and isinstance(value, float):
            value = f"{value:.0%}"
        rows.append({"Parameter":name, "Value":str(value), "Purpose":purpose})
    return pd.DataFrame(rows)


def short_settings(settings):
    return " · ".join(f"{r.Parameter} {r.Value}" for r in setting_rows(settings).itertuples())
