import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.gui import charts, results
from src.gui.components import heading, metrics, report, table
from src.gui.labels import label, VARIANTS, setting_rows


def classification():
    split = st.radio("Saved evaluation", ["Validation", "Test"], horizontal=True).lower()
    frame = results.classification(split)
    frame["Candidate"] = frame.model.map(results.MODELS) + " · " + frame.variant.map(VARIANTS)
    if split == "test":
        st.warning("Previously evaluated across several frozen versions. Treat this as historical evidence, not a fresh holdout.")
    with st.container(key="panel_scores"):
        st.subheader("Cancellation classification")
        st.caption("Tuned CatBoost met both validation goals with 81.16% F1 and 790 false alarms. Alerts predict cancellation.")
        metric = st.selectbox("Rank by", ["f1", "precision", "recall", "accuracy", "roc_auc", "pr_auc"],
                              format_func=label, help="Precision measures how often alerts are correct. Recall measures the share of cancellations caught. F1 balances both. ROC-AUC and PR-AUC assess ranking across thresholds.")
        charts.ranking(frame.rename(columns={metric:label(metric)}), "Candidate", label(metric), percent=True)
    choice = st.selectbox("Inspect a configuration", frame.Candidate, index=len(frame)-1)
    row = frame.loc[frame.Candidate == choice].iloc[0]
    models = results.read_json(results.CLASSIFICATION / "records.json")["models"]
    record = next(r for r in models if r["model"] == row.model and r["variant"] == row.variant)
    cv = record["cv_f1"]
    metrics([("F1", f"{row.f1:.2%}"), ("Precision", f"{row.precision:.2%}"),
             ("Recall", f"{row.recall:.2%}"), ("Training CV · F1", f"{cv['mean']:.2%}")])
    a, b = st.columns(2)
    with a, st.container(key="panel_matrix"):
        st.subheader("Confusion matrix")
        fig = px.imshow(json.loads(row.confusion_matrix), text_auto=True,
                        color_continuous_scale=["#F2ECDD", "#174C40"],
                        x=["Kept", "Canceled"], y=["Kept", "Canceled"],
                        labels={"x":"Predicted", "y":"Actual"}, aspect="auto")
        fig.update_layout(coloraxis_showscale=False)
        charts.show(fig, 230)
        st.caption(f"{row.false_positives:,} false alarms · {row.false_negatives:,} missed cancellations")
    with b, st.container(key="panel_folds"):
        st.subheader("Group-aware cross-validation")
        fig = px.bar(x=[f"Fold {i}" for i in range(1, 6)], y=cv["fold_scores"],
                     color_discrete_sequence=[charts.GREEN])
        fig.update_yaxes(range=[0, 1], tickformat=".0%", title="F1")
        fig.update_xaxes(title=None)
        charts.show(fig, 230)
        st.caption(f"Fold standard deviation {cv['std']:.2%} · Fit time {row.fit_seconds:.2f} s")
    with st.expander("Model settings and dimensionality reduction"):
        if record["parameters"]:
            report(setting_rows(record["parameters"]))
        else:
            st.caption("Baseline configuration with no search adjustments.")
        st.write("PCA retains 30 components and about 92.27% of training variance. Binary LDA learns one component. Both are fitted within folds. Original features led both comparisons.")
    if split == "validation" and choice == "CatBoost · Optimized":
        if st.checkbox("Show validation ROC and precision–recall curves"):
            from src.gui.inference import classifier_stamp, validation_curves
            fpr, tpr, recall, precision = validation_curves(classifier_stamp())
            left, right = st.columns(2)
            with left:
                st.subheader(f"ROC-AUC · {row.roc_auc:.4f}")
                charts.show(px.line(x=fpr, y=tpr, labels={"x":"False positive rate", "y":"True positive rate"}))
            with right:
                st.subheader(f"PR-AUC · {row.pr_auc:.4f}")
                charts.show(px.line(x=recall, y=precision, labels={"x":"Recall", "y":"Precision"}))
    st.subheader("All configurations")
    table(frame.drop(columns=["model", "variant", "confusion_matrix"]).set_index("Candidate").reset_index(),
          f"classification_{split}")


def regression():
    final = results.regression_final()
    scores = final["metrics"]["final_test"]
    st.subheader("Average daily rate")
    st.write("Baseline Random Forest had the lowest validation MAE. RMSE and R² break ties. The final model used 67,265 development bookings.")
    metrics([("Final test " + label(k), f"{scores[k]:.3f}") for k in ["mae", "rmse", "mse", "r2"]])
    frame = pd.read_csv(results.REGRESSION / "milestone2_model_comparison.csv")
    with st.container(key="panel_scores"):
        st.subheader("Validation performance")
        metric = st.selectbox("Rank by", ["mae", "rmse", "mse", "r2"], format_func=label)
        charts.ranking(frame.rename(columns={"candidate":"Candidate",metric:label(metric)}), "Candidate", label(metric), lower=metric != "r2")
    table(frame.drop(columns=["model","variant","parameters"]), "regression_validation")
    with st.expander("Original features versus PCA"):
        st.write("525 components preserve about 95% of variance. Both models had lower MAE with original features.")
        table(pd.read_csv(results.REGRESSION / "milestone2_pca_comparison.csv").drop(columns=["model","variant"]), "regression_pca")
    with st.expander("Final test diagnostics"):
        for column, name in zip(st.columns(2), ["predicted_vs_actual", "residuals"]):
            column.image(str(results.REGRESSION / f"milestone2_final_{name}.png"))


def render():
    heading("Intelligence", "Model Performance", "Compare historical results and inspect the reliability of each estimate.")
    task = st.radio("Prediction task", ["Cancellation", "Daily rate"], horizontal=True, label_visibility="collapsed")
    if task == "Cancellation":
        classification()
    else:
        regression()
