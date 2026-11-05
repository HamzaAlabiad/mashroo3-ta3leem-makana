# Classification baseline handoff for Milestone 1

## What is ready

Abdullah's notebook Blocks 3-5 are packaged in `src/classification/baseline.py`. Model settings, the two pipeline steps, training/prediction calls, class-1 probabilities and metric calculations are retained. The package adds functions, a module entry point, class-order checking, timing/iteration records, JSON export and a labeled confusion-matrix figure. The notebook remains unchanged.

Run from the Project repository root:

```powershell
.\.venv\Scripts\python.exe -m src.classification.baseline
```

The command uses Ahmed's `load_supervised_data("classification")` and fresh preprocessor, fits only on training data, and evaluates only validation. It does not run tuning, PCA/LDA, cross-validation, other classifiers, final-test evaluation, or fitted-artifact serialization.

| Validation result | Value |
| --- | ---: |
| Accuracy | 0.814223633629 |
| Precision for cancellation | 0.805160726000 |
| Recall for cancellation | 0.734343837256 |
| F1 for cancellation | 0.768123500574 |
| ROC-AUC | 0.893747937306 |

Confusion matrix, with actual classes as rows and predicted classes as columns, ordered [0, 1]: `[[6061, 891], [1332, 3682]]`.

The module reproduced all five saved notebook metrics to absolute tolerance 1e-12 and reproduced the matrix exactly. The verification run used 173 optimizer iterations, below max_iter=1000. Elapsed fitting time is recorded in the JSON and varies by run. The source CSV, split membership, notebook, README and all seven shared preprocessing modules were hash-checked and unchanged.

## Files for the team

- `src/classification/__init__.py` and `baseline.py`: runnable classification module.
- `outputs/classification/validation_metrics.json`: metrics, settings, class convention, input counts, source feature configuration, timing, iterations and versions.
- `outputs/classification/validation_confusion_matrix.png`: figure for the team report.
- `outputs/document/Classification_Milestone_1_Report.docx`: editable individual classification report using the Engineering Lab Report template. It supports, but does not replace, the team's progress report.

The model uses C=1.0, solver="lbfgs", max_iter=1000 and l1_ratio=0.0 (L2 regularization). Cancellation is class 1; class predictions use the estimator's default binary rule, with the probability boundary at 0.5. Training has 55,299 rows and validation 11,966; 20 source columns expand to 595 model inputs.

## README checklist for Abdullah to write himself

Add a classification section in your own words, line by line. Cover these points:

1. Purpose: predict eventual `IsCanceled` at the team's assumed booking-creation point.
2. Dependencies: the shared loader, preprocessing and saved data/split pair; use the existing Python 3.14 environment instructions.
3. Exact run command shown above, run from the repository root.
4. Model: one untuned L2-regularized Logistic Regression and its fixed settings.
5. Outputs: the metrics JSON and confusion-matrix PNG under `outputs/classification/`.
6. A concise validation-result summary and a link to the classification report.
7. Leakage boundary: target/outcome fields excluded, preprocessing fitted on training only, final test untouched, historical creation-time uncertainty remains.
8. Contribution: credit Hamza's data/splits/EDA, Ahmed's preprocessing/policies, and Abdullah's classification implementation/evaluation/interpretation.
9. Future work: Decision Tree and Random Forest, tuning, group-aware CV, PCA/LDA comparisons, controlled final test, saved inference and application integration.

The team must also include the repository URL and submitted commit SHA in its README as required by the PDF. Get the submitted SHA only after deciding which actual commit is being submitted. Do not invent it or use a stale preprocessing revision as the final submitted SHA.

## Git commands for Abdullah only

The mentor has not run any Git commands. Run these yourself in PowerShell from Project. Review each staged set before committing. The untracked PDF, learning notebooks, requirements-dev file and other local notes are deliberately not included by these commands; do not use `git add .` as a substitute.

```powershell
git branch --show-current
git status --short
git add -- src/classification/__init__.py src/classification/baseline.py outputs/classification/validation_metrics.json outputs/classification/validation_confusion_matrix.png
git diff --cached --stat
git diff --cached -- src/classification/baseline.py
git commit -m "Add untuned classification baseline and validation results"
git add -- outputs/document/Classification_Milestone_1_Report.docx docs/classification-handoff.md
git diff --cached --stat
git commit -m "Document classification milestone one results and handoff"
```

The expected working branch is `abdullah-classification`. If the first command reports another branch, or status lists unexpected tracked edits, stop and review before staging. If unrelated files were already staged, unstage just those paths yourself before committing; the commands above do not remove earlier staged files.

After you finish and review your own README section:

```powershell
git add -- README.md
git diff --cached -- README.md
git commit -m "Add classification setup and run instructions"
git push -u origin abdullah-classification
```

If a push is rejected because the remote changed, do not force-push. Share the error for a safe update plan.

## Team handoff checklist

- Share your pushed branch URL with the team: `https://github.com/HamzaAlabiad/mashroo3-ta3leem-makana/tree/abdullah-classification` after the push succeeds.
- Open a pull request from that branch into main, or follow the team's agreed review process. Do not say it is merged until it actually is.
- Ask the reviewer to run the module command and inspect its results and leakage notes.
- Provide the metrics JSON, figure and Word report to whoever assembles the progress report.
- Coordinate merging with the team; the mentor does not send messages or merge on your behalf.
- For the submitted version, obtain its real SHA using `git rev-parse HEAD` after checking out that version. Let the team record it in the README according to its submission procedure.
- The final milestone ZIP must include source, dependencies, README, report and result tables/figures, and exclude `.venv`, `.git`, temporary files, trained models and serialized fitted pipelines. No fitted model file is generated by this baseline command.

Completing these Git and README actions remains Abdullah's work. The local packaged baseline alone does not prove that they have been committed, pushed or merged.
