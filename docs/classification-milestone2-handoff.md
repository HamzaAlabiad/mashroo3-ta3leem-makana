# Classification handoff for Milestone 2

Run these PowerShell commands from Project using Python 3.14. Install the pinned packages once.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Demonstrate one experiment

Start with the Decision Tree baseline. Read make_classifier, build_pipeline and main in that order. In main, the loader supplies X_train and y_train for learning, plus X_validation and y_validation for evaluation. The model turns each validation booking into a probability. A probability above 0.5 predicts cancellation. An exact tie predicts class 0.

```powershell
.\.venv\Scripts\python.exe -m src.classification.decision_tree.baseline
.\.venv\Scripts\python.exe -m src.classification.decision_tree.tuned
.\.venv\Scripts\python.exe -m src.classification.random_forest.pca
.\.venv\Scripts\python.exe -m src.classification.logistic_regression.lda
.\.venv\Scripts\python.exe -m src.classification.catboost.tuned
```

Each module displays its saved five-fold F1, validation metrics, fit time and confusion matrix by default. Choose a model and variant from this table.

| Folder | Runnable modules |
|---|---|
| logistic_regression | baseline, tuned, pca, lda |
| decision_tree | baseline, tuned |
| random_forest | baseline, tuned, pca |
| catboost | baseline, tuned |

## Repeat a development experiment

```powershell
.\.venv\Scripts\python.exe -m src.classification.logistic_regression.baseline --train --save
.\.venv\Scripts\python.exe -m src.classification.logistic_regression.tuned --tune --save
```

- Use --train on any experiment to evaluate fixed settings in five folds, fit the full training partition and score validation.
- Use --tune on a tuned module to repeat its search. The three scikit-learn models use GridSearchCV with cancellation F1 as the refit metric. Logistic Regression tries three settings and Decision Tree tries six. Random Forest replays the four original, nine expanded and two pilot trials together. Some settings occur in multiple stages. The historical runs used separate stages.
- CatBoost replays four exploratory settings and six weighted 600-iteration candidates. The six weighted trials use a training out-of-fold limit of 3,666 false alarms. The shortlist includes the best eligible mean F1 and, where available, a lower-alert candidate within 0.004 F1. To qualify on validation a candidate must gain at least 0.005 F1 over the recorded tuned forest and raise at most 800 false alarms. Validation F1 then fewer false alarms determine the winner. The earlier four trials provide context.
- Add --save to write a development JSON under outputs/classification/cli_suite/development/. The saved comparison and demo selection stay frozen. To rebuild the original Milestone 1 outputs, run the logistic_regression baseline with --milestone1.

The saved split has 55,299 training, 11,966 validation and 12,065 test bookings. The five stratified training folds use duplicate groups and seed 42. Each fit learns preprocessing from its own training rows. The scikit-learn classifiers use the shared preprocessor. CatBoost uses the shared replacement rules and native categorical inputs. PCA uses 30 components. Binary LDA learns one supervised component from training labels. Both transformations run inside their pipelines.

## Compare models and inspect searches

```powershell
.\.venv\Scripts\python.exe main.py analyze
.\.venv\Scripts\python.exe main.py compare --split validation
.\.venv\Scripts\python.exe main.py compare --split test
.\.venv\Scripts\python.exe main.py compare --model catboost --variant tuned --details
.\.venv\Scripts\python.exe main.py tuning --model random_forest
.\.venv\Scripts\python.exe main.py tuning --model catboost
.\.venv\Scripts\python.exe main.py evaluate
```

Include outputs/classification/cli_suite/records.json with the source. It contains all 11 configurations, fold information, both sets of metrics, search histories and source references. The evaluate command exports the two comparison CSV files from these records. The test view reads previously measured results. The test partition was evaluated across multiple frozen experiment versions. Keep this limitation in the report. ROC-AUC and trapezoidal PR-AUC use cancellation probabilities.

## Rebuild demo pipelines and predict

```powershell
.\.venv\Scripts\python.exe main.py train --model catboost --variant tuned
.\.venv\Scripts\python.exe main.py train --model random_forest --variant tuned
.\.venv\Scripts\python.exe main.py predict --example 01
.\.venv\Scripts\python.exe main.py predict --model random_forest --input examples/bookings/booking_01.json
.\.venv\Scripts\python.exe main.py predict-examples
```

The main train command fits one selected configuration, checks its validation confusion matrix and verifies the saved pipeline after reloading it. The default predictor is tuned CatBoost. Both models are required for the 20-example comparison. Prediction accepts the 20 raw booking fields and returns model, IsCanceled and cancellation_probability. Keep artifacts/classification/cli/ locally for the demonstration and exclude fitted pipelines from the submission ZIP.

The shared CLI uses compare_models for saved results, cross_validation for folds, evaluation for metrics and predict for inference. The package entry points and the small catalog and supplemental_test forwarding modules preserve older commands and imports. Historical final evaluation and artifact rebuilding use the original frozen records under milestone2_five_fold. The current demo uses main.py.
