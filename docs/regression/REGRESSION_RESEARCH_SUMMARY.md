# ADR Regression Research Summary

## Objective

The regression component predicts a hotel's **average daily rate (ADR)** from the H2 hotel-booking dataset at a recorded pre-arrival booking snapshot. In the source publication, ADR is the average of lodging transactions divided by the number of occupied nights, and the published records may represent either canceled or non-canceled bookings. The prediction is therefore an estimate of the ADR recorded for a booking, not guaranteed realized revenue. The implementation uses only information defensible at the chosen prediction point and excludes post-outcome or change-sensitive fields that could reveal later events.

The work satisfies the CSE382 requirement to compare at least three regression algorithms, tune them without consulting the final test set, evaluate with MAE, MSE, RMSE, and R², save a reusable fitted pipeline, and provide command-line training and prediction workflows. Model selection used validation MAE, with RMSE and R² as tie-breakers. The final test partition was evaluated once after the winning configuration had been frozen.

## Data Preparation

The implementation reuses the team's shared H2 loader, duplicate-group split, and preprocessing policies. Exact duplicate records are kept in the same partition by a seeded 70/15/15 group-aware split, producing 55,299 training rows, 11,966 validation rows, and 12,065 final-test rows with zero duplicate-group overlap. Twenty pre-arrival predictors are used: ten numerical booking quantities and ten categorical booking descriptors. `Children` is median-imputed from training data; `Country`, `Agent`, and `Company` use explicit missing-value categories; numerical values are otherwise retained under the documented H2 policies. Linear, Ridge, and Random Forest pipelines use sparse one-hot encoding with unknown-category handling. HistGradientBoosting uses a separate dense representation with ordinal category codes marked explicitly as categorical, avoiding an incompatible sparse one-hot input.

Leakage controls exclude `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DepositType`, and `DaysInWaitingList`. Calendar identifiers were conservatively deferred because their operational availability at the prediction point was not demonstrated. Every learned transformation is fitted only inside a pipeline on the relevant training fold. The validation search never loads the final-test partition, and the finalization routine refuses a second recorded final evaluation.

## Models

Ordinary Least Squares (OLS) Linear Regression established the interpretable Milestone 1 baseline and was compared with mean and median dummy regressors. Milestone 2 added Ridge Regression, Random Forest, and HistGradientBoosting, each with a documented baseline and leakage-safe hyperparameter search. Ridge regularizes correlated one-hot coefficients; Random Forest averages bootstrapped decision trees to model nonlinear interactions; HistGradientBoosting builds additive trees using histogram-binned numerical data and native categorical splits. Principal Component Analysis (PCA) was also evaluated at a 95% explained-variance threshold with Ridge and Random Forest, but it degraded validation accuracy and was not selected.

## Results

| Experiment | Split | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| Mean dummy | Validation | 29.4020 | 1,568.7219 | 39.6071 | -0.0003 |
| Median dummy | Validation | 29.0721 | 1,604.3240 | 40.0540 | -0.0230 |
| OLS baseline | Validation | 15.9404 | 554.6332 | 23.5507 | 0.6463 |
| Ridge baseline | Validation | 15.9297 | 556.2910 | 23.5858 | 0.6453 |
| Ridge tuned | Validation | 15.9176 | 555.9494 | 23.5786 | 0.6455 |
| Random Forest baseline | Validation | **11.4274** | **393.3591** | **19.8333** | **0.7492** |
| Random Forest tuned | Validation | 12.2110 | 417.1650 | 20.4246 | 0.7340 |
| HistGradientBoosting baseline | Validation | 12.4455 | 409.7681 | 20.2427 | 0.7387 |
| HistGradientBoosting tuned | Validation | 12.3686 | 396.4768 | 19.9117 | 0.7472 |
| Frozen Random Forest | Final test | **11.8631** | **400.8908** | **20.0223** | **0.7438** |

The OLS baseline substantially improved on both constant predictors, reducing validation MAE by roughly 45%. Its training RMSE (31.8703) exceeded its validation RMSE because one training observation has ADR 5,400; this point alone heavily affects squared-error diagnostics and illustrates why MAE and RMSE should be interpreted together. OLS residual plots also show heteroscedasticity, heavy tails, compression of high ADR values, and large errors for zero-ADR and zero-night records.

The untuned Random Forest achieved the lowest validation MAE and was frozen before final evaluation. Its one-time final-test result remained close to validation performance, which supports reasonable generalization on this split without implying universal accuracy or optimality. The highest-error final-test records are concentrated in unusual zero-ADR and high-ADR cases; the top 1% of absolute errors account for about 29.94% of squared error. PCA retained 525 components and 95.02% of variance but worsened both Ridge and Random Forest, showing that variance preservation did not preserve the predictive structure needed for ADR.

## Research Connections

The design follows the original H2 publication by António, de Almeida, and Nunes (2019) for dataset semantics and prediction-time interpretation. Ridge follows Hoerl and Kennard's regularized least-squares formulation; the forest comparison follows Breiman's ensemble rationale; and gradient boosting follows Friedman's stage-wise additive modeling framework. Randomized hyperparameter search is supported by Bergstra and Bengio's finding that random search can be more efficient than exhaustive grids when only some dimensions are influential. Group-aware validation and strict separation address the leakage and dependence risks discussed by Kaufman et al., Roberts et al., and Cawley and Talbot. Diagnostic plots complement aggregate metrics in the spirit of Anscombe's warning that numerical summaries alone can conceal important structure.

These references motivate the methods rather than proving that a particular algorithm must win on H2. The empirical conclusion comes from this repository's frozen split and recorded experiments: nonlinear tree ensembles captured ADR relationships that the additive OLS model could not, while conservative test-set governance kept selection evidence separate from final evaluation.

## Deliverables

The component includes regression model factories, preprocessing-compatible pipelines, validation and final-evaluation orchestration, PCA experiments, metric and residual-diagnostic utilities, strict saved-artifact schema validation, command-line training and prediction scripts, automated tests, JSON result records, prediction tables, and diagnostic plots. Generated model artifacts remain local and are excluded from version control; inference loads the complete fitted preprocessing-and-model pipeline and requires the exact 20-column feature schema.

## Conclusion

The completed implementation provides a reproducible, leakage-aware progression from an interpretable OLS baseline to a selected Random Forest model. The final result—MAE 11.8631, RMSE 20.0223, and R² 0.7438 on the single protected test evaluation—is credible evidence for this fixed H2 experiment, not a claim of perfect prediction or guaranteed deployment performance. Remaining work is operational rather than additional test-driven optimization: preserve the frozen evidence, monitor unusual ADR regimes, and retrain only under a new, explicitly versioned experimental protocol if the data or prediction point changes.

### Key references

- António, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief, 22*, 41–49. https://doi.org/10.1016/j.dib.2018.11.126
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305. https://www.jmlr.org/papers/v13/bergstra12a.html
- Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. https://doi.org/10.1023/A:1010933404324
- Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research, 11*, 2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15. https://doi.org/10.1145/2382577.2382579
