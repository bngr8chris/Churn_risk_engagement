# Bank Customer Churn Research Dashboard

An interactive research dashboard for exploring bank customer churn, comparing
classification models, and testing unadjusted associations between customer
engagement indicators and attrition. Charts, metrics, and statistical results are
calculated from the dataset you load; the app does not fill the dashboard with
sample or randomly generated results.

## 1. Start the dashboard

You need Python and pip installed. From the project folder, run:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). Open it in a
browser. Keep the command running while you use the dashboard; press `Ctrl+C` in
the terminal when you are finished.

## 2. Load a dataset

Use the sidebar to upload one or more customer CSV files. You can compare the
files together on the Home page and choose one file for the detailed dashboard
sections.

If you want to use the
[Bank Customer Churn Prediction dataset](https://www.kaggle.com/datasets/shantanudhakadd/bank-customer-churn-prediction),
download its CSV from Kaggle in your browser and upload it. The app does not
download datasets automatically.

For each file, choose the outcome column in its sidebar setup. The app recognizes
common names such as `Exited`, `Churn`, and `Attrition`; otherwise, select any
column with exactly two non-missing values. For values other than familiar binary
labels (such as `0`/`1` or `Yes`/`No`), choose which value represents churn:

| Value | Meaning |
| --- | --- |
| `0` | Customer retained |
| `1` | Customer churned |

The standard Kaggle file also includes columns such as `Age`, `Geography`,
`Gender`, `Balance`, `NumOfProducts`, and `IsActiveMember`. Those are used in
relevant charts and engagement tests when present. A valid target is enough for
the core overview and classification, but optional columns that are absent
cannot be analyzed.

The Home page evaluates each uploaded file independently with all six models.
Each file's summary includes its row and feature counts, actual churn rates,
predicted churn shares, and test-set precision, recall, and F1. The selected
outcome is normalized internally to `Exited` (`1` = churned, `0` = retained).
The sidebar's detailed-analysis selector chooses which file to use on the other
dashboard pages.

## 3. Understand the processing

The app applies these steps to the loaded data:

1. Records the original row count, column count, and missing-cell counts.
2. Counts and removes exact duplicate rows. It removes rows whose `Exited`
   target is missing because their class is unknown.
3. Removes identifier-like columns (`CustomerId`, `RowNumber`, `Surname`, and
   `Id`, case-insensitively) and `Exited` from the predictor set. Identifiers
   should not teach a model a spurious relationship to the outcome.
4. Splits the cleaned data into a stratified 80% training set and 20% test set,
   using random state `42`. Stratification keeps the churn/retained class
   proportions similar in both sets.
5. Fits preprocessing only on the training data, then applies it to the test
   data. Numeric missing values are imputed with the training median and scaled;
   categorical missing values are imputed with the training most-frequent value
   and encoded as one-hot features. Categories first seen in the test set are
   safely ignored by the encoder.

This separation prevents information from the test set leaking into the
preprocessing or model fitting. The process is repeated independently for each
uploaded file. The Dataset Explorer reports source-data missing cells and exact
duplicates, cleanup counts, excluded columns, retained feature count, and final
train/test sizes.

## 4. Navigate the dashboard

### Home

Explains the workflow and provides a button link with a short description for
every dashboard section. Its batch comparison evaluates all uploaded files,
charts each model's predicted test-set churn percentage against the actual
test-set percentage, and gives a brief metric-based description below each
model's result.

### Research Overview

Presents the research title and four objectives: predicting attrition,
comparing supervised models, examining inactivity, and exploring product
relationships. KPI cards show the cleaned customer count, churned and retained
counts, churn percentage, and number of predictors retained after excluding the
target and identifiers. The outcome chart shows the churn/retained distribution.

### Full Evaluation

Evaluates every uploaded file in one report. Choose a classifier and probability
threshold to score each cleaned customer record. The report combines data
quality and churn statistics, held-out metrics for all six models, confusion
matrices and ROC curves, feature importance when supported, engagement tests,
and churn breakdowns by available customer characteristics. Combined raw and
scored-record tables can be inspected or downloaded as CSV. Holdout metrics use
only the test split; the full-file scores also include training records and
should not be read as unbiased performance estimates.

### Dataset Explorer

Use this page to check the selected file before interpreting model results. It
shows the file name, original dimensions, missing cells, duplicate rows,
preprocessing audit, and split sizes. The schema table lists every column's data
type, number of distinct values, and missing-value count. The preview shows the
first 20 records. If numeric columns exist, select one to display its histogram.

### Experiment 1: Churn Classification

The research question is whether demographic and banking characteristics can
predict churn. Three classifiers use the same train/test rows:

- **Logistic Regression**: a linear classification baseline.
- **Decision Tree**: a tree model that learns feature-based splits.
- **Random Forest**: an ensemble of decision trees.

All three use balanced class weights to account for different class
frequencies. The reported metrics are calculated on the held-out test data:

| Metric | What it indicates |
| --- | --- |
| Accuracy | Fraction of all test customers classified correctly. |
| Precision | Of customers predicted to churn, the fraction who actually churned. |
| Recall | Of customers who actually churned, the fraction the model identified. |
| F1 score | Harmonic mean of precision and recall; used to select the displayed best model. |
| ROC-AUC | How well the model ranks churn cases above retained cases across thresholds; `0.5` is chance-level ranking and `1.0` is perfect ranking. |

The table compares these metrics, and the dashboard names the model with the
highest test F1 score. The model selector displays that model's metric cards and
confusion matrix. In a confusion matrix, rows are actual outcomes and columns
are predictions; the churn row shows detected churners and missed churners.
The ROC chart compares all models and includes a chance diagonal.

Additional charts calculate churn rates by age bands, geography, gender,
account-balance quantile bands, and product count. They describe the loaded
sample and do not adjust for other variables. The feature-importance chart ranks
up to 15 encoded predictors:

- Logistic Regression shows absolute coefficient magnitude as importance. Its
  coefficient table also shows direction: a positive coefficient corresponds
  to higher modeled churn odds, and a negative coefficient to lower modeled
  churn odds, holding other encoded inputs fixed.
- Decision Tree and Random Forest show impurity-based feature importance. These
  rankings are predictive summaries, not causal explanations.

### Experiment 2: Engagement & Risk

This page investigates whether engagement indicators are associated with churn.
When the matching columns exist, it calculates churn rates by `IsActiveMember`
and `NumOfProducts`, then reports Pearson chi-square tests of independence and
Cramér's V for each factor.

A small p-value (the Findings page uses `p < 0.05` as its reporting threshold)
is evidence against independence under the test assumptions. Cramér's V
summarizes association strength from `0` (no association) toward `1` (stronger
association); interpretation depends on the table and research context. Neither
statistic establishes that engagement causes churn. These are unadjusted
observational comparisons and may be affected by confounding.

If neither engagement column is available, the app explains that the engagement
analysis cannot be calculated. If only one is present, it reports that measure.

### Experiment 3: Model Churn Percentage Comparison

Compares the percentage and count of held-out test customers each of the six
classifiers predicts will churn at a shared, adjustable probability threshold.
The chart includes the actual churn percentage in the same test set as a
reference. Predicted churn percentage is not a model-performance metric and
depends on the threshold; it should not be interpreted as a causal estimate.

### Model Performance

Provides the model comparison and inspection views from Experiment 1, including
the metrics, model selector, confusion matrix, ROC curves, and feature
importance. Use this page when you want to focus on model diagnostics rather
than the experiment description.

### Statistical Analysis

Charts accuracy, precision, recall, F1, and ROC-AUC side-by-side for all models.
It also presents chi-square statistics, p-values, and Cramér's V for available
engagement factors, plus the evaluation split sizes and random seed.

### Data Breakdown & Formula Analysis

Provides a separate comparison workspace for reviewing churn outcomes across one
or two customer variables. Numeric variables are grouped into readable quantile
bands. The view supports churn rate, churned-customer count, retained-customer
count, and total-customer count, with a detailed breakdown table and the
formula used for each calculation.

### Findings & Limitations

Summarizes which classifier has the highest test F1 and gives the calculated
engagement-test results. It also notes limitations, including dataset
representativeness, random rather than future-period evaluation, the default
classification threshold, and the non-causal nature of feature importance and
engagement associations.

## 5. Interpret results responsibly

- The default prediction threshold is `0.5`. Changing it can trade precision
  against recall; no business cost for false alarms or missed churn is provided.
- A high accuracy score alone can be misleading if churn is a minority class.
  Compare precision, recall, F1, ROC-AUC, and the confusion matrix as well.
- The holdout result estimates performance on a random sample from the same
  dataset, not necessarily on future customers or another bank.
- Feature importance does not show that changing a feature will change churn.
- The chi-square analyses are unadjusted and do not account for confounding or
  multiple testing.
- The dashboard is intended for research and demonstration, not as a validated
  production decision system.

## Troubleshooting

- **CSV could not be read:** Confirm each file is a valid, non-empty CSV and
  upload it again.
- **Outcome column is not recognized:** Choose a column with exactly two
  non-missing values for each uploaded file. If its labels are unfamiliar,
  select the value that means churn in the sidebar.
- **Too few examples in a class:** Stratified splitting requires at least two
  cleaned records in each churn class. Check the target values and upload a
  sufficiently large dataset.
- **An engagement or group chart is absent:** The relevant source column may not
  be present. The corresponding analysis is only calculated when its input
  column is available.
