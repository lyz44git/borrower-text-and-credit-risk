# Changes to the analysis plan and choices it left open

The plan (`design/analysis_plan.md`, SHA-256 in `logs/plan_hash.txt`) has not been edited. This file records where the
code had to choose something the plan did not fix, and the one analysis added after results were seen.

## Choices the plan left open

- **Seeds.** The plan fits seed 0 and repeats the primary comparisons with seeds 1 to 4, reporting the mean. Every
  LightGBM layer is fitted with seeds 0 to 4 and the reported AUC is the mean over the five; inside each bootstrap
  draw the AUC is also the mean over the five seeds, so the intervals include seed variation.
- **Description placebos.** "Each text replaced by that of another loan from the same issue month and sub-grade in
  the same split" is applied among loans that have a description. Swapping in loans without one would also move the
  presence and length features, which belong to the previous layer (D0).
- **Description test, with and without text.** The description-window gains are reported for all test loans (the
  plan) and, in addition, for the test loans that have a description.
- **H2O settings.** H2O grows trees by depth, LightGBM by leaves. Depth 5 (at most 32 leaves) stands in for 31 leaves;
  the other settings match (learning rate 0.05, at least 200 loans per leaf, 80% row and column sampling, early
  stopping on validation log loss). H2O is fitted with seed 0 only, with release 3.46.0.9 (3.48.0.1 asks for a
  licence key at start-up).
- **Row order.** LightGBM's row sampling and the text models depend on the order of rows, and Spark does not keep the
  file order, so the sample is kept in loan-id order in both the pandas and the Spark build. Order alone moved the
  main-window AUCs in the fourth decimal.
- **AWS run.** The plan names EMR Serverless for the Spark step. The run uses an AWS account on the Free plan, which
  does not offer EMR, so the same PySpark script runs as a SageMaker Processing job on the Spark 3.5 container.
  The account's quotas allow processing jobs on t3 instances and no training jobs, so the models are also fitted in a
  SageMaker Processing job, on ml.t3.xlarge like the Spark step. Athena was available and counts the rows as
  planned. The training container installs the LightGBM, scikit-learn, pandas and PyArrow versions of the local
  run (`aws/requirements.txt`).

## Added after results were seen (2026-12-08)

- **Occupation window** (`scripts/06_occupation_window.py`, `reports/occupation/`). The main-window job-title score
  failed, and its population stability index jumped from 0.41 in 2013 to 1.17 and 1.20 in 2014 and 2015. The
  most common values show why: up to 2013-09 the field holds the employer's name ("us army", "walmart", "bank of
  america"); from 2013-10 it holds the occupation ("teacher", "manager", "registered nurse"). The main-window score was
  fitted on employer names and applied to occupations. The same layers, placebo and rule are therefore refitted on
  occupations only: fit 2013-10 to 2014-09, validation 2014-10 to 2014-12, test 2015. This is exploratory: it was
  chosen after seeing the main-window result and is reported apart from the plan's rule.

- **Published designs** (`scripts/08_published_designs.py`, `reports/published_designs/`). The description gain
  (0.0024 on all test loans, 0.0069 on those with a description) is smaller than the best-known published gain
  (0.019, Netzer et al. 2019, Prosper). To see how much of the distance is design, the description score is added
  to three baselines (the eight application fields of Sanz-Guerrero and Arroyo 2024; B; B+G) on the loans with a
  description, out of time and under random stratified 5-fold cross-validation, and the out-of-time gain is split
  by the number of words written. This is exploratory: it was chosen after seeing the description results, uses
  seeds 0 to 2, and reports point estimates without intervals. Nothing in the plan's rule changes.

- **Gain accounting** (`scripts/09_gain_accounting.py`, `reports/gain_accounting/`). From the saved test predictions
  of the description window, without refitting: the content gain split exactly over pairs by who wrote a
  description and by whether the two loans share a sub-grade, and the grade, B+G and content gain before and after
  2012-11, when the platform replaced its grading model. Exploratory, point estimates, chosen after the results.
- **Learning curve and back-test** (`scripts/10_learning_curve_backtest.py`, `reports/learning_curve_backtest/`).
  On loans with a description: (A) one fixed test set (issued 2013-04 to 2014-03) scored by fit samples that differ
  in age and size (the plan's early loans, the same number from 2012, everything to 2012-12, random draws of 5,000
  to 30,000); (B) each quarter from 2012Q3 to 2014Q1 scored by a model fitted on every earlier loan or only on loans
  issued at least 40 months before the quarter, whose outcome was known. In each fit sample a random 15% is held
  out for early stopping. Exploratory, chosen after the results, seeds 0 to 2.
