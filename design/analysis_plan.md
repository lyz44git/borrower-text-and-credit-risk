# What does a borrower's own text add to a credit score? — analysis plan

Written on 2026-12-08, before the loan file was downloaded or opened. Nothing about these loans is known beyond the
public description of the file. The SHA-256 of this file and the UTC time are appended to `logs/plan_hash.txt`, and
every model script checks the hash before it fits anything. Changes made afterwards are listed in
`design/deviations.md` with the reason and the date.

## What is known when this is written

- The file: LendingClub accepted loans, 2007 to 2018Q4, as mirrored on Kaggle ("All Lending Club loan data",
  CC0 public domain, about 648 MB, last updated 2019-04-10). It has not been downloaded.
- In general terms: the platform recorded the borrower's FICO range and credit-bureau attributes at application,
  assigned a grade, and for some years let borrowers write a free-text description of the loan; it also recorded a
  free-text job title. When the description stopped being collected is not known here; step 0 counts it.
- No model of this study has been fitted, and no outcome has been tabulated.

## Question

A lender that already scores applicants on credit-bureau data is offered a new source: text the applicant writes.
The questions are the ones asked before such a source is put into a credit strategy, in a fixed order.

1. **Baseline.** How well do bureau and application data alone rank later loans by default risk, and how does the
   platform's own grade compare?
2. **Job title.** Does the job title, available in every year, add to the ranking beyond the baseline and the grade?
3. **Description.** Does the description add beyond that, and if so, is it the sentiment of the text, its content,
   or only whether the applicant wrote anything and how much?
4. **Placebo.** Does the gain disappear when each text is swapped with another applicant's from the same month and
   grade? If it does not, the gain is not about what the applicant wrote.
5. **Decision.** Declining the riskiest 10%, how many loans does the text change, and how many defaults does it
   avoid per 10,000 loans, overall and among applicants with a short credit history?
6. **Interruption.** What happens to a model that uses the description once the platform stops collecting it, and
   how much does the job title alone keep?

## Data

- Unit: one loan at origination. Sample: 36-month loans issued 2007-06 to 2015-12, individual applications. Every
  such loan has reached its maturity date by the end of the file. 60-month loans are not used: those issued after
  2013-12 had not matured by the end of the file.
- Outcome: 1 if the final status is Charged Off or Default (including the "Does not meet the credit policy" variants),
  0 if Fully Paid. Loans still Current, Late or In Grace Period at the end of the file are excluded and counted by
  issue year in the step 0 table.
- Bureau and application features (fixed list): loan amount; log annual income; income verification status; debt to
  income ratio; employment length; home ownership; loan purpose; state; FICO (mean of the range); credit history
  length in months (issue date minus earliest credit line); open accounts; total accounts; revolving balance;
  revolving utilisation; inquiries in the last 6 months; delinquencies in the last 2 years; public records; months
  since the last delinquency (missing kept as missing).
- Grade: the platform's sub-grade (35 levels), used as the incumbent score and as a feature in the later layers.
  Interest rate and instalment are not used: they are set from the grade.
- Never used (known only after the loan was issued): total payments and every received-amount field, recoveries,
  collection fees, last payment and next payment dates, last credit pull date, last FICO range, outstanding
  principal, hardship and settlement fields, payment plan, investor-funded amount. A test fails if any of these
  enters a feature matrix.
- Job title: lower-cased, punctuation removed, missing kept as its own value.
- Description: "Borrower added on <date> >" stamps and HTML tags removed; the number of stamps is kept as a count;
  an empty text after cleaning is "no description".

## Splits

- Main window (questions 1, 2, 5): fit 2007-06 to 2012-12; validation 2013-01 to 2013-12 (early stopping only);
  test 2014-01 to 2015-12.
- Description window (questions 3, 4, 5): issue months up to M*, the last month in which at least 25% of loans in
  the sample have a description (from the step 0 counts). Months up to M* are split in time order: first 60% fit,
  next 15% validation, last 25% test.
- Interruption (question 6): loans issued after M* in the main test years.

## Features from text

| Layer | Features | How |
|---|---|---|
| J | job-title score | TF-IDF of words (minimum 20 fit loans per word) into an L2 logistic regression; out-of-fold scores on the fit sample (5 folds by issue month), full-fit scores elsewhere |
| D0 | has description; log word count; number of "added on" stamps | counts |
| D1 | sentiment | a pretrained English sentiment classifier (DistilBERT fine-tuned on SST-2), probability of positive, on the first 512 tokens; secondary: VADER compound score. Model revision pinned and recorded at download; no fine-tuning |
| D2 | description content score | TF-IDF of words and two-word phrases into an L2 logistic regression, scored as J |

## Models

- LightGBM, fixed settings: learning rate 0.05, 31 leaves, minimum 200 loans per leaf, 80% feature and row
  sampling, early stopping on validation log loss, at most 5,000 trees. Benchmark: logistic regression with
  standardised numeric features and one-hot categories (L2, C = 1). Seed 0; the primary comparisons are repeated with
  seeds 1 to 4 and the mean is reported.
- Nested layers: G (sub-grade alone, logistic); B (bureau and application); B+G; B+G+J; then in the description
  window B+G+J+D0, +D1, +D2.

## Measures and decision rule

- Primary measure: out-of-sample AUC on the test months. Also KS, log loss and calibration by decile.
- Intervals: 1,000 cluster bootstrap replications resampling states, paired across models.
- Placebo: the same layer with each text replaced by that of another loan drawn at random from the same issue month
  and sub-grade in the same split.
- **Rule for questions 2 and 3.** A layer passes if (a) its AUC gain over the previous layer has a 95% interval above
  zero and (b) its gain minus the placebo's gain has a 95% interval above zero. Applied to J (main window), D1
  (sentiment) and D2 (content). Every result is reported whether it passes or not.
- Decision (question 5): within each test year, decline the 10% of loans with the highest predicted default
  probability. Swap set: loans declined by one model and not the other. Defaults avoided per 10,000 loans: the
  difference in defaults among the declined loans, scaled. Reported for B+G+J against B+G and for each description
  layer against the previous one, with bootstrap intervals; repeated for the short-history group (credit history
  shorter than the 20th percentile of the fit sample).
- Interruption (question 6): AUC of the best description-window model and of B+G+J on loans issued after M*, where
  the description is mostly absent.
- Monitoring: population stability index of each text feature by issue year against the fit sample, 10 bins.

## Second implementation

B+G and B+G+J are refitted in H2O gradient boosting on the same splits; reported next to the LightGBM results.
The pipeline runs both locally and on AWS (S3, Athena, EMR Serverless with PySpark, SageMaker). The cleaned sample
tables and the test AUCs of B+G and B+G+J from the two runs must agree (row counts exactly, AUCs to three decimals);
any difference is reported.

## What this cannot show

- Only approved loans are observed. Text that would change who is approved cannot be evaluated on applicants the
  platform declined.
- These are one platform's borrowers, 2007 to 2015, unsecured instalment loans, not credit-card accounts.
- Writing a description was optional. A gain from the description can come from who chose to write one.
- The grade already contains whatever the platform used that is not in the file.
- No result here is evidence about any other lender's applicants or decisions.
