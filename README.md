# What does a borrower's own text add to a credit score?

[![tests](https://github.com/lyz44git/borrower-text-and-credit-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/lyz44git/borrower-text-and-credit-risk/actions/workflows/tests.yml)

> **Takeaway.** On 620,783 LendingClub loans, the text an applicant writes adds little to bureau data and the
> platform's grade. The job title adds nothing (test AUC −0.0004, 95% interval −0.0009 to 0.0002): the field switched
> from employer name to occupation in 2013-10, and its stability index (1.17 in 2014) flags the switch before any
> outcome is known. The content of the loan description adds 0.0024 AUC (0.0009 to 0.0045), and a placebo with
> descriptions swapped between loans of the same month and grade does not; its sentiment adds nothing beyond its
> placebo. Across all loans, no text source measurably changes how many defaults a 10% decline rule avoids, and once
> the platform stopped collecting descriptions the model built on them was no better than one without them.
> The size agrees with what has been published on the same file (0.0069 on loans with a description, here and in
> Sanz-Guerrero and Arroyo, 2024); larger published gains come from much longer texts and random test folds
> ([comparison](#against-published-results)).

## Question

A lender that already scores applicants on credit-bureau data is offered a new source: text the applicant writes. The
questions are the ones asked before such a source goes into a credit strategy, in a fixed order:

1. **Baseline.** How well do bureau and application data alone rank later loans by default risk, and how does the
   platform's own grade compare?
2. **Job title.** Does the job title, available in every year, add to the ranking beyond the baseline and the grade?
3. **Description.** Does the description add beyond that, and if so, is it the sentiment of the text, its content, or
   only whether the applicant wrote anything and how much?
4. **Placebo.** Does the gain disappear when each text is swapped with another applicant's from the same month and
   grade?
5. **Decision.** Declining the riskiest 10%, how many loans does the text change, and how many defaults does it avoid
   per 10,000 loans, overall and among applicants with a short credit history?
6. **Interruption.** What happens to a model that uses the description once the platform stops collecting it?

## Data

LendingClub accepted loans 2007 to 2018Q4 ("All Lending Club loan data" on Kaggle, CC0), downloaded on 2026-12-08
(SHA-256 in `data_raw/MANIFEST.sha256`). No loan data are stored in this repository; place the file as
`data_raw/accepted_2007_to_2018Q4.csv.gz`.

Sample: 36-month individual loans issued 2007-06 to 2015-12 that reached a final status (all have matured), 620,783
loans. Default = charged off or default. Features fixed in advance: 18 bureau and application fields (FICO, income,
debt to income, credit history length, utilisation, inquiries, delinquencies, ...), the platform's sub-grade, and the
two text fields. Interest rate and instalment are not used (they are set from the grade), and no field recorded after
issue can enter a feature matrix (`src/btcr/columns.py`, tested).

## Method

The analysis plan, [`design/analysis_plan.md`](design/analysis_plan.md), was written before the loan file was
downloaded; its SHA-256 and time are in `logs/plan_hash.txt` and every model script stops if the plan has changed.
Choices the plan left open, and the one analysis added after results were seen, are in
[`design/deviations.md`](design/deviations.md).

| Layer | Features |
|---|---|
| G | the platform's sub-grade alone (logistic regression) |
| B | bureau and application data |
| J | job-title score: TF-IDF into an L2 logistic regression, out-of-fold on the fit months (5 folds by issue month) |
| D0 | has a description; log word count; number of "added on" stamps |
| D1 | sentiment: DistilBERT fine-tuned on SST-2 (revision pinned in `reports/step2/`), VADER as a check |
| D2 | description content score: TF-IDF of words and two-word phrases, scored as J |

- **Models.** LightGBM with fixed settings and early stopping on the validation months, seeds 0 to 4 (mean reported);
  logistic regression as a benchmark; H2O gradient boosting as a second implementation.
- **Windows.** Main (questions 1, 2, 5): fit 2007-06 to 2012-12, validation 2013, test 2014-2015. Description
  (questions 3, 4, 5): issue months up to 2014-03, the last month in which at least 25% of loans have a description,
  split 60/15/25 in time order. Interruption (question 6): loans issued 2014-04 to 2015-12.
- **Intervals.** 1,000 bootstrap draws resampling states, paired across models; each draw's AUC is computed exactly
  from a state-by-state matrix of default/non-default pairs (`src/btcr/models.py`, tested against scikit-learn).
- **Placebo.** The same layer with each text swapped with that of another loan from the same issue month, sub-grade
  and split.
- **Rule.** A text layer passes if its AUC gain over the previous layer and its gain over the placebo's gain both have
  95% intervals above zero. Every result is reported either way.

## Results

Every interval below is a 95% interval from 1,000 draws of states. AUCs of LightGBM layers are the mean over seeds
0 to 4. Full numbers: `reports/main/`, `reports/description/`, `reports/occupation/`, `reports/h2o/`.

### 1. Baseline: the grade already ranks as well as the bureau data

Main window, test loans issued 2014-2015 (445,357 loans).

| Layer | Test AUC | KS | Log loss |
|---|---|---|---|
| G: sub-grade alone | 0.670 (0.667 to 0.673) | 0.253 | 0.3923 |
| B: bureau and application | 0.643 (0.638 to 0.647) | 0.208 | 0.3970 |
| B+G | 0.667 (0.662 to 0.672) | 0.246 | 0.3914 |
| B+G+J: plus job title | 0.667 (0.662 to 0.671) | 0.246 | 0.3912 |
| B+G, logistic benchmark | 0.658 (0.652 to 0.663) | | |

Bureau data alone rank later loans at 0.643. The platform's grade, set by its own model on data not all in the file,
ranks them at 0.670, and adding the bureau data to the grade does not beat the grade (−0.0033, −0.0075 to 0.0004).
Any new source therefore has to add to the grade, not to the bureau data.

### 2. Job title: nothing, because the field changed meaning

| | Gain over B+G | Gain minus placebo gain | Passes |
|---|---|---|---|
| Job title, LightGBM | −0.0004 (−0.0009 to 0.0002) | −0.0007 (−0.0013 to −0.0001) | no |
| Job title, H2O (second implementation) | −0.0009 (−0.0017 to 0.0000) | | |

![Description share and job-title field by month](figures/text_fields_by_month.png)

The stability index of the job-title score against the fit years is at most 0.17 from 2007 to 2012, then 0.41 in
2013, 1.17 in 2014 and 1.20 in 2015 (above 0.25 is the usual alarm). The cause is in the field itself: up to 2013-09
it holds the employer's name ("us army", "walmart", "bank of america"); from 2013-10 it holds the occupation
("teacher", "manager", "registered nurse"). The score was fitted on employer names and applied to occupations.

Refitted on occupations only (fit 2013-10 to 2014-09, test 2015; exploratory, chosen after this result), the job
title adds 0.0047 (0.0043 to 0.0052) over B+G, its placebo adds 0.0002 (−0.0001 to 0.0005), and the score's
stability index stays below 0.06 through 2015. Occupation carries information; employer names fitted in one era did
not transfer to occupations in the next.

### 3 and 4. Description: its content adds, its sentiment does not

Description window, test loans issued 2012-08 to 2014-03 (159,218 loans, 40% with a description). Each layer is
added to the previous one.

| Layer | Gain | Placebo gain | Gain minus placebo gain | Passes |
|---|---|---|---|---|
| J: job title | 0.0004 (−0.0008 to 0.0018) | | | |
| D0: has a description, length, stamps | 0.0006 (−0.0005 to 0.0015) | | | |
| D1: sentiment (DistilBERT SST-2) | 0.0007 (−0.0002 to 0.0019) | 0.0012 (0.0005 to 0.0018) | −0.0004 (−0.0011 to 0.0004) | no |
| D2: content (TF-IDF) | 0.0024 (0.0009 to 0.0045) | −0.0011 (−0.0019 to −0.0003) | 0.0035 (0.0019 to 0.0057) | yes |

![AUC gains of each text layer and its placebo](figures/auc_gains.png)

Among test loans that have a description, the content score adds 0.0069 (0.0045 to 0.0097). Sentiment is the case the
placebo is for: shuffling the sentiment scores between loans of the same month and grade gains as much as the real
scores do (0.0012), so the sentiment gain is not about what the applicant wrote. VADER behaves the same way (0.0016,
0.0007 to 0.0027, the size of the placebo).

### 5. Decision: no measurable change across all loans

Within each test year the 10% of loans with the highest predicted default probability are declined. Defaults avoided
are the defaults among the loans the new layer declines minus those among the loans the previous layer declines, per
10,000 loans.

| New layer against the previous one | Loans declined differently | All loans | Short credit history |
|---|---|---|---|
| Job title (employer names), main window | 6,250 each way | −1.3 (−7.4 to 4.5) | 24.7 (9.0 to 39.7) |
| Job title (occupations), exploratory | 4,493 | 4.1 (−1.3 to 10.7) | 12.4 (−0.5 to 25.3) |
| Description presence and length | 1,864 | 1.6 (−6.1 to 11.8) | 34.0 (18.1 to 55.2) |
| Description sentiment | 1,734 | −1.9 (−10.5 to 4.7) | 3.3 (−19.4 to 20.3) |
| Description content | 4,376 | 1.0 (−8.3 to 11.8) | 9.3 (−9.8 to 32.0) |

![Defaults avoided per 10,000 loans](figures/decisions.png)

The content score changes 4,376 of 159,218 decisions each way, yet the defaults among the loans it swaps in and out
are nearly equal (922 and 906). Short credit history means below the 20th percentile of the fit sample (99 months in
the main window, 89 in the description window, 124 in the occupation window). Two short-history intervals for text lie above zero, for presence and
length and for employer names, while neither passes the ranking test; with ten intervals in the table they are leads
to check on other data, not findings. For comparison, bureau data plus grade against the grade alone declines 128
fewer defaults per 10,000 short-history loans (−201 to −61).

### 6. Interruption: no gain left, and an older model

After 2014-03 almost no loan has a description (0.02% of 411,283 loans issued 2014-04 to 2015-12). On those loans
the best description-window model ranks at 0.6505 against 0.6509 for the same window's B+G+J (−0.0004, −0.0026 to
0.0018): with the text gone it falls back to the model without it. Monitoring would have shown the loss first: the
stability index of description length against the fit months is 1.51 in 2013 and 3.36 in 2014. The larger cost is the training window. Waiting
for descriptions limited it to loans issued up to 2012-07. The main-window B+G+J, fitted to 2012 and validated on
2013, ranks the same loans at 0.669 (0.664 to 0.674) against 0.651 (0.645 to 0.658).

### Second implementation

H2O gradient boosting on the main window gives B+G 0.663 and B+G+J 0.662 (LightGBM with predictions averaged over
seeds: 0.668 and 0.668), a job-title gain of −0.0009 (−0.0017 to 0.0000), and rank correlations of 0.97 with the
LightGBM scores. The conclusion on the job title does not depend on the implementation.

## Against published results

A gain of 0.0024 AUC looks small next to the best-known result on borrower text, and published studies do not agree
with each other. Before reading the number as a failure of the text or of the model, the same loans were refitted
under the designs those studies used ([`scripts/08_published_designs.py`](scripts/08_published_designs.py),
exploratory, point estimates).

| Study | Loans | Text | Test | AUC without and with text |
|---|---|---|---|---|
| [Netzer, Lemaire and Herzenstein (2019)](https://business.columbia.edu/sites/default/files-efs/pubfiles/15033/When%20Words%20Sweat.pdf) | Prosper, 2007-04 to 2008-10; 19,446 funded loans, 35% default | written to win lenders' bids; 208 words on average | random 10-fold; baseline has credit grade and lender rate | 0.7072 to 0.7260 (+0.019); text alone 0.667 |
| [Sanz-Guerrero and Arroyo (2024)](https://arxiv.org/abs/2401.16458) | LendingClub; the 119,101 loans with a description, 15% default | the same field as here; 37 words on average, median 24 | random 5-fold; baseline of eight application fields, no grade | 0.6575 to 0.6644 (+0.0069) with a fine-tuned BERT score |
| [Stevenson, Mues and Bravo (2021)](https://arxiv.org/abs/2003.08964) | a small-business lender, 60,000 loans | written by the loan officer; about 200 words | random hold-out and two out-of-time years | combined within 0.01 of structured data alone; text alone 0.61 to 0.71 |
| [Dorfleitner et al. (2016)](https://econpapers.repec.org/RePEc:eee:jbfina:v:64:y:2016:i:c:p:169-187) | Smava and Auxmoney | description text | regressions on funded loans | text predicts funding, hardly default |

[Kriebel and Stitz (2022)](https://ideas.repec.org/a/eee/ejores/v302y2022i1p309-323.html) also use LendingClub text
and report that it improves default prediction; their figures are not compared here.

**The same designs on these loans.** 96,751 loans with a description, issued up to 2014-03 (13% default, 37 words on
average, median 24). The description score is the TF-IDF model of layer D2, added directly to each baseline.

| Baseline | Out of time: without, with, gain | Random 5-fold: without, with, gain |
|---|---|---|
| Eight application fields (as Sanz-Guerrero and Arroyo) | 0.6149, 0.6233, **+0.0084** | 0.6528, 0.6663, **+0.0135** |
| B: bureau and application | 0.6204, 0.6312, **+0.0108** | 0.6714, 0.6817, **+0.0103** |
| B+G: adds the platform's sub-grade | 0.6449, 0.6506, **+0.0057** | 0.6793, 0.6890, **+0.0098** |
| Text alone | 0.577 | 0.600 |

Out of time, by how much the applicant wrote (gain over B+G on the 63,672 test loans with a description):

| Words | Loans | Gain | Text alone |
|---|---|---|---|
| under 10 | 17,531 | −0.0027 | 0.548 |
| 10 to 24 | 20,298 | +0.0028 | 0.568 |
| 25 to 49 | 16,591 | +0.0139 | 0.599 |
| 50 to 99 | 8,461 | +0.0110 | 0.600 |
| 100 or more | 791 | +0.0241 | 0.671 |

What I take from this:

1. **On this file the result is the published one.** Under the published design (random folds, eight fields) the
   baseline here is 0.653 against the published 0.658, and the TF-IDF score adds 0.0135, twice the 0.0069 of the
   fine-tuned BERT score. The small gain is a property of these descriptions, not of a weak text model.
2. **The test design is worth about 0.004.** With the grade in the baseline the same score adds 0.0098 under random
   folds and 0.0057 out of time. Random folds test on months the model was fitted on, for the text model as well as
   for the gradient boosting; every AUC level is also higher there (0.679 against 0.645 for B+G). The two designs
   also differ in size: the out-of-time fit months hold 17,218 loans with a description, a random fold fits on
   about 66,000, so part of the 0.004 is sample size and not time.
3. **The grade takes about half, out of time.** Over bureau and application data the description adds 0.0108; with
   the sub-grade in the baseline it adds 0.0057. Under random folds the grade makes little difference (0.0103 and
   0.0098), which I cannot explain yet.
4. **Length is the main difference from the Prosper result.** Descriptions under ten words (28% of the test loans
   that have one) add nothing; from 25 words the gain is above 0.01, and on the 791 loans with 100 words or more it
   is 0.024, the order of the 0.019 reported for requests of 208 words on average. The median length here fell from
   55 words in 2010 to 18 in 2013 as the platform grew. Stevenson et al. report the same dependence on length.
5. **The headline is diluted.** Only 40% of the test loans have a description, so 0.0069 on those loans is 0.0024 on
   all of them. The 0.0057 above differs from the 0.0069 of section 3 because these models are fitted on loans with
   a description only and the score is added without the earlier layers.

Still open: whether a transformer fine-tuned on these descriptions would add more than TF-IDF out of time; how much
of the gain on long descriptions is who chooses to write at length; and whether a ranking gain of this size changes
decisions for any group (section 5 finds no change across all loans).

## The same pipeline on AWS

`aws/` runs the build and the two main-window models in the cloud, to check that nothing in the result depends on
the machine it ran on:

1. the raw file and the code go to a private S3 bucket (`aws/pipeline.py setup`, `upload`);
2. a SageMaker Processing job on the Spark 3.5 container runs `aws/spark_build_sample.py`, the sample rebuilt in
   PySpark, and writes Parquet partitioned by issue year (`spark`);
3. Athena counts the loans by split on that table (`athena`, `aws/athena_table.sql`);
4. a second SageMaker Processing job (scikit-learn container, `aws/fit_processing.py` and `aws/train_entry.py`) fits
   B+G and B+G+J with seeds 0 to 4 (`train`);
5. `parity` compares row counts (must agree exactly) and test AUCs (must agree to three decimals) with the local run.

Before any cloud run, `aws/check_spark_local.py` builds the sample with the same Spark code on a laptop and compares
it with the pandas build loan by loan: all 620,783 loans and all 29 columns are identical
([`reports/aws/local_spark_check.json`](reports/aws/local_spark_check.json)). Loans are kept in loan-id order in
both builds, because LightGBM's row sampling depends on the order of rows.

`aws/train_entry.py` run locally on the same sample gives test AUCs of 0.66699 (B+G) and 0.66660 (B+G+J), equal to
those of `scripts/03_main_window.py` ([`reports/aws/train_entry_local_metrics.json`](reports/aws/train_entry_local_metrics.json)).
The cloud run (us-east-1, both jobs on ml.t3.xlarge, 454 s for the Spark job and 459 s for the fitting job
including start-up) agrees with the local run. Loan counts in every split are identical in the pandas build, in the
Spark output read by the fitting job and in Athena; the test AUCs are 0.66699 (B+G) and 0.66657 (B+G+J) against
0.66699 and 0.66660 locally, a largest difference of 0.00003 ([`reports/aws/parity.json`](reports/aws/parity.json)).

## Reproduce

`pip install -r requirements.txt` covers the sample, models, figures and tests; `requirements-extra.txt` adds
the sentiment models, H2O, PySpark and the AWS clients.

```bash
python3 scripts/00_step0_counts.py         # counts by issue month; fixes M*
python3 scripts/01_build_sample.py         # data/sample.parquet
python3 scripts/02_sentiment.py            # DistilBERT SST-2 and VADER scores
python3 scripts/03_main_window.py          # questions 1, 2, 5
python3 scripts/04_description_window.py   # questions 3, 4, 5, 6
JAVA_HOME=/opt/homebrew/opt/openjdk@17 python3 scripts/05_h2o.py
python3 scripts/06_occupation_window.py    # exploratory
python3 scripts/07_figures.py
python3 scripts/08_published_designs.py    # exploratory: the designs of published studies
python3 -m pytest -q tests
```

Python 3.13, LightGBM 4.7.0, scikit-learn 1.6.1, pandas 2.2.3, transformers 5.10.2 with PyTorch 2.12.0 (MPS),
h2o 3.46.0.9 with Java 17, PySpark 4.3.0. A run of scripts 03 to 06 takes about ten minutes on a laptop. Script 08 takes about twenty.

## What this cannot show

- Only approved loans are observed. Text that would change who is approved cannot be evaluated on applicants the
  platform declined.
- These are one platform's borrowers, 2007 to 2015, unsecured instalment loans, not credit-card accounts.
- Writing a description was optional. A gain from the description can come from who chose to write one.
- The grade already contains whatever the platform used that is not in the file, which is why grade alone ranks as
  well as bureau data plus grade here.
- No result here is evidence about any other lender's applicants or decisions.

## Notes

Developed with an AI-assisted coding workflow. The research questions, analysis plans and interpretation of results
were led by the author. All results are reproducible from the scripts and the public loan file referenced above.
