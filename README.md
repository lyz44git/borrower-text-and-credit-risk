# What does a borrower's own text add to a credit score?

[![tests](https://github.com/lyz44git/borrower-text-and-credit-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/lyz44git/borrower-text-and-credit-risk/actions/workflows/tests.yml)

> **Takeaway.** On 620,783 LendingClub loans, the text an applicant writes adds little to bureau data and the
> platform's grade. The job title adds nothing (test AUC −0.0004, 95% interval −0.0009 to 0.0002): the field switched
> from employer name to occupation in 2013-10, and its stability index (1.17 in 2014) flags the switch before any
> outcome is known. The content of the loan description adds 0.0024 AUC (0.0009 to 0.0045), and a placebo with
> descriptions swapped between loans of the same month and grade does not; its sentiment adds nothing beyond its
> placebo. Across all loans, no text source measurably changes how many defaults a 10% decline rule avoids, and once
> the platform stopped collecting descriptions the model built on them was no better than one without them.
> The size is of the order of published results on the same platform (0.007 to 0.012 on loans with a description,
> under random splits), and less than half of it comes from ordering applicants who wrote against each other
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
under the designs those studies used ([`scripts/08_published_designs.py`](scripts/08_published_designs.py)) and the
gain was split with the saved predictions ([`scripts/09_gain_accounting.py`](scripts/09_gain_accounting.py)). Both
are exploratory and give point estimates.

| Study | Loans | Text | Test | AUC without and with text |
|---|---|---|---|---|
| [Netzer, Lemaire and Herzenstein (2019)](https://business.columbia.edu/sites/default/files-efs/pubfiles/15033/When%20Words%20Sweat.pdf) | Prosper, 2007-04 to 2008-10; 19,446 funded loans, 35% default | written to win lenders' bids; 208 words on average | random 10-fold; baseline has credit grade and lender rate | 0.7072 to 0.7260 (+0.019); text alone 0.667 |
| [Kriebel and Stitz (2022)](https://doi.org/10.1016/j.ejor.2021.12.024) | LendingClub; the 40,229 loans whose description has at least 40 words | the same field as here | random split (20,000 / 10,000 / 10,229); baseline has FICO, bureau data and sub-grade | 0.702 to 0.709 (+0.007) with unigram TF-IDF; 0.712 with a CNN or BERT; 0.714 with all text models combined; dictionary sentiment +0.000 |
| [Sanz-Guerrero and Arroyo (2024)](https://arxiv.org/abs/2401.16458) | LendingClub; the 119,101 loans with a description, 15% default | the same field; 37 words on average, median 24 | random 5-fold; baseline of eight application fields, no grade | 0.6575 to 0.6644 (+0.0069) with a fine-tuned BERT score |
| [Stevenson, Mues and Bravo (2021)](https://arxiv.org/abs/2003.08964) | a small-business lender, 60,000 loans | written by the loan officer; about 200 words | random hold-out and two out-of-time years | combined within 0.01 of structured data alone; text alone 0.61 to 0.71 |
| [Dorfleitner et al. (2016)](https://econpapers.repec.org/RePEc:eee:jbfina:v:64:y:2016:i:c:p:169-187) | Smava and Auxmoney | description text | regressions on funded loans | text predicts funding, hardly default |

[Fitzpatrick and Mues (2021)](https://ideas.repec.org/a/eee/ejores/v294y2021i2p711-722.html) also extract topics
from peer-to-peer loan text; I could not read its tables, so no figure from it is used here. I found no published estimate above 0.01 for borrower-written text that is at once out of time,
on all loans, and over a baseline with bureau data and the platform's grade.

### The same designs on these loans

96,751 loans with a description, issued up to 2014-03 (13% default, 37 words on average, median 24). The
description score is the TF-IDF model of layer D2, added directly to each baseline.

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

### Where the gain sits

The 0.0024 is an average over pairs of one defaulted and one repaid loan. Split by who wrote a description
(saved predictions averaged over seeds, gain 0.0025):

| Pair | Share of pairs | Ranked correctly: before, with content | Contribution to the gain |
|---|---|---|---|
| Both wrote | 15.7% | 0.650, 0.657 | +0.0010 |
| Only the defaulter wrote | 23.4% | 0.588, 0.642 | +0.0125 |
| Only the repaid borrower wrote | 24.5% | 0.699, 0.655 | −0.0108 |
| Neither wrote | 36.5% | 0.640, 0.639 | −0.0002 |

Split instead by grade, pairs in the same sub-grade (5.1% of pairs) go from 0.556 to 0.565 and contribute 0.0005;
pairs in different sub-grades go from 0.649 to 0.651 and contribute 0.0021.

The platform replaced its grading model in 2012-11 (its
[Form 10-K](https://www.sec.gov/Archives/edgar/data/1409970/000119312513136975/d450565d10k.htm), "Minimum Credit
Criteria and Underwriting"), three months into the test window:

| Test months | Loans (defaults) | Grade alone | B+G | Content gain, loans with a description |
|---|---|---|---|---|
| 2012-08 to 2012-10, old grading model | 14,743 (1,985) | 0.618 | 0.644 | +0.0053 |
| 2012-12 to 2014-03, new grading model | 139,300 (17,341) | 0.645 | 0.643 | +0.0074 |

### Fit-sample size, time, and what was known at the time

Two checks on the description score alone, on loans with a description
([`scripts/10_learning_curve_backtest.py`](scripts/10_learning_curve_backtest.py), exploratory, LightGBM seeds 0
to 2, state-clustered intervals).

**Fixed test loans, different fit samples.** All fit samples are scored on the same 38,486 loans issued 2013-04
to 2014-03 (4,620 defaults). Gain of the description score over B+G:

| Fit sample | Loans | Median words | B+G without text | Gain |
|---|---|---|---|---|
| Early: issued 2007-06 to 2011-06 (the plan's fit months) | 17,218 | 50 | 0.635 | **+0.0073** (0.0034 to 0.0111) |
| Recent: the same number drawn from 2012 | 17,218 | 28 | 0.662 | **+0.0029** (0.0004 to 0.0058) |
| Everything issued to 2012-12 | 48,646 | 34 | 0.658 | **+0.0068** (0.0040 to 0.0103) |
| Random draws from everything to 2012-12, mean of three | 5,000 / 10,000 / 17,218 / 30,000 | 34 | | +0.0007 / +0.0041 / +0.0037 / +0.0051 |

**A back-test a lender could have run.** Each quarter from 2012Q3 to 2014Q1 is scored by a model fitted either on
every earlier loan, most of whose outcomes were not yet known, or only on loans issued at least 40 months earlier
(the 36-month term plus four months to charge off), whose outcomes were known. Pooled over the seven quarters
(66,412 test loans):

| Fit sample | Loans per quarter | B+G without, with text | Gain |
|---|---|---|---|
| Every earlier loan | 30,339 to 85,502 | 0.6667, 0.6737 | **+0.0070** (0.0048 to 0.0093) |
| Only loans whose outcome was known | 3,875 to 12,505 | 0.6103, 0.6173 | **+0.0070** (0.0035 to 0.0112) |

What these add:

1. **The plan's small, early fit sample did not hold the gain down.** On the same later loans it gives 0.0073, as
   much as all 48,646 loans to 2012-12 (0.0068). More text helps when it is drawn at random (about zero at 5,000,
   about 0.004 at 10,000 to 17,218, 0.005 at 30,000), but the early loans are worth more per loan.
2. **Newer text is not better text.** The 2012 sample of the same size gives the better baseline (0.662 against
   0.635) and less than half the text gain (0.0029). The early descriptions are longer (median 50 words against
   28), which fits the gain by length above; the two are not separated here.
3. **The gain survives using only what was known at the time.** Waiting for outcomes costs the model 0.056 AUC
   (0.667 against 0.610), because it is fitted on loans two to five years older, and costs the description score
   nothing (0.0070 in both designs). Quarter by quarter the gain with known outcomes runs from −0.003 to +0.018 on
   fewer than 12,505 fit loans, so one quarter says little.
4. So the random-fold advantage in the first table is about testing on the months the model was fitted on, not
   about the fit sample being small or old.

### What I take from this

1. **The size is of the order of the published ones on this platform, not a replication of any of them.** Gains
   on LendingClub loans with a description run from 0.007 to 0.012 under random splits; here the content score
   adds 0.0069 out of time in the main specification and 0.0057 when added directly to B+G. Each number answers a
   slightly different question (sample, baseline, split).
2. **TF-IDF is a competitive baseline here.** Under the eight-field, random-fold design the models here start
   lower than the published BERT study and end higher (0.6528 to 0.6663 against 0.6575 to 0.6644). Samples,
   learners and tuning differ, so this does not rank the two methods; Kriebel and Stitz, on one sample, find deep
   models about 0.003 above TF-IDF.
3. **Less than half of the gain is about ordering applicants who wrote.** Pairs in which both wrote contribute
   0.0010 of the 0.0025. The rest is the net of two large opposite moves between writers and non-writers: the
   layers before the content score put writers too low (predicted default 11.7% against 12.3% observed, and 12.8%
   for non-writers), and the content score raises them to 12.4%. That correction depends on who chooses to write,
   which was changing fast (66% of loans in the first test months, 37% afterwards). So 40% coverage does not
   scale the gain by 0.4, and the part that would carry over to a lender whose applicants all write is the
   within-writer gain.
4. **Text still orders applicants inside a grade.** Within a sub-grade the layers before the content score rank at
   0.556 and the content score adds 0.009; most pairs are across grades, where the grade already does the work.
5. **The 2012-11 grading model absorbed the bureau data, not the text.** Before it, bureau and application data add
   0.026 to the grade; after it they add nothing (0.645 against 0.643), which is why result 1 finds the grade alone
   as good as B+G. The content gain among loans with a description is no smaller afterwards (0.0074 against
   0.0053, the earlier figure on 1,304 defaults). This also bears on the one asymmetry in the first table, where
   the grade halves the out-of-time gain but not the random-fold gain: out of time, the grade in the test months
   comes from a model that did not exist in the fit months.
6. **Design, not sample size.** With the grade in the baseline the score adds 0.0098 under random folds and
   0.0057 out of time. A random fold fits on 77,401 loans with a description (about 66,000 after its validation rows
   are set aside) against 17,218 in the out-of-time fit months, but the fixed-test check above finds the early
   17,218 as good as 48,646 later ones, so the difference is testing on the months the model was fitted on.
7. **Length is a candidate explanation for the Prosper result, not an established one.** Descriptions under ten
   words (28% of the test loans that have one) add nothing and those of 25 to 99 words add more than 0.01, but the
   gain is not monotone, the 0.024 at 100 words or more rests on 791 loans, and who writes at length is not random.
   The median length here fell from 55 words in 2010 to 18 in 2013.

Still open: whether a transformer fine-tuned on these descriptions adds more than TF-IDF out of time; whether
length or who writes at length drives the gain; and money measures at the cut-off instead of counts of defaults.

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
python3 scripts/09_gain_accounting.py      # exploratory: where the content gain sits
python3 scripts/10_learning_curve_backtest.py   # exploratory: fit-sample size, time, known outcomes
python3 -m pytest -q tests
```

Python 3.13, LightGBM 4.7.0, scikit-learn 1.6.1, pandas 2.2.3, transformers 5.10.2 with PyTorch 2.12.0 (MPS),
h2o 3.46.0.9 with Java 17, PySpark 4.3.0. A run of scripts 03 to 06 takes about ten minutes on a laptop. Scripts 08 and 10 take about twenty minutes each.

## What this cannot show

- Only approved loans are observed. Text that would change who is approved cannot be evaluated on applicants the
  platform declined.
- These are one platform's borrowers, 2007 to 2015, unsecured instalment loans, not credit-card accounts.
- Writing a description was optional. A gain from the description can come from who chose to write one.
- The grade already contains whatever the platform used that is not in the file, which is why grade alone ranks as
  well as bureau data plus grade here.
- The plan's tests run forward across issue cohorts, not as a lender could have run them at the time: when the
  first test loans were issued, many fit and validation loans had not reached maturity. A back-test with known
  outcomes only (above) gives the same description gain, but the plan's other results were not repeated that way.
- No result here is evidence about any other lender's applicants or decisions.

## Notes

Developed with an AI-assisted coding workflow. The research questions, analysis plans and interpretation of results
were led by the author. All results are reproducible from the scripts and the public loan file referenced above.
