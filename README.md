# Borrower-Written Text and Consumer Default Risk: Out-of-Time Evidence from LendingClub

[![tests](https://github.com/lyz44git/borrower-text-and-credit-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/lyz44git/borrower-text-and-credit-risk/actions/workflows/tests.yml)

## Abstract

This study measures what text written by loan applicants adds to a default model that already uses credit-bureau
data and the platform's own grade. The sample is 620,783 LendingClub 36-month loans issued 2007 to 2015. The analysis
plan was fixed before the data were downloaded. Every test is out of time, intervals are clustered by state, and
each text feature is compared with a placebo in which texts are exchanged between loans of the same issue month and
grade.

The content of the loan description raises test AUC by 0.0024 (95% interval 0.0009 to 0.0045) across all loans and
by 0.0069 (0.0045 to 0.0097) among loans that have a description; the placebo shows no gain. The sentiment of the
description does not exceed its placebo. The job title adds nothing (−0.0004, −0.0009 to 0.0002) because the field
changed from employer name to occupation in 2013-10, a change its population stability index (1.17 in 2014) signals
before any outcome is observed. At a 10% decline rate no text source measurably changes the number of defaults
avoided, and once the platform stopped collecting descriptions in 2014 the model built on them performs no better
than a model without them.

Among applicants who wrote, the gain is of the order reported for the same platform under random splits (0.004 to
0.012; Kriebel and Stitz, 2022; Sanz-Guerrero and Arroyo, 2024) and well below the 0.019 reported for Prosper
(Netzer, Lemaire and Herzenstein, 2019). Re-estimation under the published designs, an exact decomposition of the
gain, and a back-test restricted to outcomes known at the scoring date attribute the differences to sample
restriction, evaluation design and selection into writing, not to the text model.

## 1. Motivation and related work

Text supplied by the applicant is a low-cost candidate source for credit scoring, and the evidence on its value is
mixed. In peer-to-peer markets, lenders infer creditworthiness from information beyond the credit score (Iyer et
al., 2016), and the narratives borrowers write relate to funding and to subsequent loan performance (Herzenstein,
Sonenshein and Dholakia, 2011; Gao, Lin and Sias, 2023). Netzer, Lemaire and Herzenstein (2019) report that
text-mined features raise the AUC of a default model on Prosper loans from 0.707 to 0.726. On LendingClub, Kriebel
and Stitz (2022) report gains of 0.004 to 0.012, depending on the text model, over structured data and the
platform's credit score, and Sanz-Guerrero and Arroyo (2024) report 0.007 from a fine-tuned BERT score. Other studies find less: Dorfleitner et
al. (2016) find that description text predicts funding but hardly predicts default on two European platforms, and
Stevenson, Mues and Bravo (2021) find that loan-officer text is predictive alone but adds little to structured data.

Four features of the published designs limit what these estimates imply for a lender deciding whether to adopt the
source:

1. **Random splits.** Test loans come from the same issue months as the loans used for fitting. A lender scores
   applicants who arrive after the model is fitted.
2. **Conditioning on text.** Samples are restricted to loans with a description, in one case to descriptions of at
   least 40 words. A lender scores every applicant, and writing was optional.
3. **Baseline.** Some baselines omit the platform's grade, which summarises information outside the public file.
4. **Selection.** A gain may reflect who chooses to write, not what is written. The designs above include no
   placebo that holds the presence of text fixed.

This study addresses each point on one data set: all tests are out of time, the headline estimate covers all loans,
the baseline includes the grade, and a within-month, within-grade placebo isolates the applicant's own words.
Section 6 then re-estimates the description gain under the published designs to reconcile the estimates.

## 2. Research questions

The questions follow the order in which a new source is assessed before it enters a credit strategy:

1. **Baseline.** How well do bureau and application data rank later loans by default risk, and how does the
   platform's grade compare?
2. **Job title.** Does the job title, available in every year, add to the baseline and the grade?
3. **Description.** Does the description add beyond that, and is the gain due to its sentiment, its content, or
   only to whether and how much the applicant wrote?
4. **Placebo.** Does the gain disappear when each text is exchanged with another applicant's from the same month
   and grade?
5. **Decision.** At a 10% decline rate, how many decisions does the text change and how many defaults does it
   avoid per 10,000 loans, overall and among applicants with a short credit history?
6. **Interruption.** What happens to a model that uses the description once the platform stops collecting it?

## 3. Data

LendingClub accepted loans, 2007 to 2018Q4 ("All Lending Club loan data" on Kaggle, CC0), downloaded on 2026-12-08
(SHA-256 in `data_raw/MANIFEST.sha256`). No loan data are stored in this repository; the file is expected at
`data_raw/accepted_2007_to_2018Q4.csv.gz`.

The sample is the 620,783 individual 36-month loans issued 2007-06 to 2015-12, all of which have reached a final
status. Default is defined as charged off or in default. The feature set was fixed in advance: 18 bureau and
application fields (FICO, income, debt-to-income ratio, length of credit history, utilisation, inquiries,
delinquencies and others), the platform's sub-grade, and two text fields (job title and loan description). Interest
rate and instalment are excluded because they are set from the grade. No field recorded after issue can enter a
feature matrix (`src/btcr/columns.py`, enforced by a test).

## 4. Empirical design

**Pre-specification.** The analysis plan ([`design/analysis_plan.md`](design/analysis_plan.md)) was written before
the loan file was downloaded. Its SHA-256 and timestamp are in `logs/plan_hash.txt`, and every model script stops if
the plan has changed. Choices the plan left open and analyses added after results were seen are recorded in
[`design/deviations.md`](design/deviations.md); the latter are labelled exploratory throughout.

**Feature layers.** Each layer is added to the previous one.

| Layer | Features |
|---|---|
| G | the platform's sub-grade alone (logistic regression) |
| B | bureau and application data |
| J | job-title score: TF-IDF into an L2 logistic regression, out-of-fold on the fit months (5 folds by issue month) |
| D0 | description present; log word count; number of "added on" stamps |
| D1 | sentiment: DistilBERT fine-tuned on SST-2 (Sanh et al., 2019; revision pinned in `reports/step2/`), with VADER (Hutto and Gilbert, 2014) as a check |
| D2 | description content score: TF-IDF of words and two-word phrases, scored as J |

**Estimation.** LightGBM (Ke et al., 2017) with fixed settings and early stopping on the validation months, seeds
0 to 4, mean reported. A logistic regression serves as a benchmark and H2O gradient boosting as a second
implementation.

**Windows.** Main window (questions 1, 2, 5): fit 2007-06 to 2012-12, validation 2013, test 2014 to 2015.
Description window (questions 3, 4, 5): issue months up to 2014-03, the last month in which at least 25% of loans
have a description, split 60/15/25 in time order. Interruption (question 6): loans issued 2014-04 to 2015-12.

**Inference.** 1,000 bootstrap draws that resample states, paired across models. The AUC of each draw is computed
exactly from a state-by-state matrix of default and non-default pairs (`src/btcr/models.py`, tested against
scikit-learn). All intervals below are 95% intervals from these draws.

**Placebo.** The same layer, with each text exchanged with that of another loan from the same issue month,
sub-grade and split. The placebo keeps the presence of a text and its distribution by month and grade, and removes
only the link between a text and the applicant who wrote it.

**Decision rule.** A text layer passes if both its AUC gain over the previous layer and its gain net of the
placebo's gain have intervals above zero. All results are reported whether or not the layer passes.

## 5. Results

Full numbers are in `reports/main/`, `reports/description/`, `reports/occupation/` and `reports/h2o/`.

### 5.1 Baseline: the grade ranks as well as bureau data and grade combined

Main window, test loans issued 2014 to 2015 (445,357 loans).

| Layer | Test AUC | KS | Log loss |
|---|---|---|---|
| G: sub-grade alone | 0.670 (0.667 to 0.673) | 0.253 | 0.3923 |
| B: bureau and application | 0.643 (0.638 to 0.647) | 0.208 | 0.3970 |
| B+G | 0.667 (0.662 to 0.672) | 0.246 | 0.3914 |
| B+G+J: plus job title | 0.667 (0.662 to 0.671) | 0.246 | 0.3912 |
| B+G, logistic benchmark | 0.658 (0.652 to 0.663) | | |

Bureau and application data alone give 0.643. The grade, produced by the platform's own model from data that are
not all in the public file, gives 0.670, and adding bureau data to the grade does not improve on it (−0.0033,
−0.0075 to 0.0004). The relevant benchmark for a new source is therefore the grade, not the bureau data.
Section 6.4 shows that this holds for loans graded after 2012-11 and not for those graded before.

<a name="2-job-title-nothing-because-the-field-changed-meaning"></a>
### 5.2 Job title: no gain, because the field changed meaning

| | Gain over B+G | Gain net of placebo | Passes |
|---|---|---|---|
| Job title, LightGBM | −0.0004 (−0.0009 to 0.0002) | −0.0007 (−0.0013 to −0.0001) | no |
| Job title, H2O (second implementation) | −0.0009 (−0.0017 to 0.0000) | | |

![Description share and job-title field by month](figures/text_fields_by_month.png)

The population stability index of the job-title score, measured against the fit years, is at most 0.17 from 2007
to 2012 and then 0.41 in 2013, 1.17 in 2014 and 1.20 in 2015; 0.25 is the conventional alarm level (Siddiqi, 2006).
The cause lies in the field itself. Up to 2013-09 it records the employer's name ("us army", "walmart", "bank of
america"); from 2013-10 it records the occupation ("teacher", "manager", "registered nurse"). A score fitted on
employer names was applied to occupations.

In an exploratory re-fit on occupations only (fit 2013-10 to 2014-09, test 2015, chosen after this result), the
job title adds 0.0047 (0.0043 to 0.0052) over B+G, its placebo adds 0.0002 (−0.0001 to 0.0005), and the stability
index of the score stays below 0.06 through 2015. Occupation is informative; a model of employer names did not
transfer to it.

<a name="3-and-4-description-its-content-adds-its-sentiment-does-not"></a>
### 5.3 Description: content adds, sentiment does not

Description window, test loans issued 2012-08 to 2014-03 (159,218 loans, 40% with a description).

| Layer | Gain | Placebo gain | Gain net of placebo | Passes |
|---|---|---|---|---|
| J: job title | 0.0004 (−0.0008 to 0.0018) | | | |
| D0: presence, length, stamps | 0.0006 (−0.0005 to 0.0015) | | | |
| D1: sentiment (DistilBERT SST-2) | 0.0007 (−0.0002 to 0.0019) | 0.0012 (0.0005 to 0.0018) | −0.0004 (−0.0011 to 0.0004) | no |
| D2: content (TF-IDF) | 0.0024 (0.0009 to 0.0045) | −0.0011 (−0.0019 to −0.0003) | 0.0035 (0.0019 to 0.0057) | yes |

![AUC gains of each text layer and its placebo](figures/auc_gains.png)

Among test loans with a description, the content score adds 0.0069 (0.0045 to 0.0097). Sentiment illustrates the
purpose of the placebo: sentiment scores exchanged between loans of the same month and grade produce as large a
gain (0.0012) as the applicant's own scores, so the apparent gain does not come from what the applicant wrote.
VADER gives the same result (0.0016, 0.0007 to 0.0027, the size of the placebo gain).

### 5.4 Decision impact at a 10% decline rate

Within each test year, the 10% of loans with the highest predicted default probability are declined. Defaults
avoided are the defaults among loans declined under the new layer minus those among loans declined under the
previous layer, per 10,000 loans.

| New layer against the previous one | Loans declined differently | All loans | Short credit history |
|---|---|---|---|
| Job title (employer names), main window | 6,250 each way | −1.3 (−7.4 to 4.5) | 24.7 (9.0 to 39.7) |
| Job title (occupations), exploratory | 4,493 | 4.1 (−1.3 to 10.7) | 12.4 (−0.5 to 25.3) |
| Description presence and length | 1,864 | 1.6 (−6.1 to 11.8) | 34.0 (18.1 to 55.2) |
| Description sentiment | 1,734 | −1.9 (−10.5 to 4.7) | 3.3 (−19.4 to 20.3) |
| Description content | 4,376 | 1.0 (−8.3 to 11.8) | 9.3 (−9.8 to 32.0) |

![Defaults avoided per 10,000 loans](figures/decisions.png)

The content score changes 4,376 of 159,218 decisions in each direction, but the loans it moves into and out of the
declined set contain nearly the same number of defaults (922 and 906). Short credit history is defined as below
the 20th percentile of the fit sample (99 months in the main window, 89 in the description window, 124 in the
occupation window). Two short-history intervals lie above zero, for description presence and length and for
employer names. Neither layer passes the ranking test, and the table contains ten intervals, so these are treated
as hypotheses for other data. For scale, adding bureau data to the grade avoids 128 fewer defaults per 10,000
short-history loans than the grade alone (−201 to −61).

### 5.5 Interruption of the source

After 2014-03 almost no loan has a description (0.02% of the 411,283 loans issued 2014-04 to 2015-12). On these
loans the best description-window model gives 0.6505 against 0.6509 for the same window's B+G+J (−0.0004, −0.0026
to 0.0018): without the text it reverts to the model without it. The stability index of description length
against the fit months, 1.51 in 2013 and 3.36 in 2014, signals the loss in advance. The larger cost is the fitting
window. Dependence on descriptions confines it to loans issued up to 2012-07, whereas the main-window B+G+J, fitted
to 2012 and validated on 2013, ranks the same loans at 0.669 (0.664 to 0.674) against 0.651 (0.645 to 0.658).

### 5.6 Second implementation

H2O gradient boosting on the main window gives 0.663 for B+G and 0.662 for B+G+J (LightGBM with predictions
averaged over seeds: 0.668 and 0.668), a job-title gain of −0.0009 (−0.0017 to 0.0000), and rank correlations of
0.97 with the LightGBM scores. The job-title result does not depend on the implementation.

<a name="against-published-results"></a>
## 6. Relation to published estimates

The analyses in this section were added after the results above and are exploratory
([`design/deviations.md`](design/deviations.md)). Sections 6.2 to 6.4 report point estimates; Section 6.5 reports
state-clustered intervals.

### 6.1 Published estimates

| Study | Loans | Text | Evaluation and baseline | AUC without and with text |
|---|---|---|---|---|
| Netzer, Lemaire and Herzenstein (2019) | Prosper, 2007-04 to 2008-10; 19,446 funded loans, 35% default | written to attract lenders' bids; 208 words on average | random 10-fold; baseline includes credit grade and lender rate | 0.7072 to 0.7260 (+0.019); text alone 0.667 |
| Kriebel and Stitz (2022) | LendingClub; 40,229 loans with a description of at least 40 words | the field studied here | random split (20,000 / 10,000 / 10,229); baseline of structured data and the platform's credit score | 0.702 to 0.709 (+0.007) with unigram TF-IDF; 0.712 with a CNN or BERT; 0.714 with all deep models combined; text alone 0.57 to 0.62; dictionary sentiment +0.000 |
| Sanz-Guerrero and Arroyo (2024) | LendingClub; 119,101 loans with a description, 15% default | the field studied here; 37 words on average, median 24 | random 5-fold; baseline of eight application fields, no grade | 0.6575 to 0.6644 (+0.0069) with a fine-tuned BERT score; text alone 0.571 |
| Stevenson, Mues and Bravo (2021) | a small-business lender, 60,000 loans | written by the loan officer; about 200 words | random hold-out and two out-of-time years | combined within 0.01 of structured data alone; text alone 0.61 to 0.71 |
| Dorfleitner et al. (2016) | Smava and Auxmoney | description text | regressions on funded loans | text predicts funding, hardly default |

Fitzpatrick and Mues (2021) include topic-model features of loan text in a comparison of profit-scoring models
for peer-to-peer loans; the study is not tabulated because its text-specific results could not be verified. No
published estimate above 0.01 was found for borrower-written text that is simultaneously out of time, computed on
all loans, and incremental to bureau data and the platform's grade.

### 6.2 Re-estimation under the published designs

The 96,751 loans with a description issued up to 2014-03 (13% default; 37 words on average, median 24) are scored
out of time and under random stratified 5-fold cross-validation, with the D2 content score added directly to each
of three baselines ([`scripts/08_published_designs.py`](scripts/08_published_designs.py)).

| Baseline | Out of time: without, with, gain | Random 5-fold: without, with, gain |
|---|---|---|
| Eight application fields (as Sanz-Guerrero and Arroyo) | 0.6149, 0.6233, **+0.0084** | 0.6528, 0.6663, **+0.0135** |
| B: bureau and application | 0.6204, 0.6312, **+0.0108** | 0.6714, 0.6817, **+0.0103** |
| B+G: adds the platform's sub-grade | 0.6449, 0.6506, **+0.0057** | 0.6793, 0.6890, **+0.0098** |
| Text alone | 0.577 | 0.600 |

Evaluated as in the published LendingClub studies (random folds, loans with a description), the content score
gains 0.010 to 0.014, at the upper end of the published range or above it. Evaluated out of time over a baseline that includes the
grade, the same score gains 0.0057.

Out-of-time gain over B+G by description length (63,672 test loans with a description):

| Words | Loans | Gain | Text alone |
|---|---|---|---|
| under 10 | 17,531 | −0.0027 | 0.548 |
| 10 to 24 | 20,298 | +0.0028 | 0.568 |
| 25 to 49 | 16,591 | +0.0139 | 0.599 |
| 50 to 99 | 8,461 | +0.0110 | 0.600 |
| 100 or more | 791 | +0.0241 | 0.671 |

### 6.3 Decomposition of the gain

AUC is the share of default and non-default pairs ranked correctly, so the gain decomposes exactly over types of
pair ([`scripts/09_gain_accounting.py`](scripts/09_gain_accounting.py); predictions averaged over seeds, total
gain 0.0025).

| Pair | Share of pairs | Ranked correctly: before, with content | Contribution to the gain |
|---|---|---|---|
| Both wrote a description | 15.7% | 0.650, 0.657 | +0.0010 |
| Only the defaulter wrote | 23.4% | 0.588, 0.642 | +0.0125 |
| Only the non-defaulter wrote | 24.5% | 0.699, 0.655 | −0.0108 |
| Neither wrote | 36.5% | 0.640, 0.639 | −0.0002 |

Pairs within the same sub-grade (5.1% of pairs) move from 0.556 to 0.565 and contribute 0.0005; pairs across
sub-grades move from 0.649 to 0.651 and contribute 0.0021.

Within pairs in which both applicants wrote, the share ranked correctly rises by 0.0066, in line with the 0.0069
of Section 5.3; because such pairs are 15.7% of all pairs, this within-writer component contributes 0.0010, less
than half of the total. The remainder is the net of two large
offsetting terms between writers and non-writers, which arise from a shift in predicted levels: the content layer
raises the mean predicted default of writers from 11.7% to 12.4% (observed 12.3%) and lowers that of non-writers
from 12.8% to 12.4% (observed 12.8%).

### 6.4 Change of grading model in 2012-11

LendingClub replaced its grading model in 2012-11 (LendingClub Corporation, 2013), three months into the
description-window test period.

| Test months | Loans (defaults) | Grade alone | B+G | Content gain, loans with a description |
|---|---|---|---|---|
| 2012-08 to 2012-10, previous grading model | 14,743 (1,985) | 0.618 | 0.644 | +0.0053 |
| 2012-12 to 2014-03, new grading model | 139,300 (17,341) | 0.645 | 0.643 | +0.0074 |

### 6.5 Fit-sample size, recency and label availability

Two further checks apply to the content score on loans with a description
([`scripts/10_learning_curve_backtest.py`](scripts/10_learning_curve_backtest.py); LightGBM seeds 0 to 2).

**Fixed test set, varying fit sample.** Every fit sample is scored on the same 38,486 loans issued 2013-04 to
2014-03 (4,620 defaults).

| Fit sample | Loans | Median words | B+G without text | Gain over B+G |
|---|---|---|---|---|
| Early: issued 2007-06 to 2011-06 (the pre-specified fit months) | 17,218 | 50 | 0.635 | **+0.0073** (0.0034 to 0.0111) |
| Recent: the same number drawn from 2012 | 17,218 | 28 | 0.662 | **+0.0029** (0.0004 to 0.0058) |
| All loans issued to 2012-12 | 48,646 | 34 | 0.658 | **+0.0068** (0.0040 to 0.0103) |
| Random draws from all loans to 2012-12, mean of three | 5,000 / 10,000 / 17,218 / 30,000 | 34 | | +0.0007 / +0.0041 / +0.0037 / +0.0051 |

**Back-test with outcomes known at the scoring date.** Each quarter from 2012Q3 to 2014Q1 is scored by a model
fitted either on every earlier loan, most of whose outcomes were not yet observed, or only on loans issued at
least 40 months earlier (the 36-month term plus four months to charge-off), whose outcomes were observed.
Predictions are pooled over the seven quarters (66,412 test loans).

| Fit sample | Fit loans per quarter | B+G without, with text | Gain |
|---|---|---|---|
| Every earlier loan | 30,339 to 85,502 | 0.6667, 0.6737 | **+0.0070** (0.0048 to 0.0093) |
| Only loans with an observed outcome | 3,875 to 12,505 | 0.6103, 0.6173 | **+0.0070** (0.0035 to 0.0112) |

Restricting the fit sample to observed outcomes lowers the baseline AUC by 0.056, because the model is fitted on
loans two to five years older, and leaves the description gain unchanged. By quarter, the gain under observed
outcomes ranges from −0.003 to +0.018 on at most 12,505 fit loans; only the pooled estimate is informative.

## 7. Discussion

**Magnitude.** Conditional on a description, the out-of-time gain of 0.0069 lies within the range published for
LendingClub (0.004 to 0.012 across text models in Kriebel and Stitz, 2022, with 0.007 for unigram TF-IDF; 0.0069
in Sanz-Guerrero and Arroyo, 2024).
The agreement is one of order, not a replication: those estimates come from random splits, and Section 6.2 shows
that the content score used here gains 0.010 to 0.014 under random folds on these loans. The pipeline therefore
recovers the published magnitudes under the published design, and out-of-time evaluation with the grade in the
baseline reduces the gain to roughly 0.006 to 0.007. The unconditional estimate of 0.0024 has no published
counterpart, since both LendingClub studies condition on a description.

**Evaluation design.** With the grade in the baseline, the gain is 0.0098 under random folds and 0.0057 out of
time. A random fold is fitted on 77,401 loans with a description (about 66,000 after its validation rows are set
aside) against 17,218 in the pre-specified fit months, so sample size is an obvious candidate explanation.
Section 6.5 does not support it: on a fixed later test set, the early 17,218 loans yield as large a gain as all
48,646 loans to 2012-12. The difference is therefore consistent with temporal overlap between fit and test loans
under random folds (shared vocabulary, applicant mix and grading regime), not with the size of the fit sample.
Label availability is not the explanation either: the pooled back-test gain is 0.0070 whether or not the fit
sample is limited to outcomes observed at the scoring date.

**Selection into writing.** Published estimates condition on writing and so correspond to the within-writer
component of Section 6.3. The unconditional gain also contains a between-group component, which depends on who
chooses to write. That choice was not stable. In the fit months, applicants who wrote defaulted more often than
those who did not (13.4% against 10.7%); in the test months, slightly less often (12.3% against 12.8%), and the
share of loans with a description fell from 66% in the first three test months to 37% afterwards. The
unconditional gain is therefore not the within-writer gain scaled by coverage, and only the within-writer
component could be expected to carry over to a setting in which every applicant writes. This is in line with the
view of narratives as strategic (Herzenstein, Sonenshein and Dholakia, 2011) and with the finding that description
text relates to funding more than to default (Dorfleitner et al., 2016).

**The platform grade.** Before 2012-11, bureau and application data add 0.026 to the grade; afterwards they add
nothing (0.645 against 0.643). The finding of Section 5.1 that the grade alone matches B+G is thus a property of
the grading model introduced in 2012-11, not of the grade in general. The description gain among writers is no
smaller under the new model (0.0074 against 0.0053, the latter on 1,304 defaults), which indicates that the new
grade absorbed the bureau information but not the text. The change also explains part of the asymmetry in
Section 6.2, where the grade halves the out-of-time gain but barely affects the random-fold gain: out of time, the
grade in the test months comes from a model that did not exist in the fit months. Studies that pool 2007 to 2014
loans and treat the grade as a single baseline variable combine two grading regimes.

**Text model.** Under the design of Sanz-Guerrero and Arroyo (2024), the TF-IDF score moves the AUC from 0.6528 to
0.6663, against 0.6575 to 0.6644 for their fine-tuned BERT score. Samples, learners and tuning differ, so this
comparison does not rank the two methods; it shows that TF-IDF is a competitive baseline on this field. The
within-sample comparison of Kriebel and Stitz (2022) puts the best single deep models 0.003 above unigram TF-IDF
and the combination of all deep models 0.005 above it. On that evidence, a transformer would be expected to add a
few thousandths at most, and whether it does so out of time is untested here.

**Sentiment.** Sentiment fails the placebo test under both DistilBERT and VADER. Kriebel and Stitz (2022) likewise
report a gain of 0.000 from dictionary sentiment over their full baseline, although Gao, Lin and Sias (2023) find
tone related to loan outcomes in regression analysis. In-sample association and out-of-sample incremental ranking
are different criteria. Both sentiment models used here were built for other text (film reviews, social media),
so the result applies to general-purpose sentiment scores, not to every measure of tone.

**Description length.** Text-alone AUC is 0.667 on Prosper (Netzer, Lemaire and Herzenstein, 2019) against 0.57 to
0.62 on LendingClub (Section 6.1) and 0.577 here, so the text itself carries less signal on this platform whatever
the design. Prosper listings of 2007 to 2008 averaged 208 words and were written to persuade lenders who set the
rate; the descriptions here average 37 words, and their median fell from 55 words in 2010 to 18 in 2013. Length is
a plausible source of the difference. Descriptions under ten words (28% of test loans with a description) add
nothing, those of 25 to 99 words add more than 0.01, and in Section 6.5 the early, longer descriptions produce
0.0073 against 0.0029 for an equal number of recent ones (the two intervals overlap). The evidence is not
conclusive: the gain is not monotone in length, the 0.024 at 100 words or more rests on 791 loans, length and issue date are not separated,
and applicants who write at length are self-selected.

**Implications for use.**

- The description gain is real in the sense of the placebo test and survives a back-test with observed outcomes,
  but it is small (about 0.007 among writers), it does not change decisions measurably at a 10% decline rate, and
  part of the unconditional gain depends on an unstable selection into writing.
- An optional free-text field is not a dependable input. Coverage fell throughout the test period and the field
  was withdrawn in 2014; a model that waits for it is confined to an older fitting window, at a cost (0.018 AUC
  in Section 5.5) larger than the gain.
- Text fields require monitoring of the field itself. The stability index identified the change in the job-title
  field without outcome data, and the occupation re-fit suggests the field is informative once its meaning is
  stable.
- General-purpose sentiment scores add nothing here and should not be adopted on the strength of in-sample
  associations.

**Open questions.** Whether a transformer fine-tuned on these descriptions outperforms TF-IDF out of time; whether
description length or selection into long descriptions drives the gain; and the value of the gain in monetary
terms at the cut-off, as opposed to counts of defaults.

## 8. Limitations

- Only approved loans are observed. Text that would change approval decisions cannot be evaluated on applicants the
  platform declined.
- The sample is one platform's borrowers, 2007 to 2015, with unsecured instalment loans; it contains no
  credit-card accounts.
- Writing a description was optional. Section 6.3 separates within-writer from between-group gains but does not
  identify a causal effect of the text.
- The grade contains whatever the platform used that is not in the public file, and its construction changed in
  2012-11 (Section 6.4).
- The pre-specified tests run forward across issue cohorts and include fit loans whose outcomes were not yet
  observed when the test loans were issued. The back-test with observed outcomes (Section 6.5) reproduces the
  description gain; the other pre-specified results were not repeated under that restriction.
- Sections 6.2 to 6.4 are exploratory and report point estimates without intervals.
- The results are not evidence about any other lender's applicants or decisions.

## 9. Replication

### The same pipeline on AWS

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

### Local reproduction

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

## References

- Dorfleitner, G., Priberny, C., Schuster, S., Stoiber, J., Weber, M., de Castro, I., and Kammler, J. (2016).
  Description-text related soft information in peer-to-peer lending: Evidence from two leading European platforms.
  *Journal of Banking & Finance*, 64, 169–187. [RePEc](https://econpapers.repec.org/RePEc:eee:jbfina:v:64:y:2016:i:c:p:169-187)
- Fitzpatrick, T., and Mues, C. (2021). How can lenders prosper? Comparing machine learning approaches to identify
  profitable peer-to-peer loan investments. *European Journal of Operational Research*, 294(2), 711–722.
  [doi:10.1016/j.ejor.2021.01.047](https://doi.org/10.1016/j.ejor.2021.01.047)
- Gao, Q., Lin, M., and Sias, R. W. (2023). Words matter: The role of readability, tone, and deception cues in
  online credit markets. *Journal of Financial and Quantitative Analysis*, 58(1), 1–28.
- Herzenstein, M., Sonenshein, S., and Dholakia, U. M. (2011). Tell me a good story and I may lend you money: The
  role of narratives in peer-to-peer lending decisions. *Journal of Marketing Research*, 48(SPL), S138–S149.
  [doi:10.1509/jmkr.48.SPL.S138](https://doi.org/10.1509/jmkr.48.SPL.S138)
- Hutto, C. J., and Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social
  media text. *Proceedings of the International AAAI Conference on Web and Social Media*, 8(1), 216–225.
- Iyer, R., Khwaja, A. I., Luttmer, E. F. P., and Shue, K. (2016). Screening peers softly: Inferring the quality of
  small borrowers. *Management Science*, 62(6), 1554–1577.
  [doi:10.1287/mnsc.2015.2181](https://doi.org/10.1287/mnsc.2015.2181)
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T.-Y. (2017). LightGBM: A highly
  efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.
- Kriebel, J., and Stitz, L. (2022). Credit default prediction from user-generated text in peer-to-peer lending
  using deep learning. *European Journal of Operational Research*, 302(1), 309–323.
  [doi:10.1016/j.ejor.2021.12.024](https://doi.org/10.1016/j.ejor.2021.12.024)
- LendingClub Corporation (2013). Transition report on Form 10-K for the period ended 31 December 2012, Item 1,
  "Minimum Credit Criteria and Underwriting".
  [SEC EDGAR](https://www.sec.gov/Archives/edgar/data/1409970/000119312513136975/d450565d10k.htm)
- Netzer, O., Lemaire, A., and Herzenstein, M. (2019). When words sweat: Identifying signals for loan default in the
  text of loan applications. *Journal of Marketing Research*, 56(6), 960–980.
  [Author copy](https://business.columbia.edu/sites/default/files-efs/pubfiles/15033/When%20Words%20Sweat.pdf)
- Sanh, V., Debut, L., Chaumond, J., and Wolf, T. (2019). DistilBERT, a distilled version of BERT: Smaller, faster,
  cheaper and lighter. [arXiv:1910.01108](https://arxiv.org/abs/1910.01108)
- Sanz-Guerrero, M., and Arroyo, J. (2024). Credit risk meets large language models: Building a risk indicator from
  loan descriptions in P2P lending. [arXiv:2401.16458](https://arxiv.org/abs/2401.16458)
- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley.
- Stevenson, M., Mues, C., and Bravo, C. (2021). The value of text for small business default prediction: A deep
  learning approach. *European Journal of Operational Research*, 295(2).
  [doi:10.1016/j.ejor.2021.03.008](https://doi.org/10.1016/j.ejor.2021.03.008)

## Notes

Developed with an AI-assisted coding workflow. The research questions, analysis plans and interpretation of results
were led by the author. All results are reproducible from the scripts and the public loan file referenced above.
