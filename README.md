# Predicting Credit Card Default

A risk model that estimates how likely each credit card client is to miss next month's payment, and how a bank could use those estimates to decide which accounts to review.

## Summary

- **Question.** Which card clients are most likely to miss their next payment, and what should a bank do with that information?
- **Data.** 29,965 credit card clients of a Taiwanese bank, observed in 2005, with six months of payment history each.
- **Result.** The model's probabilities match the actual default rates well. It also ranks clients by risk reasonably well: an AUC of 0.77 means that, for a randomly chosen defaulter and a randomly chosen non-defaulter, the model gives the defaulter the higher risk score about 77% of the time (0.5 would be guessing, 1.0 would be perfect).
- **Recommendation.** A simpler model, logistic regression, performs as well as a more complex one, and its results can be explained to a client. It is recommended.
- **What this does not show.** Whether the model works on today's customers, and whether acting on its predictions would actually reduce losses. See the limitations below.

## Limitations

**Read this section before drawing conclusions from the results.**

1. **Old data, one period, one bank.** The data come from one bank in 2005, during a Taiwanese credit card debt crisis. About 22% of clients defaulted, which is far higher than most card portfolios. The model may not carry over to other countries, other years or other lenders.

2. **Important information is missing.** Real lenders also use:
   - income and employment,
   - debt-to-income ratio and other debts,
   - housing situation,
   - credit history from credit bureaus, which shows debts held with other lenders.

   Bureau data is usually among the strongest predictors. The model here has none of these, so its ranking quality (AUC 0.77) should be read as a lower bound for this data, not as a benchmark for a real lender.

3. **The definition of default is unknown.** The dataset says only "default payment next month" and does not state how many days late counts as default. The model predicts a **one-month** probability. Banks usually estimate a **12-month** probability for risk reporting, so the monthly figures here should not be read as annual rates.

4. **The financial results rely on assumptions.** The profit figures assume that a missed default costs 8 times the profit from one repaid account. This ratio is illustrative and does not come from the bank's data. The model also assumes that a defaulted account loses its full balance. In reality, part of the debt is recovered, and the size of each account varies. The sensitivity table below shows how the conclusions change with the assumed ratio.

5. **The model cannot show the effect of acting.** Reviewing or reducing a flagged account may itself make the client less likely to default. The model predicts who is risky, not what would happen if the bank intervened. The profit calculation ignores this effect, so the savings it shows may be too high or too low.

6. **Some data is undocumented or inconsistent.**
   - Repayment codes −2 and 0 are not described in the documentation. We interpret them as "no consumption" and "revolving credit", based on the bill and payment patterns.
   - Code 1 (one month late) appears for 3,667 clients in September, but only 28 in August and 4 in July. Its meaning may have changed in the bank's records.
   - Some education and marital status codes are not documented. These are merged into "others", which covers only 1.2% and 0.2% of clients.
   - 1,930 clients have a negative bill in at least one month, probably a credit balance.
   - The original paper reports 25,000 clients, but the file contains 30,000. 35 duplicate rows were removed.

7. **The credit limit reflects earlier bank decisions.** The bank set each limit using its own scoring at the time. The limit therefore partly reflects past bank decisions and cannot be read as a cause of default.

8. **Small groups give unreliable results.** One education group has only 468 clients, and some repayment codes are rare. Their coefficients are unstable and should not be interpreted as real effects.

9. **Fairness has not been tested.** The model uses sex, marital status and age. Using these in lending decisions is restricted in many countries, including by age-discrimination rules in the EU. The model has not been checked for unequal effects on different groups.

10. **No test on later data.** The data cover one outcome month, so the model could not be tested on a later period.

## Key results

### Predictive performance (test set unless stated)

| Model | Train AUC | Train log-loss | CV log-loss | Test AUC | Test log-loss |
|---|---|---|---|---|---|
| Logistic regression | 0.783 | 0.428 | 0.431 | 0.769 | 0.436 |
| Gradient boosting | 0.809 | 0.410 | 0.426 | 0.774 | 0.431 |

- The two models rank clients almost identically. A paired bootstrap on the test set gives an AUC difference of +0.006 (95% CI −0.001 to 0.011), which cannot be told apart from zero.
- The predicted risk matches the actual default rate: about 22% predicted, 22.1% observed.
- Gradient boosting fits the training data more closely, but its test performance is similar to its cross-validation result, so neither model overfits in a way that matters.

For comparison, Yeh & Lien (2009), on the same data, report about 0.72 for logistic regression and 0.77 for their best model (a neural network), converted to AUC. Their samples and splits differ, so the comparison is only indicative.

### Decision rule and profit (test set)

The policy flags an account when its predicted default probability is 0.11 or higher. A profit unit is the profit from one repaid account, and the cost of a default is assumed to be 8 units.

| Policy | Accounts flagged | Profit (units) |
|---|---|---|
| Do nothing (no account flagged) | 0% | −5,941 |
| Logistic regression, flag at 0.11 | 67.4% | +570 |
| Gradient boosting, flag at 0.11 | 65.0% | +596 |

The profit curve shows how the profit grows as more accounts are flagged, starting with the riskiest (figure 3). The best point is at about 38–39% of accounts left unflagged. The threshold chosen on training data (0.11) lands close to this best point, so the rule is not far from the best achievable on this test set. The best point itself was found on test data, so it is shown for reference only.

### Sensitivity to the cost assumption

The main finding for the bank is that **the cost assumption matters more than the model choice**. The table shows the share of accounts left unflagged and the profit for different cost ratios *L* (a missed default costs *L* times a repaid account's profit).

| L | Flag threshold, logistic regression | Accounts left unflagged, LR | Profit, LR | Flag threshold, gradient boosting | Accounts left unflagged, GB | Profit, GB | Profit of doing nothing |
|---|---|---|---|---|---|---|---|
| 2 | 0.29 | 78.5% | 2,793 | 0.32 | 79.5% | 2,804 | 2,015 |
| 4 | 0.22 | 70.9% | 1,719 | 0.21 | 68.3% | 1,701 | −637 |
| 8 | 0.11 | 32.6% | 570 | 0.11 | 35.0% | 596 | −5,941 |
| 12 | 0.09 | 20.1% | 100 | 0.08 | 17.3% | 285 | −11,245 |

Across the four ratios, logistic regression gives the higher profit at 4:1 and gradient boosting at the other three. The sensitivity table therefore supports a single claim: the right policy depends on the bank's actual costs, which this project does not have.

## Figures

### Figure 1: Default rate by repayment status

![Default rate by repayment status in September 2005](figures/default_by_repayment.png)

Clients who paid their September bill in full or had no consumption defaulted at about 13–17%. Clients one month late defaulted at 34%, and clients two or more months late at about 70%. Repayment status is the strongest signal in the data.

### Figure 2: Default rate by credit limit

![Default rate by credit limit](figures/default_by_limit.png)

Clients with the lowest credit limits defaulted at about 36%, and clients with the highest limits at about 12%. Most of this difference is already explained by repayment behaviour and balances, which is why the credit limit has only a small effect in the model.

### Figure 3: Profit curves on the test set

![Profit curves on the test set](figures/profit_curve.png)

Each line shows the cumulative profit as accounts are added from lowest to highest predicted risk. The grey dashed line is the result if accounts are added at random, and it loses money throughout. Both models produce curves that rise to a profit of about 600 units and then fall. The dots mark the policy that uses the threshold chosen on training data.

## What the logistic regression shows

- **Recent repayment status dominates.** Being two or three months late in September has the largest effect on predicted risk. Compared with a client who revolves a balance, being two months late multiplies the odds of default by about 9.
- **Balances and payments matter.** A higher credit utilization raises risk. Higher payments and higher average bills lower it.
- **Age has little linear effect.** This is a limitation of the model: risk is known to be higher for both young and very old clients, and a single linear term cannot capture that.
- **Some effects are not reliable.** The coefficients for earlier months are unstable, because those months are strongly related to each other. Only their combined effect should be interpreted.

## Method (brief)

- **Split.** The data are split once into 80% for training and 20% for testing. The test data are used only once, for the final evaluation.
- **Tuning.** Model settings are chosen by cross-validation on the training data, using log-loss. Log-loss rewards models whose probabilities are accurate, not just models that rank clients well.
- **Threshold.** The flag threshold is chosen on training data only, never on test data.
- **Leakage prevention.** Scaling and encoding are fitted inside each cross-validation fold, and the log transforms use no fitted parameters.
- **Features.** The six monthly bill amounts are highly correlated, so they are replaced by three summary features: the average bill, the change in the bill, and credit utilization.
- **Models.** Logistic regression (the recommended model) and gradient boosting (a more flexible benchmark).

Full technical details are in `report.pdf`.

## Data

- **Source.** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
- **Original study.** Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.

| Group | Columns | Description |
|---|---|---|
| Credit limit | `LIMIT_BAL` | Credit limit, including supplementary credit for family members (NT$) |
| Demographics | `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | Sex (1 = male, 2 = female); education (1 = graduate school, 2 = university, 3 = high school, 4 = others); marital status (1 = married, 2 = single, 3 = others); age in years |
| Repayment status | `PAY_1`–`PAY_6` | Monthly status, September (`PAY_1`) back to April. −1 = paid in full; 1–9 = months late |
| Bills | `BILL_AMT1`–`BILL_AMT6` | Monthly bill statement (NT$), September back to April |
| Payments | `PAY_AMT1`–`PAY_AMT6` | Amount paid each month (NT$), September back to April |

The September status column is called `PAY_0` in the original file and is renamed to `PAY_1` here, so its name matches `BILL_AMT1` and `PAY_AMT1`.

## Project structure

```
.
├── default of credit card clients.xls           # raw data (UCI)
├── cleaned default of credit card clients.csv   # cleaned data + engineered features (written by eda.ipynb)
├── eda.ipynb                                    # data cleaning, quality checks, exploratory analysis
├── logistic_regression.ipynb                    # main model; writes test_proba_lr.csv
├── gradient_boosting.ipynb                      # benchmark and model comparison; writes test_proba_gb.csv
├── figures/                                     # figures used in this README
├── report.pdf                                   # course report
└── README.md
```

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn xlrd jupyter
```

Run the notebooks in this order:

1. `eda.ipynb` writes the cleaned CSV.
2. `logistic_regression.ipynb` writes `test_proba_lr.csv`.
3. `gradient_boosting.ipynb` writes `test_proba_gb.csv` and compares the two models.

## Possible next steps

- **Expected loss in NT$.** Express the decision as expected loss = probability of default × loss given default × exposure, with each client's balance as the exposure. This gives client-specific thresholds.
- **Scorecard.** A binned, points-based scorecard would keep the model explainable while capturing non-linear effects such as the age pattern.
- **Fairness check.** Retrain without sex, marital status and age, and compare performance and flag rates across groups.
- **Better data.** Add income, debt and credit bureau data, and test on a later period.

## References

1. Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.
2. Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
3. Provost, F., & Fawcett, T. (2013). *Data Science for Business*. O'Reilly Media.
