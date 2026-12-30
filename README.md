# Credit Card Default: Which Clients Should a Bank Review?

Which credit card clients are most likely to miss next month's payment, and which accounts should the bank review first? This project uses 29,965 clients of a Taiwanese bank from 2005, with six months of payment history each ([UCI Default of Credit Card Clients](https://doi.org/10.24432/C55S3H)).

## Key points

- **Reviewing the riskiest 20% of clients finds 50% of the defaulters** (test set), against 47% when using only last month's repayment status. With few reviews (10%), the model is not clearly better than this simple rule.

  ![Share of defaulters found, by share of clients reviewed](figures/defaulters_found.png)

- **Logistic regression is recommended.** Gradient boosting is slightly more accurate (ROC-AUC 0.773 against 0.767), but both find almost the same defaulters, and logistic regression is easier to explain.
- **The predicted probabilities are reliable.** In each of ten risk groups, the predicted and actual default rates differ by about 3 percentage points or less.
- **The best cutoff depends more on costs than on the model.** If a missed default costs 2 times an unnecessary review, 22% of clients should be reviewed. If it costs 12 times as much, 74%. The data does not contain these costs.
- **Sex, marital status and age are not used,** because leaving them out does not make the predictions noticeably worse.

## Results

| | Cross-validation ROC-AUC | Test ROC-AUC | Test log-loss (lower is better) |
|---|---|---|---|
| Last month's status only | 0.710 | 0.700 | 0.458 |
| Logistic regression | 0.779 | 0.767 | 0.437 |
| Gradient boosting | 0.786 | 0.773 | 0.432 |

Repayment status is the strongest signal. Clients who were one month late in September defaulted at 34%, and clients two or more months late at about 70%, against 13–17% for the others.

![Default rate by repayment status in September 2005](figures/default_by_repayment.png)

## Limitations

- **Old data from one bank.** The data comes from a debt crisis in 2005, and 22% of the clients defaulted. The model may not work for other banks, countries or years.
- **One outcome month.** The model could not be tested on a later period.
- **Missing information.** Income, employment, other debts and credit bureau data are not included.
- **No costs and no reviews in the data.** The model shows who is risky, not whether a review prevents a default.
- **Fairness is only partly checked.** Clients under 30 are reviewed unnecessarily more often than older clients, although age is not in the model.
- **The test set was scored more than once** during development, so the test results may be slightly optimistic.

All details are in `main.ipynb`.

## Project structure

```
.
├── README.md
├── default of credit card clients.xls           # raw data
├── EDA.ipynb                                    # step 1: cleaning and exploration, writes the cleaned data
├── cleaned default of credit card clients.csv   # cleaned data
├── main.ipynb                                   # step 2: models, test and recommendations, start here
└── figures/                                     # charts used in this README
```

## How to run

1. Install the packages: `pip install pandas numpy scikit-learn matplotlib seaborn xlrd jupyter`
2. Run `EDA.ipynb`. It reads the raw data and writes the cleaned CSV.
3. Run `main.ipynb`. Tuning the gradient boosting model takes several minutes.

## Data source

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Original study: Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.
