# Lotto 6/49 Randomness Analysis

Is the Lotto 6/49 draw actually random? This project tests 36 years of historical draws (3,665 draws, June 1982 – June 2018) against the model of a fair lottery, where each draw is 6 distinct numbers picked uniformly from 49.

It looks at three questions, each set up as a formal hypothesis test:

1. **Number uniformity:** does every number come up equally often?
2. **Temporal independence:** does a number's past appearance change its chance of appearing again?
3. **Pair relationships:** do any two numbers appear together more or less often than chance?

An interactive Streamlit dashboard brings the results together.

## Data

[Lottery Dataset](https://www.kaggle.com/datasets/datascienceai/lottery-dataset/data) on Kaggle: 3,665 Lotto 6/49 draws from 12 June 1982 to 20 June 2018. Each record holds the draw number, sequence number, date, the 6 winning numbers and the bonus number. The data has no missing values and no draws with repeated numbers. 74 dates have more than one draw (`sequence_number` > 0).

Lotto 6/49 replaced its physical ball machine with a random number generator in May 2019, so every draw in this dataset comes from the physical machine. The preprocessing notebook adds a `draw_method` column so that later data can be compared.

## Key findings

None of the three tests finds evidence against a fair lottery at α = 0.05.

| Question | Test | Result | Conclusion |
|---|---|---|---|
| Number uniformity | χ² goodness-of-fit, Monte Carlo (10,000 simulations) | χ² = 47.93, p = 0.276 (textbook χ²: p = 0.476) | Fail to reject H₀ |
| Temporal independence | Reappearance rate at lags 1–30, permutation test | 1 of 30 lags has p < 0.05 (lag 24, p = 0.004); 0 of 30 after Bonferroni correction | Fail to reject H₀ |
| Pair relationships | Binomial test for each of the 1,176 pairs, Bonferroni-corrected | 0 of 1,176 pairs significant; smallest adjusted p = 0.244 | Fail to reject H₀ |

Some details:

- **Uniformity:** numbers are drawn between 402 times (number 14) and 499 times (number 31), against an expected 448.8. That spread is normal for a fair lottery.
- **Temporal independence:** after a number is drawn, it reappears in the next draw 12.32% of the time (p = 0.372). The expected rate is 6/49 = 12.24%. Lag 24 is the only lag outside the permutation test's 95% band. With 30 lags tested, about 1.5 such results are expected by chance, and lag 24 fails the Bonferroni threshold (0.05/30 ≈ 0.0017). The 21,497 gaps between a number's appearances follow the geometric distribution expected for independent draws. For example, a number returns within 10 draws 72.95% of the time, against an expected 72.92%.
- **Pairs:** the most frequent pair is 20 & 43, drawn together 73 times against an expected 46.75 (raw p = 0.0002, adjusted p = 0.244). 54 pairs have raw p < 0.05, fewer than the roughly 59 expected by chance. The least frequent pair is 13 & 25, drawn together 24 times.

In short, past draws carry no usable information about future ones.

## Methodology notes

**Why Monte Carlo instead of the textbook χ² test.** The standard χ² test assumes each observation falls into exactly one category. In Lotto 6/49, each draw picks 6 numbers without replacement, and for pairs a single draw contributes to 15 pairs at once. Those dependencies make the χ² reference distribution the wrong one to compare against. The uniformity test therefore builds its null distribution by simulating 10,000 fair lotteries the same length as the real data, and reports the textbook p-value for comparison. The temporal test uses a permutation test for the same reason.

**Multiple comparisons.** Testing 30 lags or 1,176 pairs one by one produces "significant" results by chance alone: at α = 0.05, about 1.5 of the 30 lags and about 59 of the 1,176 pairs. Individual results are therefore Bonferroni-corrected.

**Data handling.** Some dates have extra draws (`sequence_number` > 0). The temporal analysis uses only the regular draws, so that "the next draw" is well defined. The uniformity and pair analyses use every draw, since each is still a valid 6-from-49 draw.

## Project structure

```
├── dashboard/
│   └── app.py                      # Streamlit dashboard
├── data/
│   ├── raw/649.csv                 # Historical draw results
│   ├── processed/                  # Cleaned, wide-format draws
│   └── outputs/                    # Test results exported by the notebooks
│       ├── uniformity/
│       ├── temporal_independence/
│       └── pair_relationships/
├── notebooks/
│   ├── 01_data_exploration.ipynb   # Data checks and preprocessing
│   ├── 02_number_uniformity.ipynb
│   ├── 03_temporal_independence.ipynb
│   └── 04_pair_relationships.ipynb
└── requirements.txt
```

## Getting started

```bash
git clone git@github.com:Anh-Nikhrean/lotto-randomness-analysis.git
cd lotto-randomness-analysis

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Notebooks:** run them in order (01 → 04). Notebooks 02–04 write their results to `data/outputs/`.

**Dashboard:** after the notebooks have exported their results, run this from the project root:

```bash
streamlit run dashboard/app.py
```

The dashboard has an overview tab and one tab per analysis, with interactive charts, a pair lookup and the full result tables.

The pair tab also runs a Monte Carlo test that the notebooks don't export. It computes a χ² statistic across all 1,176 pairs, plus max and min tests that compare the most and least frequent pairs with the extremes of each simulated fair lottery. You can set the number of simulations in the sidebar. It takes about 10 seconds per 1,000 simulations the first time and is cached after that.

## Tech stack

Python 3.14 · pandas · NumPy · SciPy · Matplotlib · Plotly · Streamlit · Jupyter

## Limitations

- The analysis tests the draw mechanism against a statistical model. Failing to reject H₀ means there's no evidence of non-randomness in this data; it does not prove the draws are random.
- The data ends in June 2018, so it covers only the physical ball machine, not the RNG draws since May 2019. The bonus number is not analysed.
- This project is a statistics exercise, not a betting strategy. It shows that no number or pair is "due".
