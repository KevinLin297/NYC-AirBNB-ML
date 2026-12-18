# NYC Airbnb listing prices

This group project explores how asking prices vary across New York City and prepares features for predicting nightly price. The [notebook](Group_1_Final_Project.ipynb) covers exploratory analysis and preprocessing. The model implementation and tuning cells are empty. There are no fitted price predictors or test scores to report.

## Run the notebook

From the repository root, use a Python 3 virtual environment with the following packages.

```sh
python -m pip install jupyterlab pandas numpy matplotlib seaborn contextily "scikit-learn>=1.2"
python -m jupyter lab Group_1_Final_Project.ipynb
```

Keep [AB_NYC_2019.csv](AB_NYC_2019.csv) beside the notebook. The map cell runs a pip install and fetches map tiles, so it needs network access. Restart the kernel and run from the top for each pass because preprocessing modifies the dataframe in place.

## What the notebook produces

- **Exploration.** Plots compare raw and log prices, boroughs, neighborhood medians, review counts, minimum stays and availability. A map shows the geographic distribution of log prices.
- **Sample.** The CSV has 48,895 listings and 16 columns. Removing 11 zero prices and five additional stays with minimums above 800 nights leaves 48,879 rows. The target is `log1p(price)`.
- **Split.** An 80/20 split stratified by borough with seed 42 gives 39,103 training rows and 9,776 test rows.
- **Features.** Two scikit-learn transformers produce scaled and tree-oriented matrices. Both encode room type and borough, learn neighborhood frequencies and cluster coordinates into ten groups with K-means. They also include review activity and recency. The transformers fit on training rows and transform the held-out rows.

## Limitations and next experiments

1. **Review timing.** The latest review across the full dataset defines recency before splitting. Use a fixed observation date or derive it within each training fold. For new listings, evaluate a version without review history.
2. **Shared hosts.** Dropping host IDs before a random row split makes it hard to check whether the same host appears on both sides. Retain IDs for grouping and compare against a host-disjoint split.
3. **Geographic detail.** Equally frequent neighborhoods can share an encoding. Compare the current clusters and frequencies with raw coordinates and neighborhood indicators.
4. **Evaluation.** Start with a training-median baseline. Fit preprocessing inside each cross-validation fold, then evaluate once on the holdout. Apply `expm1` to predictions and targets and report mean absolute error in dollars overall and by borough and room type.

The 2019 snapshot describes advertised prices. It cannot establish booking revenue or current market performance.
