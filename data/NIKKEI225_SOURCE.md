# Nikkei 225 data source

The Nikkei 225 OHLC dataset in `data/NIKKEI225.csv` was derived from the public dataset:

- Source repository: https://github.com/it-ces/Datasets
- Source file: `Nikkei225.csv`
- Source coverage: 2008-01-04 through 2018-08-21
- Source rows: 2,622 observations
- Repository schema: `Date,Open,High,Low,Close`

The source file also contained Adj Close and Volume columns; these were omitted so the dataset matches the OHLC schema used by the other index datasets in this repository.

The Nikkei 225 is added as a data expansion only. Existing model specifications and train/validation/test methodology are unchanged.
