# Russell 2000 validation data

The held-out validation series in `data/RUSSELL2000.csv` was normalized from the Yahoo Finance historical export preserved in the public repository:

https://github.com/Slipperybara/CS4248-Group37/blob/9fb32483180d78c4a4500baf011a7fd666fce040/data/tabular_data/raw/yahoo_finance/Russell%202000.csv

Source series: Russell 2000 Index (`^RUT`).

Coverage in this repository: 2018-06-01 through 2023-03-30, 1,216 daily observations.

The source columns were reordered to the repository schema `Date,Open,High,Low,Close`. The validation script never uses Russell observations to fit the development factor; Russell is included only as the held-out response market after calendar alignment.
