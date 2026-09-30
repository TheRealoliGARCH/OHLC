# Hang Seng data provenance

- Index: Hang Seng Index (HSI), Hong Kong
- Local file: `data/HANGSENG.csv`
- Source repository: `ticoneva/data-analytics-course`
- Source file: `Data/hsi.csv`
- Source commit: `a01dc10f4152305970e7199c7ded3c7568040e38`
- Source schema: `Date,Open,High,Low,Close,Adj Close,Volume`
- Repository schema retained here: `Date,Open,High,Low,Close`
- Rows retained: 5,092 daily observations
- Coverage: 1999-01-04 through 2019-04-12
- Adjusted close and volume were not retained because the OHLC repository schema contains only date and OHLC fields.
- No experiment specification or model methodology was changed by this data addition.
