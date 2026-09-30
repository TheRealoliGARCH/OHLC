# KOSPI data provenance

- Index: KOSPI (Korea Composite Stock Price Index), South Korea
- Local file: `data/KOSPI.csv`
- Source repository: `maj34/KOSPI-Stock-Prediction`
- Source file: `stocks/KOSPI.csv`
- Source commit: `e7b8aa2154b977c8c6769a85f2fe6cd9b9659dfd`
- Source schema: `date,open,close,high,low,volume`
- Repository schema retained here: `Date,Open,High,Low,Close`
- Rows retained: 11,024 daily observations
- Coverage: 1981-05-01 through 2022-08-31
- Volume was not retained because the OHLC repository schema contains only date and OHLC fields.
- Dates were normalized from the source's `YYYY.M.D` representation to ISO `YYYY-MM-DD`.
- No experiment specification or model methodology was changed by this data addition.
