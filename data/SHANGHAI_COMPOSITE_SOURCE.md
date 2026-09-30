# Shanghai Composite data provenance

- Index: Shanghai Composite, China
- Local file: `data/SHANGHAI_COMPOSITE.csv`
- Source repository: `VickykciV/Stock-Market-Network`
- Source file: `Shanghai Composite Historical Data.csv`
- Source ref: `main`
- Retrieval date: 2026-09-30
- Source fields: historical-data export containing date, close, open, high, low, volume, and change
- Repository schema retained here: `Date,Open,High,Low,Close`
- Rows retained: 3015 daily observations
- Coverage: 2010-01-04 through 2022-06-01
- Volume and daily percentage change were omitted because the OHLC repository schema contains only date and OHLC fields.
- Dates were normalized to ISO `YYYY-MM-DD` and observations sorted chronologically ascending.
- No experiment specification or model methodology was changed by this data addition.
