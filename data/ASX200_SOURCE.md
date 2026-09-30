# ASX 200 data provenance

- Index: S&P/ASX 200, Australia
- Local file: `data/ASX200.csv`
- Source repository: `VickykciV/Stock-Market-Network`
- Source file: `S&P_ASX 200 Historical Data.csv`
- Source branch: `main`
- Source schema: Chinese-language historical-data export containing date, close, open, high, low, volume, and change
- Repository schema retained here: `Date,Open,High,Low,Close`
- Rows retained: 3,189 daily observations
- Coverage: 2010-01-04 through 2022-06-01
- Volume and percentage-change fields were not retained because the OHLC repository schema contains only date and OHLC fields.
- Dates were normalized from `YYYY年M月D日` to ISO `YYYY-MM-DD`; numeric thousands separators were removed.
- No experiment specification or model methodology was changed by this data addition.
