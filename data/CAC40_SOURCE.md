# CAC 40 data provenance

- Index: CAC 40, France
- Local file: `data/CAC40.csv`
- Source repository: `ahmetesad/forecastle`
- Source file: `data/raw/cac40.csv`
- Source commit: `698b7556757fd82bc499b036ec626bbf1acd29a9`
- Source schema: `Date,Open,High,Low,Close,Adj Close,Volume`
- Repository schema retained here: `Date,Open,High,Low,Close`
- Rows retained: 5,252 daily observations
- Coverage: 2006-01-04 through 2026-07-22
- Adjusted close and volume were not retained because the OHLC repository schema contains only date and OHLC fields.
- No experiment specification or model methodology was changed by this data addition.
