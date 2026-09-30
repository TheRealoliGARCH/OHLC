# OHLC Data Registry

This registry records orthogonal dataset classifications. It does not assign a composite quality score and does not automatically exclude a dataset from analysis.

## Dimensions

- provenance_status — whether source provenance is documented sufficiently for the current registry.
- representation_status — whether the repository representation is verified, depends on an explicit source convention, or requires provenance review.
- numerical_integrity_status — the current machine-audit result. Warnings are recorded rather than silently repaired.
- temporal_status — the observed time-window constraint. A short window is a role restriction, not a data-quality verdict.
- model_role — the current experimental role. This is deliberately separate from data quality and provenance.

The registry implements the principle:

observation → audit → classify ambiguity → preserve admissible alternatives → identify only where evidence warrants.

In particular, WARNINGS_PRESENT does not mean that a dataset is unusable. It means that its current machine-audit warnings remain visible and must be considered when assigning a model role.

The current-development and held-out roles reproduce the existing experimental design. The registry does not silently add newly acquired datasets to the development factor.

See also experiments/data_audit.py, which merges this registry with machine-generated audit results without converting registry classifications into a composite score.
