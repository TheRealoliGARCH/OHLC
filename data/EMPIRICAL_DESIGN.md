# Empirical Design and Dataset Roles

## Purpose

The OHLC repository now distinguishes **observed data**, **machine-audit findings**, **provenance/representation status**, **temporal compatibility**, and **experimental role**. This document converts that distinction into an explicit empirical-design layer.

The design layer is deliberately **not** a model-selection layer. It determines where a dataset may be used under the current evidence and what additional methodological decision is required before it can be promoted.

## 1. Development sample

The existing development markets remain:

- SENSEX
- DAX
- FTSE100
- SP500
- SMI

No newly acquired market is silently added to the development factor.

The existing train-only scaling, chronological train/validation/test split, validation-based lambda selection, development-factor construction, and permutation inference remain unchanged.

## 2. Held-out market

RUSSELL2000 remains the explicit held-out-market validation dataset.

It must remain outside:

1. development-factor construction;
2. hyperparameter selection;
3. any comparative specification choice made using the development sample.

Its role is validation of an already specified procedure, not another source of tuning information.

## 3. Future validation pool

The following datasets are currently eligible for consideration in a separately declared validation design:

NIKKEI225, ASX200, CAC40, SHANGHAI_COMPOSITE, TAIWAN_WEIGHTED, IBEX35, FTSEMIB, BOVESPA, and BMV_IPC.

Eligibility does not mean automatic inclusion.

A future validation experiment should declare its market set, time window, treatment of non-overlapping calendars, and inferential procedure before comparative results are inspected.

## 4. Provenance-review pool

The following datasets currently remain outside confirmatory validation pending resolution of documented audit/provenance issues:

KOSPI, HANGSENG, TSX_COMPOSITE, JTOPI, and EUROSTOXX50.

The repository must preserve their observations and source documentation. A warning is not evidence that an observation is false; the purpose of review is to determine whether the warning reflects a source convention, extraction/representation problem, missingness, or another documented explanation.

## 5. Temporal compatibility

The global 20-market intersection is not treated as the default empirical panel. Different markets have different observation windows and trading calendars.

Consequently, a future panel design must specify its temporal admissibility rule explicitly rather than silently taking the intersection of all available dates.

## 6. Identification discipline

The empirical pipeline should preserve the following ordering:

$$
\text{Observed data}
\rightarrow
\text{Audit}
\rightarrow
\text{Provenance classification}
\rightarrow
\text{Temporal admissibility}
\rightarrow
\text{Pre-declared model role}
\rightarrow
\text{Estimation}
\rightarrow
\text{Inference}.
$$

A downstream result must not be used to retroactively change an upstream classification.

## 7. What this layer does not do

This design layer does **not**:

- rank datasets;
- delete or impute flagged observations;
- change B, W, H, k, rho, ridge penalties, or permutation settings;
- add datasets to the development factor;
- establish predictive improvement;
- establish causal identification.

The machine-readable counterpart is data/empirical_design.json.
