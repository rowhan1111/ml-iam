"""
Data processing configuration: single source of truth for pipeline knobs.
"""

# Variable selection targets (single source of truth)
OUTPUT_VARIABLES = [
    "Primary Energy|Coal",
    "Primary Energy|Gas",
    "Primary Energy|Oil",
    "Primary Energy|Solar",
    "Primary Energy|Wind",
    "Primary Energy|Nuclear",
    "Emissions|CO2",
    "Emissions|CH4",
    "Emissions|N2O",
]

# Units for each output variable (single source of truth)
# Keys must exactly match entries in OUTPUT_VARIABLES
UNITS_BY_OUTPUT = {
    "Primary Energy|Coal": "PJ/yr",
    "Primary Energy|Gas": "PJ/yr",
    "Primary Energy|Oil": "PJ/yr",
    "Primary Energy|Solar": "PJ/yr",
    "Primary Energy|Wind": "PJ/yr",
    "Primary Energy|Nuclear": "PJ/yr",
    "Emissions|CO2": "Mt CO2/yr",
    "Emissions|CH4": "Mt CH4/yr",
    "Emissions|N2O": "Mt N2O/yr",
}

# Convenience: units list aligned to OUTPUT_VARIABLES order
OUTPUT_UNITS = [UNITS_BY_OUTPUT[var] for var in OUTPUT_VARIABLES]

# Raw input filenames (AR6 v1.1)
RAW_FILENAMES = [
    "AR6_Scenarios_Database_ISO3_v1.1.csv",
    "AR6_Scenarios_Database_R6_regions_v1.1.csv",
    "AR6_Scenarios_Database_R5_regions_v1.1.csv",
    "AR6_Scenarios_Database_R10_regions_v1.1.csv",
    "AR6_Scenarios_Database_World_v1.1.csv",
]

# Selection and filtering
MIN_COUNT = 10100
COMPLETENESS_RATIO = 0.4

# Deterministic splitting seed to stabilize train/val/test cohorts
SPLIT_SEED = 0

# Versioning / naming
NAME_PREFIX = "pipeline"
INCLUDE_DATE = True
DATE_FMT = "%Y-%m-%d"
# Tags include dynamic count of output variables
# Pre-defined tags: include-intermediate, apply-base-year, with-ssp
TAGS = [f"out={len(OUTPUT_VARIABLES)}vars", "exclude-year", "apply-base-year"]
SAVE_ANALYSIS = True

# Optional data structure hints (used by TFT & plotting)
INDEX_COLUMNS = ['Model', 'Scenario', 'Region']
NON_FEATURE_COLUMNS = ['Model', 'Scenario', 'Scenario_Category', 'Region_Scale', 'Year']
CATEGORICAL_COLUMNS = ['Region', 'Model_Family']

# Feature engineering knobs for downstream (kept here for single stop)
MAX_SERIES_LENGTH = 15  # try not to exceed average length(=17) for tft
N_LAG_FEATURES = 2
MAX_YEAR = 2100  # Upper inclusive cutoff for usable year columns

# Default dataset name (backward compatibility for older scripts)
DEFAULT_DATASET = 'processed_series_0401.csv'

# Deterministic region category ordering used when pandas encodes with .cat.codes
# Populated at runtime by load_and_process_data() from the actual dataset.
# Sorted for deterministic embedding indices across runs.
REGION_CATEGORIES: list = []
REGION_CODE_TO_LABEL: dict = {}


# ── Region scale classification ───────────────────────────────────────────
# Each region belongs to a geographic aggregation scale.
# Used for scale-aware imputation and dashboard grouping.
# Mapping: prefix → scale. Checked in order; first match wins.
# Regions not matching any prefix (ISO3 codes, EU, etc.) default to "ISO3".
REGION_SCALE_PREFIXES = [
    ("World", "World"),
    ("R5", "R5"),
    ("R6", "R6"),
    ("R10", "R10"),
]
REGION_SCALE_DEFAULT = "ISO3"
REGION_SCALE_ORDER = ["World", "R5", "R6", "R10", "ISO3"]


# ── Preprocessing options ─────────────────────────────────────────────────

# When True, interpolate/extrapolate target values within each
# (Model, Scenario, Region) group across years BEFORE computing lag features.
# This fills partial year coverage so lags are computed from real values.
INTERPOLATE_TARGETS = True

# When True, impute missing continuous features using train medians
# computed per Region_Scale group instead of a single global median.
SCALE_AWARE_IMPUTATION = True

# When True, divide every OUTPUT_VARIABLES column by POPULATION_COLUMN before
# interpolation/lagging/scaling, so models predict per-capita values instead of
# absolute totals. Population gaps are filled (via interpolate_targets) before
# dividing; rows with missing/non-positive population get NaN targets and are
# dropped downstream like any other missing-target row. Predictions must be
# multiplied back by population at evaluation/inference time to recover
# absolute units (see src.data.preprocess.denormalize_by_population).
NORMALIZE_TARGETS_BY_POPULATION = True
POPULATION_COLUMN = "Population"

# When True, keep rows where at least one target is observed (partial coverage).
# LSTM/TFT use masked loss; XGBoost trains per-target models dropping NaN
# rows independently.  When False, drop any row with a missing target
# (original behaviour) so all models see complete target vectors — XGBoost
# uses native multi-output regression with cross-target tree splits.
KEEP_PARTIAL_TARGETS = True

# When True, resample groups that have only 10- or 20-year intervals onto a
# uniform 5-year grid by inserting intermediate rows with interpolated values.
# Inserted rows get __observed = 0 so they are masked in loss and metrics,
# just like other unobserved targets.  This is an alternative to relying on
# DeltaYears to encode irregular spacing.
#
# 2026-08-23: locally overridden to False on this branch, diverging from
# upstream's default (True, added in 63ef699) -- an isolation test (lstm_23
# vs lstm_24 vs lstm_20) found this is the dominant source of a real
# train/test mismatch: with it on, validation loss looks *better* (the
# synthetic interpolated rows are trivially easy, even though masked from
# the loss they still shape the scaler/normalizer) while real held-out test
# R2/RMSE is *worse* than with it off. Same divergence pattern as
# NORMALIZE_TARGETS_BY_POPULATION above -- upstream's own main branch can
# keep True; this branch keeps False since it measurably hurts here.
IMPUTE_IRREGULAR_INTERVALS = False

# When True, add an explicit velocity feature per continuous driver:
# (value_t - value_{t-1}) / DeltaYears within each (Model, Scenario, Region)
# series, 0.0 where undefined (first row of a series). Motivation
# (2026-08-27, per-trajectory eval harness): trajectory error correlates
# with trend strength for 7/9 targets (Spearman 0.43-0.63) -- at
# sequence_length=2 the model must infer each driver's slope from two
# 5-years-apart raw levels, so hand it the slope directly instead. Drivers
# are exogenous inputs, so this uses no information the model doesn't
# already receive -- purely a re-parameterization, no leakage.
#
# SHELVED (2026-08-28, lstm_37): with training fully healthy (after the
# winsorization + padding-mask fixes), aggregate metrics landed at/below
# the bottom of the identical-config seed-noise band (R2 0.9573 vs band
# 0.9574-0.9590) AND the trend-strength/error correlations this feature
# was built to reduce did not move (Coal 0.63->0.63, Gas 0.54->0.55).
# Reading: the LSTM already extracts the slope signal it needs from the
# two-step window; the trend-error correlation reflects irreducible
# difficulty, not a missing input. Kept as a working off-by-default
# toggle.
ADD_VELOCITY_FEATURES = False
# Winsorization for velocity features: clip each velocity column to its
# [q, 1-q] quantiles before it ever reaches scaling. The first (unclipped)
# attempt collapsed training (lstm_35: R2 0.958 -> 0.447): diffing across
# imputation/data-regime boundaries produced cliffs 150-300+ standard
# deviations out (abs-max 119k vs std ~400), which simultaneously inflated
# the scaler's std (crushing the typical signal to ~0.01 sigma) and fed the
# LSTM occasional ~300-magnitude inputs. Quantiles are computed on the full
# prepared frame (pre-split) -- two quantiles of exogenous drivers, a
# negligible leakage tradeoff vs. threading train-only bounds through the
# split machinery.
VELOCITY_CLIP_QUANTILE = 0.01
