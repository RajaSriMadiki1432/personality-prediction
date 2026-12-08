"""Reusable feature-selection helpers for the personality-prediction project.

These functions follow the feature selections in notebooks/03_feature_engineering.ipynb.
They do not calculate Big Five trait scores; that notebook expects the score columns
to already exist in the input dataframe.
"""

import pandas as pd

TRAIT_SCORES = [
    "EXT_score",
    "EST_score",
    "AGR_score",
    "CSN_score",
    "OPN_score",
]

SHORT_FORM_ITEMS = {
    "EXT": ["EXT1", "EXT2", "EXT3", "EXT4"],
    "EST": ["EST1", "EST2", "EST3", "EST4"],
    "AGR": ["AGR1", "AGR2", "AGR3", "AGR4"],
    "CSN": ["CSN1", "CSN2", "CSN3", "CSN4"],
    "OPN": ["OPN1", "OPN2", "OPN3", "OPN4"],
}


def get_clustering_features(df, trait_scores=TRAIT_SCORES):
    """Return the five Big Five score columns used for clustering."""
    missing = [column for column in trait_scores if column not in df.columns]
    if missing:
        raise ValueError(
            "Missing trait-score columns: "
            + ", ".join(missing)
            + ". The source feature-engineering notebook expects these "
              "columns to exist before clustering."
        )
    return df[trait_scores].copy()


def get_short_form_features(
    df,
    short_form_items=SHORT_FORM_ITEMS,
    trait_scores=TRAIT_SCORES,
):
    """Return short-form questionnaire inputs (X) and trait-score targets (y)."""
    input_columns = [
        item
        for items in short_form_items.values()
        for item in items
    ]
    required_columns = input_columns + list(trait_scores)
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
            + ". Check that the input CSV contains both questionnaire items "
              "and the trait-score columns."
        )

    X_short = df[input_columns].copy()
    y_short = df[list(trait_scores)].copy()
    return X_short, y_short
