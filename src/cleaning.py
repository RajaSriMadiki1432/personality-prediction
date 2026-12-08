"""Data cleaning utilities for the Big Five personality project."""

from pathlib import Path

import numpy as np
import pandas as pd


TRAITS = ["EXT", "EST", "AGR", "CSN", "OPN"]
PERSONALITY_COLUMNS = [
    f"{trait}{item}"
    for trait in TRAITS
    for item in range(1, 11)
]
TRAIT_SCORE_COLUMNS = [f"{trait}_score" for trait in TRAITS]

# Items that are reverse-worded in the questionnaire.
REVERSE_ITEMS = {
    "EXT": [2, 4, 6, 8, 10],
    "EST": [2, 4],
    "AGR": [1, 3, 5, 7],
    "CSN": [2, 4, 6, 8],
    "OPN": [2, 4, 6],
}


def clean_personality_data(
    input_path="../data/raw/data-final.csv",
    output_path="../data/processed/cleaned_personality_data.csv",
):
    """
    Clean the raw tab-separated personality dataset.

    The cleaning steps follow 02_data_cleaning.ipynb:
    1. Replace zero questionnaire responses with missing values.
    2. Keep rows with at most 3 missing questionnaire responses.
    3. Apply the IPC, completion-time, country, and screen-size filters.
    4. Reverse-score the specified questionnaire items.
    5. Fill missing responses with the respondent's mean for that trait.
    6. Calculate the five Big Five trait scores.
    7. Save and return the 50 questionnaire responses plus five trait scores.

    The returned responses are already reverse-scored. Do not reverse-score
    them again when creating features or predictions.
    """
    df = pd.read_csv(input_path, sep="\t")

    # Replace unanswered responses (0) with NaN.
    df[PERSONALITY_COLUMNS] = df[PERSONALITY_COLUMNS].replace(0, np.nan)

    # Keep respondents with no more than 3 missing questionnaire answers.
    missing_per_row = df[PERSONALITY_COLUMNS].isna().sum(axis=1)
    df = df.loc[missing_per_row <= 3].copy()

    # Apply the same quality filters used in the cleaning notebook.
    df = df.loc[df["IPC"] == 1].copy()
    df = df.loc[(df["testelapse"] > 30) & (df["testelapse"] < 3600)].copy()
    df = df.loc[df["country"] != "NONE"].copy()
    df = df.loc[(df["screenw"] > 100) & (df["screenh"] > 100)].copy()

    # Reverse-score the specified items on the 1-to-5 response scale.
    for trait, item_numbers in REVERSE_ITEMS.items():
        for item_number in item_numbers:
            column = f"{trait}{item_number}"
            df[column] = 6 - df[column]

    # Fill missing responses using each respondent's mean for that trait.
    for trait in TRAITS:
        columns = [f"{trait}{i}" for i in range(1, 11)]
        row_means = df[columns].mean(axis=1)
        df.loc[:, columns] = df[columns].apply(
            lambda column: column.fillna(row_means)
        )

    # Calculate the five Big Five trait scores from reverse-scored responses.
    for trait in TRAITS:
        columns = [f"{trait}{i}" for i in range(1, 11)]
        df[f"{trait}_score"] = df[columns].mean(axis=1)

    # Keep the 50 questionnaire columns and five trait scores required by
    # the feature-engineering and modeling notebooks.
    df_clean = df[PERSONALITY_COLUMNS + TRAIT_SCORE_COLUMNS].copy()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(output_file, index=False)

    print("Cleaned dataset saved successfully!")
    print("Cleaned dataset shape:", df_clean.shape)

    return df_clean
