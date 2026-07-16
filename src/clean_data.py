"""
clean_data.py
--------------
Standard data-cleaning pipeline. Prints a clear BEFORE / AFTER summary so
this can be screenshotted / shown directly in the project report or demo.

Steps:
  1. Load raw (dirty) dataset, report shape + missing values + duplicates
  2. Drop rows with missing critical fields (student_answer, score)
  3. Remove duplicate rows
  4. Fix out-of-range scores (clip to 0-100)
  5. Normalize text: strip whitespace, collapse multiple spaces,
     fix casing (keep original case for readability but strip noise chars)
  6. Recompute the label from the cleaned score (keeps label consistent)
  7. Save cleaned dataset + print AFTER summary
"""

import pandas as pd
import re


def score_to_label(score):
    if score >= 85:
        return "Excellent"
    elif score >= 65:
        return "Good"
    elif score >= 40:
        return "Average"
    else:
        return "Poor"


def normalize_text(x):
    if pd.isna(x):
        return x
    x = str(x)
    x = x.strip()
    x = re.sub(r"\s+", " ", x)          # collapse multiple spaces
    x = re.sub(r"\.{2,}", ".", x)       # fix repeated periods
    return x


def clean_dataset(path_in, path_out):
    df = pd.read_csv(path_in)

    print("=" * 55)
    print("BEFORE CLEANING")
    print("=" * 55)
    print(f"Shape: {df.shape}")
    print(f"Missing values:\n{df.isna().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Score range: {df['score'].min()} to {df['score'].max()}")

    # 1. Drop rows missing critical fields
    df = df.dropna(subset=["student_answer", "score"]).copy()

    # 2. Remove exact duplicate rows
    df = df.drop_duplicates()

    # 3. Fix out-of-range scores
    df["score"] = df["score"].clip(lower=0, upper=100)

    # 4. Normalize text columns
    df["student_answer"] = df["student_answer"].apply(normalize_text)
    df["question"] = df["question"].apply(normalize_text)

    # 5. Drop any rows that became empty strings after normalization
    df = df[df["student_answer"].str.len() > 0]

    # 6. Recompute label from cleaned score to keep things consistent
    df["label"] = df["score"].apply(score_to_label)

    # 7. Normalization can reveal NEW duplicates (e.g. two rows that only
    #    differed by whitespace/casing become identical) -- drop those too
    df = df.drop_duplicates(subset=["question", "student_answer", "score"])

    df = df.reset_index(drop=True)

    print("\n" + "=" * 55)
    print("AFTER CLEANING")
    print("=" * 55)
    print(f"Shape: {df.shape}")
    print(f"Missing values:\n{df.isna().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Score range: {df['score'].min()} to {df['score'].max()}")
    print(f"Label distribution:\n{df['label'].value_counts()}")

    df.to_csv(path_out, index=False)
    print(f"\nCleaned dataset saved to: {path_out}")
    return df


if __name__ == "__main__":
    clean_dataset(
        "/home/claude/exam_project/data/training_data_dirty.csv",
        "/home/claude/exam_project/data/training_data_clean.csv",
    )
