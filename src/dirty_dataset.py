"""
dirty_dataset.py
-----------------
Our generated dataset is synthetically "too clean" to demonstrate real data
cleaning. This script deliberately injects the kinds of issues a real
crowd-sourced/scraped dataset would have:
  - missing values (NaN) in student_answer / score
  - duplicate rows
  - inconsistent casing / extra whitespace
  - stray HTML-ish noise and punctuation issues
  - a few out-of-range / invalid score values

Run this AFTER simulate_answers.py and BEFORE clean_data.py.
"""

import pandas as pd
import numpy as np
import random

random.seed(11)
np.random.seed(11)


def dirty_it_up(path_in, path_out):
    df = pd.read_csv(path_in)

    n = len(df)

    # 1. Introduce missing values (~2% of student_answer, ~1% of score)
    na_idx_answer = np.random.choice(df.index, size=int(n * 0.02), replace=False)
    df.loc[na_idx_answer, "student_answer"] = np.nan

    na_idx_score = np.random.choice(df.index, size=int(n * 0.01), replace=False)
    df.loc[na_idx_score, "score"] = np.nan

    # 2. Duplicate ~3% of rows
    dup_rows = df.sample(frac=0.03, random_state=11)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # 3. Random casing + whitespace noise on text columns
    def mess_with_text(x):
        if pd.isna(x):
            return x
        x = str(x)
        r = random.random()
        if r < 0.15:
            x = x.upper()
        elif r < 0.3:
            x = x.lower()
        if random.random() < 0.3:
            x = f"   {x}   "  # stray whitespace
        if random.random() < 0.1:
            x = x.replace(".", "..")  # punctuation noise
        return x

    df["student_answer"] = df["student_answer"].apply(mess_with_text)
    df["question"] = df["question"].apply(mess_with_text)

    # 4. A few invalid/out-of-range scores (data entry errors)
    bad_idx = np.random.choice(df.index, size=int(n * 0.005), replace=False)
    df.loc[bad_idx, "score"] = np.random.choice([-5, 150, 999], size=len(bad_idx))

    # 5. Shuffle final order
    df = df.sample(frac=1, random_state=11).reset_index(drop=True)
    df.to_csv(path_out, index=False)
    print(f"Dirtied dataset saved: {len(df)} rows -> {path_out}")
    print(f"Missing student_answer: {df['student_answer'].isna().sum()}")
    print(f"Missing score: {df['score'].isna().sum()}")


if __name__ == "__main__":
    dirty_it_up(
        "/home/claude/exam_project/data/training_data_raw.csv",
        "/home/claude/exam_project/data/training_data_dirty.csv",
    )
