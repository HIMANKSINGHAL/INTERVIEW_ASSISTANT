"""
simulate_answers.py
--------------------
Creates the main ML TRAINING DATASET (5000+ rows).

For every question in the question bank, we generate several simulated
student answers of different quality bands:
    - "excellent"  : very close paraphrase of the model answer (label ~ 90-100)
    - "good"       : covers most key ideas, worded differently   (label ~ 70-89)
    - "average"    : partially correct / missing pieces          (label ~ 45-69)
    - "poor"       : mostly wrong but on-topic                   (label ~ 20-44)
    - "irrelevant" : off-topic / gibberish / empty                (label ~ 0-19)

This mirrors how a real annotated dataset (question, student_answer, score)
would look if collected from actual students -- which is exactly the kind
of dataset an evaluation ML model needs to learn from.
"""

import pandas as pd
import random

random.seed(7)

NOISE_PHRASES = [
    "um basically", "so like", "I think", "if I remember correctly",
    "in simple words", "to put it simply", "basically speaking",
    "as far as I know", "honestly", "well",
]

FILLER_WRONG_ANSWERS = [
    "I did not study this topic properly.",
    "This is related to computers and programming somehow.",
    "I don't remember this concept clearly.",
    "It has something to do with data I think.",
    "This is used in software development in general.",
    "Not very sure, but it sounds like a technical term.",
]

IRRELEVANT_ANSWERS = [
    "I like pizza and football on weekends.",
    "My favorite color is blue.",
    "The weather has been nice lately.",
    "",
    "I don't know, skip this question.",
    "asdkj random text here nothing useful",
]


def degrade_text(text, keep_ratio):
    """Keep only a fraction of words from the model answer to simulate partial recall."""
    words = text.split()
    n_keep = max(1, int(len(words) * keep_ratio))
    kept = random.sample(words, min(n_keep, len(words)))
    # preserve rough order
    kept_in_order = [w for w in words if w in kept]
    return " ".join(kept_in_order)


def add_noise(text):
    if random.random() < 0.4:
        return f"{random.choice(NOISE_PHRASES)}, {text}"
    return text


def paraphrase_light(text):
    """Very light word-swap paraphrase to avoid literal duplicate of model_answer."""
    swaps = {
        "is a": "refers to a", "is the": "refers to the",
        "used to": "utilized to", "allows": "lets",
        "because": "since", "that": "which",
    }
    for a, b in swaps.items():
        if a in text and random.random() < 0.5:
            text = text.replace(a, b, 1)
            break
    return text


def generate_answer(model_answer, keywords, band):
    kw_list = [k.strip() for k in keywords.split(",")]

    if band == "excellent":
        text = paraphrase_light(model_answer)
        text = add_noise(text)
        score = random.randint(90, 100)

    elif band == "good":
        text = degrade_text(model_answer, keep_ratio=random.uniform(0.75, 0.9))
        text = paraphrase_light(text)
        text = add_noise(text)
        score = random.randint(70, 89)

    elif band == "average":
        text = degrade_text(model_answer, keep_ratio=random.uniform(0.4, 0.6))
        # ensure at least one keyword present for "average" plausibility
        if kw_list and kw_list[0] not in text:
            text = f"{text} {kw_list[0]}"
        text = add_noise(text)
        score = random.randint(45, 69)

    elif band == "poor":
        base = random.choice(FILLER_WRONG_ANSWERS)
        # sometimes sprinkle one keyword to make it "poor but on-topic"
        if random.random() < 0.5 and kw_list:
            base = f"{base} It might relate to {kw_list[-1]}."
        text = add_noise(base)
        score = random.randint(20, 44)

    else:  # irrelevant
        text = random.choice(IRRELEVANT_ANSWERS)
        score = random.randint(0, 19)

    return text, score


def score_to_label(score):
    if score >= 85:
        return "Excellent"
    elif score >= 65:
        return "Good"
    elif score >= 40:
        return "Average"
    else:
        return "Poor"


def build_training_dataset(question_bank_path, samples_per_question=20):
    qbank = pd.read_csv(question_bank_path)

    bands = (
        ["excellent"] * 4 +
        ["good"] * 6 +
        ["average"] * 5 +
        ["poor"] * 3 +
        ["irrelevant"] * 2
    )  # weighted mix summing to `samples_per_question`

    rows = []
    for _, row in qbank.iterrows():
        for band in bands:
            ans_text, score = generate_answer(row["model_answer"], row["keywords"], band)
            rows.append({
                "field": row["field"],
                "question": row["question"],
                "model_answer": row["model_answer"],
                "keywords": row["keywords"],
                "difficulty": row["difficulty"],
                "student_answer": ans_text,
                "score": score,
                "label": score_to_label(score),
            })

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = build_training_dataset(
        "/home/claude/exam_project/data/question_bank_raw.csv",
        samples_per_question=20,
    )
    print(f"Generated {len(df)} training rows")
    print(df["label"].value_counts())
    df.to_csv("/home/claude/exam_project/data/training_data_raw.csv", index=False)
    print("Saved to data/training_data_raw.csv")
