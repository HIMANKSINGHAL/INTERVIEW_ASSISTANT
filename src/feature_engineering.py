"""
feature_engineering.py
------------------------
Turns (model_answer, student_answer) text pairs into numeric features an
ML classifier can learn from:

  1. tfidf_cosine_sim   - cosine similarity between TF-IDF vectors of the
                           model answer and the student answer
  2. keyword_overlap    - fraction of expected keywords present in the answer
  3. length_ratio       - ratio of student answer length to model answer length
  4. word_count         - raw word count of the student answer (very short
                           answers are usually low quality)
  5. jaccard_sim        - Jaccard similarity of the word sets (captures
                           overlap independent of TF-IDF weighting)

These 5 features + a TF-IDF vectorizer are saved so the same pipeline can
be reused at inference time in the Streamlit app.
"""

import pandas as pd
import numpy as np
import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def tokenize(text):
    return set(re.findall(r"[a-z]+", str(text).lower()))


def build_features(df, vectorizer=None, fit=True):
    model_answers = df["model_answer"].astype(str).tolist()
    student_answers = df["student_answer"].astype(str).tolist()
    keywords_list = df["keywords"].astype(str).tolist()

    if fit:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
        vectorizer.fit(model_answers + student_answers)

    tfidf_cosine_sim = []
    jaccard_sim = []
    keyword_overlap = []
    length_ratio = []
    word_count = []

    for m_ans, s_ans, kws in zip(model_answers, student_answers, keywords_list):
        m_vec = vectorizer.transform([m_ans])
        s_vec = vectorizer.transform([s_ans])
        sim = cosine_similarity(m_vec, s_vec)[0][0]
        tfidf_cosine_sim.append(sim)

        m_tokens = tokenize(m_ans)
        s_tokens = tokenize(s_ans)
        union = m_tokens | s_tokens
        jac = len(m_tokens & s_tokens) / len(union) if union else 0.0
        jaccard_sim.append(jac)

        kw_list = [k.strip().lower() for k in kws.split(",") if k.strip()]
        s_lower = s_ans.lower()
        overlap = sum(1 for k in kw_list if k in s_lower) / len(kw_list) if kw_list else 0.0
        keyword_overlap.append(overlap)

        m_len = max(1, len(m_ans.split()))
        s_len = len(s_ans.split())
        length_ratio.append(min(s_len / m_len, 3.0))  # cap extreme ratios
        word_count.append(s_len)

    features = pd.DataFrame({
        "tfidf_cosine_sim": tfidf_cosine_sim,
        "jaccard_sim": jaccard_sim,
        "keyword_overlap": keyword_overlap,
        "length_ratio": length_ratio,
        "word_count": word_count,
    })

    return features, vectorizer


if __name__ == "__main__":
    df = pd.read_csv("/home/claude/exam_project/data/training_data_clean.csv")
    features, vectorizer = build_features(df, fit=True)

    features["label"] = df["label"].values
    features["score"] = df["score"].values

    print(features.describe())
    print(features["label"].value_counts())

    features.to_csv("/home/claude/exam_project/data/features.csv", index=False)
    with open("/home/claude/exam_project/models/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("Saved features to data/features.csv and vectorizer to models/tfidf_vectorizer.pkl")
