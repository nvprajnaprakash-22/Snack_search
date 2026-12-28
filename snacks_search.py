import re
import numpy as np
import pandas as pd

STOPWORDS = re.compile(r"^(?:with|mix|in|refreshing)$", re.IGNORECASE)


def tokenize(text):
    words = [w.strip('"\'.,!?()[]{}').lower() for w in str(text).split()]
    return [w for w in words if w and not STOPWORDS.fullmatch(w)]


def build_vocab(descriptions):
    vocab = set()
    for desc in descriptions:
        vocab.update(tokenize(desc))
    return tuple(sorted(vocab))


def encode_text(text, vocab_tuple):
    vec = np.zeros(len(vocab_tuple), dtype=int)
    words = set(tokenize(text))
    for i, vocab_word in enumerate(vocab_tuple):
        if vocab_word in words:
            vec[i] = 1
    return vec


def search(query, matrix, vocab_tuple, df, top_k=3):
    query_vec = encode_text(query, vocab_tuple)
    scores = matrix @ query_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = df.iloc[top_indices].copy()
    results["score"] = scores[top_indices]
    return results


if __name__ == "__main__":
    df = pd.read_csv("snacks.csv")
    vocab = build_vocab(df["description"].tolist())
    matrix = np.array([encode_text(d, vocab) for d in df["description"]], dtype=int)

    req_desc = input("Enter description of wanted snacks: ").strip()
    res = search(req_desc, matrix, vocab, df)
    print(res)