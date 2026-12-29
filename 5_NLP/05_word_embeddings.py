"""Word similarity.

Uses spaCy's medium English model when it is installed. Otherwise a tiny
hand-set of vectors shows the same idea: dog and cat sit closer than dog and banana.
Downloading en_core_web_md is a stretch step, not the default.
"""

VECTORS = {
    "dog": [0.8, 0.7, 0.1],
    "cat": [0.75, 0.72, 0.15],
    "banana": [0.1, 0.2, 0.9],
}


def cosine(a, b):
    import numpy as np
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def fallback():
    words = list(VECTORS)
    print("spaCy en_core_web_md is not installed. Using a 3-number toy embedding.")
    for i, left in enumerate(words):
        for right in words[i + 1 :]:
            print(f"Similarity({left}, {right}) = {cosine(VECTORS[left], VECTORS[right]):.3f}")


def main():
    try:
        import spacy
        nlp = spacy.load("en_core_web_md")
    except Exception as exc:
        print("spaCy vectors unavailable:", type(exc).__name__)
        fallback()
        return
    tokens = nlp("dog cat banana")
    for token1 in tokens:
        for token2 in tokens:
            print(f"Similarity({token1.text}, {token2.text}) = {token1.similarity(token2):.3f}")


if __name__ == "__main__":
    main()
