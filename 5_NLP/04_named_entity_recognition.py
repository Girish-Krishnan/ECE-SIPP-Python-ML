def main():
    sentence = "Apple was founded by Steve Jobs in California."
    try:
        import spacy
        from spacy.cli import download
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            download("en_core_web_sm")
            nlp = spacy.load("en_core_web_sm")
    except Exception as exc:
        print("spaCy model not available:", type(exc).__name__, exc)
        print("Would have tagged:", sentence)
        print("Install with: python -m spacy download en_core_web_sm")
        return

    doc = nlp(sentence)
    for ent in doc.ents:
        print(ent.text, ent.label_)


if __name__ == "__main__":
    main()
