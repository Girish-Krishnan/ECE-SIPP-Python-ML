def main():
    try:
        from transformers import pipeline
        classifier = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
        )
    except Exception as exc:
        print("transformers model not available:", type(exc).__name__, exc)
        print("Offline stand-in: 'I love this' -> positive, 'this is terrible' -> negative")
        return
    text = "I love using transformers for NLP!"
    result = classifier(text)[0]
    print(f"Label: {result['label']}, score: {result['score']:.3f}")


if __name__ == "__main__":
    main()
