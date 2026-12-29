# 5. Language

<img src="assets/hero.png" alt="A bar chart of hand-scored words" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/5_NLP/nlp_tutorials.ipynb)

About 60 minutes. Do [Section 2](../2_Supervised_ML/README.md) first. Notebook: [nlp_tutorials.ipynb](nlp_tutorials.ipynb).

You will tokenize a sentence, turn sentences into word counts, classify a sentence you write, and tell a feelings ruler apart from a downloaded sentiment model.

`03_sentiment_transformers.py` pins `distilbert-base-uncased-finetuned-sst-2-english` and skips cleanly if transformers is not installed. spaCy's `en_core_web_md` is not downloaded by default. `05_word_embeddings.py` uses a three-number toy until you install it.

<img src="assets/text_pipeline.png" alt="A sentence becomes tokens, then counts, then a guess" width="520"/>

Try this after the notebook. Warm-up: add a sentence of your own to the bag-of-words cell. Stretch: `python -m spacy download en_core_web_sm` and rerun the name tagger.

Next: [Section 6](../6_OpenCV/README.md).
