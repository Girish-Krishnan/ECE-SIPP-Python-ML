# 5 · Language

<img src="assets/hero.png" alt="A bar chart of hand-scored words" width="520"/>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Girish-Krishnan/ECE-SIPP-Python-ML/blob/main/5_NLP/nlp_tutorials.ipynb)

| | |
| --- | --- |
| Difficulty | core |
| Time | about 60 minutes |
| Notebook | [nlp_tutorials.ipynb](nlp_tutorials.ipynb) |

**You will be able to**

- Tokenize a sentence. The notebook fetches the tokenizer data it needs.
- Turn sentences into word counts and classify a sentence you write.
- Know the difference between a feelings ruler and a downloaded sentiment model.

`03_sentiment_transformers.py` pins `distilbert-base-uncased-finetuned-sst-2-english` and skips cleanly if transformers is not installed. spaCy's `en_core_web_md` is not downloaded by default. `05_word_embeddings.py` uses a three-number toy until you install it.

## Try this

- `warm-up` — Add a sentence of your own to the bag-of-words cell.
- `stretch` — `python -m spacy download en_core_web_sm` and rerun the name tagger.
