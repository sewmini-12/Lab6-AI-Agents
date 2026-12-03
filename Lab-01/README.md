# Lab 1 - Traditional sentiment classification

Use Python 3.12, create/activate a virtual environment, then:
```powershell
pip install -r requirements.txt
python solution.py
```
The script downloads all three UCI sentiment-labelled sources, cleans text,
compares original and cleaned samples, prints examples and frequent words by
class, and performs a seeded stratified 80/20 split. BOW and TF-IDF logistic
regression pipelines fit vocabulary only on training data. Both are included
because the topic names TF-IDF while task 5 explicitly asks for BOW.

Outputs: clean CSV, exploration JSON, prediction CSVs, confusion matrices and
accuracy/precision/recall/F1 JSON. Positive sentiment is class 1. Precision is
TP/(TP+FP); recall is TP/(TP+FN); F1 balances both. Accuracy is correct/total.
Duplicate clean texts are removed before splitting; contradictory labels are
excluded. No stopword removal is used, preserving negation words such as 'not'.
Frequent positive/negative words are descriptive, not universal sentiment rules.
Review `exploration.json` to discuss actual differences after running.

Limitations: punctuation cleaning can lose emphasis; bag-of-words loses ordering
and handles sarcasm poorly. Random in-domain evaluation does not establish
accuracy on other domains. The two example new sentences have no claimed score.

Dataset: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences
No dataset redistribution is included; it downloads at runtime.
