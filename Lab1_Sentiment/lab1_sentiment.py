
# PUSL 3205 - Lab Sheet 1
# Sentiment Analysis Using Traditional Machine Learning

import os
import re
import zipfile
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. DOWNLOAD AND LOAD THE DATASET
# --------------------------------------------------

print("Downloading dataset...")

url = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"

response = requests.get(url)
response.raise_for_status()

with open("sentiment_dataset.zip", "wb") as file:
    file.write(response.content)

with zipfile.ZipFile("sentiment_dataset.zip", "r") as zip_ref:
    zip_ref.extractall("sentiment_dataset")

print("Dataset downloaded successfully!")

# Load all three datasets

files = [
    "amazon_cells_labelled.txt",
    "imdb_labelled.txt",
    "yelp_labelled.txt"
]

dataframes = []

for filename in files:
    filepath = os.path.join(
        "sentiment_dataset",
        "sentiment labelled sentences",
        filename
    )

    df = pd.read_csv(
        filepath,
        sep="\t",
        header=None,
        names=["text", "label"]
    )

    dataframes.append(df)

data = pd.concat(dataframes, ignore_index=True)

print("\nDataset loaded successfully!")
print(data.head())
print("\nDataset shape:", data.shape)
print("\nMissing values:\n", data.isnull().sum())

# --------------------------------------------------
# 2. TEXT PREPROCESSING
# --------------------------------------------------

def preprocess_text(text):

    text = text.lower()

    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


data["clean_text"] = data["text"].apply(preprocess_text)

print("\nOriginal and Preprocessed Text:")

print(data[["text", "clean_text"]].head(10))

# --------------------------------------------------
# 3. EXPLORE THE TEXT DATA
# --------------------------------------------------

print("\nPositive Examples:")

print(data[data["label"] == 1]["text"].head())

print("\nNegative Examples:")

print(data[data["label"] == 0]["text"].head())

# Class distribution

sns.countplot(x="label", data=data)

plt.title("Positive and Negative Sentiment Distribution")
plt.xlabel("Sentiment (0 = Negative, 1 = Positive)")
plt.ylabel("Number of Reviews")
plt.show()

# Frequently occurring words

all_words = " ".join(data["clean_text"]).split()

word_counts = Counter(all_words)

print("\nMost Frequently Occurring Words:")

print(word_counts.most_common(20))

# Compare positive and negative words

positive_text = " ".join(
    data[data["label"] == 1]["clean_text"]
)

negative_text = " ".join(
    data[data["label"] == 0]["clean_text"]
)

positive_words = Counter(positive_text.split())
negative_words = Counter(negative_text.split())

print("\nMost Common Positive Words:")
print(positive_words.most_common(15))

print("\nMost Common Negative Words:")
print(negative_words.most_common(15))

# --------------------------------------------------
# 4. SPLIT THE DATASET
# --------------------------------------------------

X = data["clean_text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------------------------
# 5. CREATE BAG OF WORDS (BOW) REPRESENTATION
# --------------------------------------------------

vectorizer = CountVectorizer()

X_train_bow = vectorizer.fit_transform(X_train)

X_test_bow = vectorizer.transform(X_test)

print("\nBag of Words Representation Created!")

print("Training matrix shape:", X_train_bow.shape)
print("Testing matrix shape:", X_test_bow.shape)

# --------------------------------------------------
# 6. TRAIN MACHINE LEARNING MODEL
# --------------------------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train_bow, y_train)

print("\nLogistic Regression Model Trained Successfully!")

# --------------------------------------------------
# 7. EVALUATE MODEL PERFORMANCE
# --------------------------------------------------

y_pred = model.predict(X_test_bow)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

print("\nMODEL EVALUATION RESULTS")

print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))

print("\nClassification Report:")

print(classification_report(y_test, y_pred))

# Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.show()

# --------------------------------------------------
# 8. TEST WITH A NEW SENTENCE
# --------------------------------------------------

new_sentences = [
    "This product is amazing and I really love it",
    "The service was terrible and I am very disappointed",
    "The movie was enjoyable and fantastic",
    "I hate this product and it is very bad"
]

new_sentences_clean = [
    preprocess_text(sentence)
    for sentence in new_sentences
]

new_sentences_bow = vectorizer.transform(new_sentences_clean)

predictions = model.predict(new_sentences_bow)

print("\nNEW SENTENCE PREDICTIONS")

for sentence, prediction in zip(new_sentences, predictions):

    sentiment = "Positive" if prediction == 1 else "Negative"

    print("\nSentence:", sentence)
    print("Predicted Sentiment:", sentiment)

print("\nLAB SHEET 1 COMPLETED SUCCESSFULLY!")
