import pandas as pd
import numpy as np
import re
import os
import urllib.request
import zipfile
import nltk
from nltk.corpus import stopwords
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Download necessary NLTK data silently
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# --- TASK 1: Download and load the dataset ---
print("--- TASK 1: Loading Dataset ---")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00331/sentiment%20labelled%20sentences.zip"
zip_path = "sentiment.zip"

if not os.path.exists("sentiment labelled sentences"):
    print("Downloading dataset from UCI...")
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(".")
    print("Download complete.")

# The dataset has 3 files (Amazon, IMDB, Yelp). Let's load and combine them.
filepaths = [
    "sentiment labelled sentences/amazon_cells_labelled.txt",
    "sentiment labelled sentences/imdb_labelled.txt",
    "sentiment labelled sentences/yelp_labelled.txt"
]

data = []
for fp in filepaths:
    if os.path.exists(fp):
        df_temp = pd.read_csv(fp, sep='\t', header=None, names=['text', 'label'])
        data.append(df_temp)

df = pd.concat(data, ignore_index=True)
print(f"Dataset loaded. Total rows: {len(df)}")

# --- TASK 2: Basic text preprocessing ---
print("\n--- TASK 2: Text Preprocessing ---")
def preprocess_text(text):
    text = text.lower() # Convert to lowercase
    text = re.sub(r'[^a-zA-Z\s]', '', text) # Remove punctuation and numbers
    text = re.sub(r'\s+', ' ', text).strip() # Remove extra whitespace
    return text

df['clean_text'] = df['text'].apply(preprocess_text)

# Compare original and preprocessed
print("Original vs Preprocessed (First 3 rows):")
for i in range(3):
    print(f"Original: {df['text'].iloc[i]}")
    print(f"Cleaned : {df['clean_text'].iloc[i]}\n")

# --- TASK 3: Explore the text data ---
print("--- TASK 3: Explore Text Data ---")
print("Positive Examples:")
print(df[df['label'] == 1]['clean_text'].head(3).tolist())
print("\nNegative Examples:")
print(df[df['label'] == 0]['clean_text'].head(3).tolist())

# Identify frequently occurring words
all_words = ' '.join(df['clean_text']).split()
freq_words = Counter(all_words).most_common(10)
print("\nTop 10 Most Frequent Words:")
for word, count in freq_words:
    print(f"{word}: {count}")

# --- TASK 4: Split the dataset ---
print("\n--- TASK 4: Splitting Data ---")
X = df['clean_text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training set size: {len(X_train)} | Testing set size: {len(X_test)}")

# --- TASK 5: Create BOW representation ---
print("\n--- TASK 5: Bag of Words (BOW) ---")
vectorizer = CountVectorizer()
X_train_bow = vectorizer.fit_transform(X_train)
X_test_bow = vectorizer.transform(X_test)
print(f"BOW Matrix shape (Train): {X_train_bow.shape}")

# --- TASK 6: Train an ML model ---
print("\n--- TASK 6: Training Model (Logistic Regression) ---")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_bow, y_train)
print("Model trained successfully.")

# --- TASK 7: Evaluate the model's performance ---
print("\n--- TASK 7: Evaluation ---")
y_pred = model.predict(X_test_bow)

print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score : {f1_score(y_test, y_pred):.4f}")
print("\nDetailed Classification Report:\n", classification_report(y_test, y_pred))

# --- TASK 8: Test with new sentence ---
print("--- TASK 8: Test with New Sentence ---")
new_sentences = [
    "This movie was absolutely fantastic and I loved every minute of it.",
    "I hated this product. It broke after two days and the service was terrible."
]

for sentence in new_sentences:
    clean_sentence = preprocess_text(sentence)
    bow_sentence = vectorizer.transform([clean_sentence])
    prediction = model.predict(bow_sentence)[0]
    
    sentiment = "Positive" if prediction == 1 else "Negative"
    print(f"\nSentence: '{sentence}'")
    print(f"Predicted Sentiment: {sentiment}")