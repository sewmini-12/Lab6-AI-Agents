"""UCI sentiment: cleaning, exploration, BOW/TF-IDF, logistic regression."""
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
URL = 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip'

def clean(text):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z\s]', ' ', text.lower())).strip()

def main():
    out = ROOT / 'outputs'
    out.mkdir(exist_ok=True)
    rows = []
    with urlopen(URL, timeout=90) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for name in archive.namelist():
        if name.endswith('_labelled.txt') and '__MACOSX' not in name:
            for line in archive.read(name).decode('utf-8').splitlines():
                text, label = line.rsplit('\t', 1)
                rows.append((text, int(label), Path(name).name))
    df = pd.DataFrame(rows, columns=['text', 'label', 'source'])
    df['clean_text'] = df.text.map(clean)
    df = df[df.clean_text.ne('')]
    # Remove conflicting duplicate texts and deduplicate before splitting.
    conflicts = df.groupby('clean_text').label.nunique()
    df = df[~df.clean_text.isin(conflicts[conflicts > 1].index)]
    df = df.drop_duplicates('clean_text').reset_index(drop=True)
    print(df[['text', 'clean_text']].head().to_string(index=False))
    exploration = {}
    for label, name in [(0, 'negative'), (1, 'positive')]:
        subset = df[df.label == label]
        exploration[name] = {'examples': subset.text.head(3).tolist(),
                             'top_words': Counter(' '.join(subset.clean_text).split()).most_common(15)}
    print(json.dumps(exploration, indent=2))
    (out / 'exploration.json').write_text(json.dumps(exploration, indent=2))
    df.to_csv(out / 'cleaned.csv', index=False)
    train, test = train_test_split(df, test_size=.2, random_state=42, stratify=df.label)
    metrics = {}
    for name, vectorizer in [('BOW', CountVectorizer()), ('TFIDF', TfidfVectorizer())]:
        model = Pipeline([('vectorizer', vectorizer), ('classifier', LogisticRegression(max_iter=1000, random_state=42))])
        model.fit(train.clean_text, train.label)
        pred = model.predict(test.clean_text)
        metrics[name] = {'accuracy': accuracy_score(test.label, pred),
                         'precision': precision_score(test.label, pred, zero_division=0),
                         'recall': recall_score(test.label, pred, zero_division=0),
                         'f1': f1_score(test.label, pred, zero_division=0),
                         'train_size': len(train), 'test_size': len(test)}
        pd.DataFrame({'text': test.text, 'actual': test.label, 'predicted': pred}).to_csv(out / f'{name}_predictions.csv', index=False)
        ConfusionMatrixDisplay.from_predictions(test.label, pred, display_labels=['Negative', 'Positive'])
        plt.title(name)
        plt.savefig(out / f'{name}_confusion.png', bbox_inches='tight')
        plt.close()
        for sentence in ['The food was delicious and the service was excellent.', 'The product broke and customer service was terrible.']:
            print(name, sentence, '=>', ['Negative', 'Positive'][model.predict([clean(sentence)])[0]])
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
