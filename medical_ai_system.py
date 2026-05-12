# ============================================================
# AI-BASED MEDICAL REPORT ANALYSIS & DIAGNOSIS SYSTEM
# ============================================================

# ============================================================
# IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import nltk
import re
import math

from collections import defaultdict, Counter

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.util import bigrams

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.feature_extraction.text import TfidfVectorizer

import matplotlib.pyplot as plt

# ============================================================
# DOWNLOAD NLTK PACKAGES
# ============================================================

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

# IMPORTANT FIX
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')

nltk.download('omw-1.4')

# ============================================================
# PROJECT TITLE
# ============================================================

print("=" * 80)
print("AI-BASED MEDICAL REPORT ANALYSIS & DIAGNOSIS SYSTEM")
print("=" * 80)

# ============================================================
# LOAD DATASET
# ============================================================

try:

    df = pd.read_csv("medical_reports.csv")

except:

    print("\nERROR: medical_reports.csv FILE NOT FOUND")
    print("Place dataset in same folder")
    exit()

# ============================================================
# CLEAN DATASET
# ============================================================

df = df.dropna(subset=['report'])

df['report'] = df['report'].astype(str)

print("\nDATASET LOADED SUCCESSFULLY")

print("TOTAL RECORDS:", len(df))

# ============================================================
# NLP PREPROCESSING
# ============================================================

stop_words = set(stopwords.words('english'))

lemmatizer = WordNetLemmatizer()

def preprocess(text):

    try:

        if pd.isna(text):

            return []

        text = str(text)

        text = text.lower()

        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

        tokens = word_tokenize(text)

        filtered = []

        for word in tokens:

            if word not in stop_words:

                lemma = lemmatizer.lemmatize(word)

                filtered.append(lemma)

        return filtered

    except:

        return []

# APPLY PREPROCESSING

df['tokens'] = df['report'].apply(preprocess)

print("\nPREPROCESSING COMPLETED")

# ============================================================
# SHOW SAMPLE TOKENS
# ============================================================

print("\nSAMPLE TOKENS")

for i in range(min(5, len(df))):

    print(df['tokens'].iloc[i])

# ============================================================
# LANGUAGE MODEL
# ============================================================

print("\n" + "=" * 80)
print("LANGUAGE MODEL")
print("=" * 80)

all_tokens = []

for row in df['tokens']:

    all_tokens.extend(row)

# UNIGRAM COUNTS

unigram_counts = Counter(all_tokens)

# BIGRAM COUNTS

bigram_counts = Counter(bigrams(all_tokens))

# VOCAB SIZE

vocab_size = len(unigram_counts)

print("\nVOCABULARY SIZE:", vocab_size)

# ============================================================
# BIGRAM PROBABILITY
# ============================================================

def bigram_probability(w1, w2):

    return (

        bigram_counts[(w1, w2)] + 1

    ) / (

        unigram_counts[w1] + vocab_size

    )

print("\nTOP BIGRAM PROBABILITIES")

sample_bigrams = list(bigram_counts.items())[:10]

for bg, count in sample_bigrams:

    prob = bigram_probability(bg[0], bg[1])

    print(bg, ":", round(prob, 4))

# ============================================================
# PERPLEXITY
# ============================================================

def calculate_perplexity(tokens):

    N = len(tokens)

    log_prob = 0

    for i in range(N - 1):

        prob = bigram_probability(tokens[i], tokens[i+1])

        log_prob += math.log(prob)

    perplexity = math.exp(-log_prob / N)

    return perplexity

sample_text = preprocess(

    "patient suffers severe chest pain and high blood pressure"

)

perplexity = calculate_perplexity(sample_text)

print("\nPERPLEXITY:", round(perplexity, 2))

# ============================================================
# REGEX ANALYSIS
# ============================================================

print("\n" + "=" * 80)
print("REGEX ANALYSIS")
print("=" * 80)

bp_pattern = r'\b\d{2,3}/\d{2,3}\b'

temp_pattern = r'\b\d{2,3}\s?F\b'

medical_id_pattern = r'MED\d{4}'

sample_report = """

Patient MED1001 has BP 140/90 and temperature 102F

"""

print("\nBLOOD PRESSURE DETECTED:")

print(re.findall(bp_pattern, sample_report))

print("\nTEMPERATURE DETECTED:")

print(re.findall(temp_pattern, sample_report))

print("\nMEDICAL IDs DETECTED:")

print(re.findall(medical_id_pattern, sample_report))

# ============================================================
# POS TAGGING
# ============================================================

print("\n" + "=" * 80)
print("POS TAGGING")
print("=" * 80)

sample_sentence = word_tokenize(

    "Patient suffers severe chest pain and breathing difficulty"

)

pos_tags = nltk.pos_tag(sample_sentence)

for tag in pos_tags:

    print(tag)

# ============================================================
# NAIVE BAYES CLASSIFIER
# ============================================================

print("\n" + "=" * 80)
print("NAIVE BAYES CLASSIFIER")
print("=" * 80)

X = df['report']

y = df['department']

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42

)

# ============================================================
# TRAINING
# ============================================================

class_word_counts = defaultdict(lambda: defaultdict(int))

class_counts = defaultdict(int)

total_words = defaultdict(int)

for text, label in zip(X_train, y_train):

    class_counts[label] += 1

    tokens = preprocess(text)

    for word in tokens:

        class_word_counts[label][word] += 1

        total_words[label] += 1

classes = list(class_counts.keys())

# ============================================================
# VOCABULARY
# ============================================================

vocabulary = set()

for label in classes:

    vocabulary.update(class_word_counts[label].keys())

vocab_size = len(vocabulary)

# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict(text):

    tokens = preprocess(text)

    scores = {}

    for label in classes:

        log_prob = math.log(class_counts[label])

        for word in tokens:

            word_freq = class_word_counts[label].get(word, 0)

            prob = (

                word_freq + 1

            ) / (

                total_words[label] + vocab_size

            )

            log_prob += math.log(prob)

        scores[label] = log_prob

    return max(scores, key=scores.get)

# ============================================================
# TESTING
# ============================================================

predictions = []

for text in X_test:

    predictions.append(predict(text))

# ============================================================
# EVALUATION
# ============================================================

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(

    y_test,
    predictions,
    average='weighted',
    zero_division=1

)

recall = recall_score(

    y_test,
    predictions,
    average='weighted',
    zero_division=1

)

f1 = f1_score(

    y_test,
    predictions,
    average='weighted',
    zero_division=1

)

print("\nMODEL EVALUATION")

print("-" * 50)

print("Accuracy :", round(accuracy, 4))

print("Precision:", round(precision, 4))

print("Recall   :", round(recall, 4))

print("F1 Score :", round(f1, 4))

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nCLASSIFICATION REPORT")

print(

    classification_report(

        y_test,
        predictions,
        zero_division=1

    )

)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, predictions)

print("\nCONFUSION MATRIX")

print(cm)

# ============================================================
# DISPLAY CONFUSION MATRIX
# ============================================================

plt.figure(figsize=(8, 6))

plt.imshow(cm)

plt.title("Confusion Matrix")

plt.colorbar()

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()

# ============================================================
# SENTIMENT ANALYSIS
# ============================================================

print("\n" + "=" * 80)
print("SENTIMENT ANALYSIS")
print("=" * 80)

positive_words = [

    'recovering',
    'stable',
    'normal',
    'improving'

]

negative_words = [

    'pain',
    'severe',
    'critical',
    'high',
    'abnormal'

]

def predict_sentiment(text):

    text = text.lower()

    pos_score = 0

    neg_score = 0

    words = text.split()

    for i, word in enumerate(words):

        if word in positive_words:

            pos_score += 1

        if word in negative_words:

            neg_score += 1

        # NEGATION HANDLING

        if word == "not":

            if i + 1 < len(words):

                next_word = words[i + 1]

                if next_word in positive_words:

                    neg_score += 2

    if pos_score > neg_score:

        return "Positive"

    elif neg_score > pos_score:

        return "Negative"

    else:

        return "Neutral"

sample = "patient not improving and severe chest pain"

print("\nSAMPLE TEXT:")

print(sample)

print("\nPREDICTED SENTIMENT:")

print(predict_sentiment(sample))

# ============================================================
# TF-IDF INFORMATION RETRIEVAL
# ============================================================

print("\n" + "=" * 80)
print("TF-IDF INFORMATION RETRIEVAL")
print("=" * 80)

documents = list(df['treatment'])

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)

def retrieve_documents(query):

    query_vector = vectorizer.transform([query])

    similarity = (

        tfidf_matrix * query_vector.T

    ).toarray()

    scores = similarity.flatten()

    ranked = np.argsort(scores)[::-1]

    return ranked[:5], scores

query = "blood pressure treatment"

top_docs, scores = retrieve_documents(query)

print("\nTOP RETRIEVED DOCUMENTS")

for idx in top_docs:

    print("\nTreatment:", documents[idx])

    print("Score:", round(scores[idx], 4))

# ============================================================
# BOOLEAN RETRIEVAL
# ============================================================

print("\n" + "=" * 80)
print("BOOLEAN RETRIEVAL")
print("=" * 80)

inverted_index = defaultdict(set)

for idx, text in enumerate(df['report']):

    words = preprocess(text)

    for word in words:

        inverted_index[word].add(idx)

def boolean_and(term1, term2):

    return inverted_index[term1].intersection(

        inverted_index[term2]

    )

print("\nQUERY: chest AND pain")

results = boolean_and('chest', 'pain')

print("\nMATCHING DOCUMENTS:")

print(results)

# ============================================================
# WORDNET QUERY EXPANSION
# ============================================================

print("\n" + "=" * 80)
print("WORDNET QUERY EXPANSION")
print("=" * 80)

def expand_query(word):

    synonyms = set()

    for syn in wordnet.synsets(word):

        for lemma in syn.lemmas():

            synonyms.add(lemma.name())

    return synonyms

expanded = expand_query("fever")

print("\nEXPANDED QUERY TERMS")

print(expanded)

# ============================================================
# FINAL END-TO-END DEMO
# ============================================================

print("\n" + "=" * 80)
print("FINAL END-TO-END DEMO")
print("=" * 80)

new_report = """

Patient suffers severe chest pain,
high blood pressure and breathing difficulty

"""

print("\nINPUT REPORT:")

print(new_report)

# PREPROCESS

tokens = preprocess(new_report)

print("\nTOKENS:")

print(tokens)

# PREDICT DISEASE

disease = predict(new_report)

print("\nPREDICTED DEPARTMENT:")

print(disease)

# SENTIMENT

sentiment = predict_sentiment(new_report)

print("\nPREDICTED SENTIMENT:")

print(sentiment)

# RETRIEVE DOCUMENTS

docs, scores = retrieve_documents(new_report)

print("\nTOP TREATMENT SUGGESTIONS")

for idx in docs:

    print("-", documents[idx])

print("\nSYSTEM EXECUTED SUCCESSFULLY")

print("=" * 80)