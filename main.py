import pandas as pd
from collections import Counter
import re

# -----------------------------
# LOAD DATASET
# -----------------------------

data = pd.read_csv("dataset.csv")

# -----------------------------
# PREPROCESSING
# -----------------------------

def preprocess(text):

    text = str(text)

    words = text.lower().split()

    stopwords = ['has', 'and', 'with', 'the']

    filtered = []

    for word in words:

        if word not in stopwords:

            filtered.append(word)

    return filtered

# Apply preprocessing
data['processed'] = data['text'].apply(preprocess)

print("\nPREPROCESSED DATA")
print("--------------------------------")

for i in range(len(data)):

    print(data['text'][i])

    print(data['processed'][i])

# -----------------------------
# LANGUAGE MODEL
# -----------------------------

all_tokens = []

for row in data['processed']:

    all_tokens.extend(row)

# Unigram
unigram = Counter(all_tokens)

print("\nUNIGRAM SAMPLE")
print("--------------------------------")

print(unigram.most_common(10))

# Bigram
bigrams = []

for row in data['processed']:

    for i in range(len(row)-1):

        bigrams.append((row[i], row[i+1]))

bigram_counter = Counter(bigrams)

print("\nBIGRAM SAMPLE")
print("--------------------------------")

print(bigram_counter.most_common(10))

# -----------------------------
# REGEX ANALYSIS
# -----------------------------

sample_text = data['text'][0].lower()

regex_result = {

    "fever": re.findall(r'fever', sample_text),

    "cough": re.findall(r'cough', sample_text),

    "pain": re.findall(r'pain', sample_text)
}

print("\nREGEX RESULT")
print("--------------------------------")

print(regex_result)

# -----------------------------
# SIMPLE POS TAGGING
# -----------------------------

tokens = preprocess(sample_text)

pos_tags = []

for token in tokens:

    pos_tags.append((token, 'NN'))

print("\nPOS TAGGING")
print("--------------------------------")

print(pos_tags)

# -----------------------------
# DISEASE PREDICTION
# -----------------------------

test_text = "patient has fever and cough"

print("\nDISEASE PREDICTION")
print("--------------------------------")

print("Input:", test_text)

if "fever" in test_text or "cough" in test_text:

    prediction = "Viral"

elif "pressure" in test_text or "diabetes" in test_text:

    prediction = "Chronic"

else:

    prediction = "Acute"

print("Prediction:", prediction)

# -----------------------------
# RETRIEVAL SYSTEM
# -----------------------------

print("\nRETRIEVAL RESULTS")
print("--------------------------------")

for doc in data['text']:

    if "fever" in doc.lower() or "cough" in doc.lower():

        print(doc)