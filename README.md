# Intelligent Healthcare Report Analysis & Disease Prediction System

## Overview

The Intelligent Healthcare Report Analysis & Disease Prediction System is a Natural Language Processing (NLP) and Machine Learning based healthcare application developed to analyse patient medical reports and predict disease categories automatically from symptom descriptions.

The project processes healthcare-related textual data using preprocessing, language modelling, word analysis, Naive Bayes classification, sentiment analysis, and information retrieval techniques. The system predicts diseases such as Viral, Chronic, and Acute conditions based on patient symptoms and retrieves related healthcare suggestions efficiently.

This project demonstrates the practical implementation of NLP techniques in healthcare automation and intelligent medical report analysis systems.

---

# Features

- Healthcare text preprocessing
- Tokenization and stopword removal
- Unigram and Bigram Language Models
- Regex-based symptom extraction
- POS Tagging and word analysis
- Naive Bayes disease prediction
- Sentiment analysis
- TF-IDF Information Retrieval
- Boolean Retrieval System
- Query Expansion using WordNet
- Confusion Matrix and Evaluation Metrics
- End-to-End Healthcare NLP Pipeline

---

# Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Dataset handling |
| NumPy | Numerical operations |
| NLTK | NLP preprocessing |
| Scikit-learn | Machine Learning & Evaluation |
| Matplotlib | Visualization |
| Regex (re) | Pattern matching |
| TF-IDF | Information Retrieval |

---

# Project Structure

```text
project/
│
├── dataset.csv
├── medical_reports.csv
├── preprocessing.py
├── language_model.py
├── word_analysis.py
├── classifier.py
├── retrieval.py
├── main.py
├── medical_ai_system.py
└── README.md
```

---

# Dataset

The project uses healthcare datasets containing:
- Patient symptom descriptions
- Disease labels
- Treatment suggestions
- Healthcare report text

### Disease Categories
- Viral
- Chronic
- Acute

---

# Installation

## Clone Repository

```bash
git clone https://github.com/your-username/healthcare-nlp-project.git
```

---

# Install Required Libraries

```bash
pip install pandas
pip install numpy
pip install nltk
pip install scikit-learn
pip install matplotlib
```

---

# Download NLTK Packages

```python
import nltk

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
```

---

# Run Project

## Run Main System

```bash
python medical_ai_system.py
```

OR

```bash
python main.py
```

---

# Modules

## 1. Preprocessing
- Lowercase conversion
- Tokenization
- Stopword removal
- Text cleaning
- Negation handling

## 2. Language Model
- Unigram model
- Bigram model
- Add-One smoothing
- Perplexity calculation

## 3. Word Analysis
- Regular Expressions
- POS Tagging
- Lemmatization
- Morphological analysis

## 4. Disease Prediction
- Naive Bayes Classifier
- Viral disease prediction
- Chronic disease prediction
- Acute disease prediction

## 5. Information Retrieval
- TF-IDF ranking
- Boolean Retrieval
- Query Expansion
- Inverted Indexing

---

# Sample Output

```text
INPUT REPORT:
Patient suffers severe chest pain and fever

PREDICTED DISEASE:
Acute Disease

PREDICTED SENTIMENT:
Negative

TOP TREATMENT SUGGESTIONS:
- Blood pressure medication
- Chest pain treatment
```

---

# Evaluation Metrics

The system uses:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

# Applications

- Hospitals and Clinics
- Healthcare Chatbots
- Telemedicine Systems
- Medical Report Analysis
- Healthcare Decision Support Systems

---

# Future Enhancements

- Deep Learning based disease prediction
- Real-time hospital integration
- Voice-based symptom analysis
- Multilingual healthcare support
- Real-time patient monitoring

---

# References

- NLTK Documentation
- Scikit-learn Documentation
- Python Documentation
- Speech and Language Processing by Jurafsky & Martin
- NLP with Python by Steven Bird

---

# Author

Developed as an NLP Capstone Project for Healthcare Text Analysis and Disease Prediction.
