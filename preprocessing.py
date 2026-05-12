import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download resources
nltk.download('punkt')
nltk.download('stopwords')

# Stopwords
stop_words = set(stopwords.words('english'))

# Preprocessing function
def preprocess(text):

    text = str(text)

    tokens = word_tokenize(text.lower())

    filtered = [
        word for word in tokens
        if word.isalpha() and word not in stop_words
    ]

    return filtered


# TEST
sample = "Patient has high fever and headache"

print(preprocess(sample))