from collections import Counter

def build_unigram(tokens):

    return Counter(tokens)

def build_bigram(tokens):

    bigrams = []

    for i in range(len(tokens)-1):

        bigrams.append((tokens[i], tokens[i+1]))

    return Counter(bigrams)


# TEST
tokens = ['patient', 'fever', 'cough', 'patient', 'fever']

print(build_unigram(tokens))

print(build_bigram(tokens))