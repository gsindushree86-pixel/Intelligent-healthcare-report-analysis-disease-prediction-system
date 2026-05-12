import re
import nltk

nltk.download('averaged_perceptron_tagger')

def regex_patterns(text):

    fever = re.findall(r'fever', text.lower())

    cough = re.findall(r'cough', text.lower())

    pain = re.findall(r'pain', text.lower())

    return {
        "fever": fever,
        "cough": cough,
        "pain": pain
    }

def pos_tagging(tokens):

    return nltk.pos_tag(tokens)


# TEST
sample = "Patient has fever and cough"

print(regex_patterns(sample))

tokens = ['patient', 'fever', 'cough']

print(pos_tagging(tokens))