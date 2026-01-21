import subprocess
import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

def is_port_available(port):
    try:
        subprocess.check_output(["lsof", "-i",f":{port}"], stderr=subprocess.STDOUT)
        return False
    except subprocess.CalledProcessError:
        return True

def find_port(start=5000, max=6000):
    for port in range(start, max + 1):
        if is_port_available(port):
            print(f"Fond port: {port}")
            return port
    print("no port available in range")
    return None

def text_cleaning(text):
    #special chars
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    #to lowercase
    text = text.lower()

    #lemmatize => reduce words to their base dictionary form(lemma) i/o -> valid words
    lemmatizer = WordNetLemmatizer()
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words
             if word not in stopwords.words('english')]
    
    return ' '.join(words)

PATTERN_INDICATORS = {
    'overly_absolute_claims': [
        r'\b(completely|cures?|100%|totally|absolutely|guaranteed|miracle)\b',
        r'\b(never|always|everyone|no one|impossible)\b'
    ],
    'urgency_manipulation': [
        r'\b(urgent|breaking|alert|warning|emergency|critical)\b',
        r'\b(act now|limited time|don\'t wait|immediately)\b'
    ],
    'conspiracy_patterns': [
        r'\b(they don\'t want you to know|mainstream media is lying|hidden truth)\b',
        r'\b(government cover-up|big pharma|suppressed information)\b'
    ],
    'emotional_manipulation': [
        r'\b(you won\'t believe|shocked|astonishing|unbelievable|mind-blowing)\b',
        r'\b(doctors hate this|they don\'t want you to know this)\b'
    ],
    'credible_indicators': [
        r'\b(according to (study|research)|peer-reviewed|clinical trial)\b',
        r'\b(published in|journal|university|research institute)\b',
        r'\b(preliminary findings|further research|limited evidence)\b',
        r'\b(statistically significant|confidence interval|p-value)\b'
    ]
}

