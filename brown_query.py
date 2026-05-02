import nltk
from nltk.corpus import brown
import pandas as pd
import re

nltk.download('brown')

def clean_text(text):
    text = text.replace('``', '"').replace("''", '"')
    text = text.replace('""', '"')
    
    text = text.replace(" n't", "n't").replace(" 's", "'s")
    text = text.replace(" .", ".").replace(" ,", ",").replace(" ?", "?")

    text = re.sub(r'"\s*(.*?)\s*"', r'"\1"', text)

    text = " ".join(text.split())
    text = text.strip()

    return text

def extract_brown_data(posture, dynamic, inchoative, categories=['fiction', 'romance']):
    data = []

    for category in categories:
        for tagged_sent in brown.tagged_sents(categories=category):
            sentence = " ".join([word for word, tag in tagged_sent])
            lower_words = [w.lower() for w, t in tagged_sent]

            if "suddenly" in lower_words:
                if any(v in lower_words for v in inchoative):
                    data.append({"text": sentence, "label": "suddenly", "category": "inchoative"})
                    continue

            for i in range(len(tagged_sent) - 1):
                word, tag = tagged_sent[i]
                next_word, next_tag = tagged_sent[i+1]
                word_l = word.lower()
                next_word_l = next_word.lower()

                if tag.startswith('BE') and next_tag == 'VBG':
                    if any(v in next_word_l for v in posture):
                        sentence = clean_text(sentence)
                        data.append({"text": sentence, "label": "progressive", "category": "posture"})
                        break
                    if any(v == next_word_l for v in dynamic):
                        sentence = clean_text(sentence)
                        data.append({"text": sentence, "label": "progressive", "category": "dynamic"})
                        break

                if tag.startswith('VB') and tag != 'VBG':
                    if any(v == word_l for v in posture):
                        if i > 0 and tagged_sent[i-1][1].startswith('BE'): continue
                        sentence = clean_text(sentence)
                        data.append({"text": sentence, "label": "present", "category": "posture"})
                        break
                    if any(v == word_l for v in dynamic):
                        if i > 0 and tagged_sent[i-1][1].startswith('BE'): continue
                        sentence = clean_text(sentence)
                        data.append({"text": sentence, "label": "present", "category": "dynamic"})
                        break


    return data



posture_verbs = ['sit', 'stand', 'lie', 'hang', 'lean', 'rest']
dynamic_verbs = ['run', 'walk', 'swim', 'eat', 'dance', 'build', 'drive']
inchoative_verbs = ['fall', 'break', 'arrive', 'die', 'lose', 'explode', 'stop']
brown_results = extract_brown_data(posture_verbs, dynamic_verbs, inchoative_verbs)

df = pd.DataFrame(brown_results)
df.to_csv("data/brown_dataset.csv", index=False)
