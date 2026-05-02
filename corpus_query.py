import nltk
from nltk.corpus import treebank
from nltk.tree import Tree
from typing import List, Tuple
import pandas as pd
import os
import re

nltk.download('treebank')

def clean_noise(text): 

    text = re.sub(r'\*[\w\-\*]*', '', text)
    text = re.sub(r'\b0\b', '', text)

    text = text.replace('-LRB- ', '(').replace('-RRB- ', ')')
    text = text.replace('-LCB- ', '{').replace('-RCB- ', '}')

    text = text.replace('-LRB-', '(').replace('-RRB-', ')')
    text = text.replace('-LCB-', '{').replace('-RCB-', '}')
    
    text = text.replace('``````', '"').replace("''''''", '"')
    text = text.replace('``', '"').replace("''", '"')
    text = re.sub(r'"{2,}', '"', text)
    text = re.sub(r'\s+([,.?;:])', r'\1', text)
    text = re.sub(r'"\s+', '"', text)
    text = re.sub(r'\s+"', '"', text)
    text = re.sub(r'(\w)"', r'\1 "', text) # Space before opening
    text = re.sub(r'"(\w)', r'" \1', text) # Space after closing

    text = text.replace(' n\'t', "n't").replace(' \'s', "'s")
    text = re.sub(r'\s+', ' ', text).strip()
 
    return text

def clean_again(text):

    text = text.replace('“', '"').replace('”', '"')
    
    text = re.sub(r'"{2,}', '"', text)

    text = re.sub(r'"\s*(.*?)\s*"', r'"\1"', text)

    text = text.replace('"""', '"')
    

    return text

def collect_progressive(verbs: List[str]) -> Tuple[List[str], List[str]]:
    progressive = []
    present = []

    for tree in treebank.parsed_sents():
        tree: Tree = tree
        tagged_sent: List[Tuple[str, str]] = tree.pos()


        for i in range(len(tagged_sent) - 1):
            word, tag = tagged_sent[i]
            next_word, next_tag = tagged_sent[i+1]

            if tag in ['VBZ', 'VBP', 'VBD'] and word.lower() in ['is', 'are', 'was', 'were']:
                if next_tag == 'VBG' and any(v in next_word.lower() for v in verbs):
                    cleanish = clean_noise(" ".join(tree.leaves()))
                    clean_text = clean_again(cleanish)
                    progressive.append(clean_text)
                    break

            if tag in ['VBZ', 'VBP', 'VBD'] and any(v in word.lower() for v in verbs): 
                if i > 0 and tagged_sent[i-1][0].lower() in ['is', 'are', 'was', 'were']:
                    continue

                cleanish = clean_noise(" ".join(tree.leaves()))
                clean_text = clean_again(cleanish)
                present.append(clean_text)
                break


    return present, progressive

def collect_inchoative(verbs: List[str]) -> List[str]:

    inchoative = []

    for tree in treebank.parsed_sents():
        tree: Tree = tree
        tagged_sent: List[Tuple[str, str]] = tree.pos()
        sentence = " ".join(tree.leaves())

        has_suddenly = any(w.lower() == "suddenly" for w, t in tagged_sent)
        has_verb = any(any(v in w.lower() for v in verbs) for w, t in tagged_sent)

        if has_suddenly and has_verb:
            cleanish = clean_noise(sentence)
            clean_sent = clean_again(cleanish)
            inchoative.append(clean_sent)

    return inchoative




posture_verbs = ['sit', 'stand', 'lie', 'hang', 'lean', 'rest']
dynamic_verbs = ['run', 'walk', 'swim', 'eat', 'dance', 'build', 'drive']
inchoative_verbs = ['fall', 'break', 'arrive', 'die', 'lose']
posture_pres, posture_prog = collect_progressive(posture_verbs)
dynamic_pres, dynamic_prog = collect_progressive(dynamic_verbs)
inchoative = collect_inchoative(inchoative_verbs)

os.makedirs('data', exist_ok=True)

data_rows = []

for s in posture_pres:
    data_rows.append({"text": s, "label": "present", "category": "posture"})

for s in posture_prog:
    data_rows.append({"text": s, "label": "progressive", "category": "posture"})

for s in dynamic_pres:
    data_rows.append({"text": s, "label": "present", "category": "dynamic"})

for s in dynamic_prog:
    data_rows.append({"text": s, "label": "progressive", "category": "dynamic"})

for s in inchoative:
    data_rows.append({"text": s, "label": "suddenly", "category": "inchoative"})


df = pd.DataFrame(data_rows)

df = df.drop_duplicates(subset=['text'])

df.to_csv("data/treebank_dataset.csv", index=False)

print(f"Saved {len(df)} sentences to data/treebank_dataset.csv")









