import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import pickle
import os

#df = pd.read_csv("data/treebank_dataset.csv")
#df = pd.read_csv("data/proto_sents.csv")
#df = pd.read_csv("data/brown_dataset.csv")
#df = pd.read_csv("data/curated_dataset.csv")
df = pd.read_csv("data/paired_aspect_dataset.csv")


model = SentenceTransformer('all-MiniLM-L6-v2')

print(f"Vectorizing{len(df)} sentences...")

embeddings = model.encode(df['text'].tolist(), show_progress_bar=True)

os.makedirs('models', exist_ok=True)

np.save('models/paired_aspect_embeddings.npy', embeddings)

df.to_pickle('models/paired_aspect_metadata.pkl')

print("Analysis Complete. Embeddings saved to models/curated_embeddings.npy")
