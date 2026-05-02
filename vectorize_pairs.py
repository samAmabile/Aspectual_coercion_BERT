import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import pickle

# 1. Load Data
df = pd.read_csv("data/paired_aspect_dataset.csv")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Vectorize Bases and Targets separately
print("Vectorizing sentence pairs...")
base_embeddings = model.encode(df['base'].tolist())
target_embeddings = model.encode(df['target'].tolist())

# 3. Save as a unified object for the visualizer
results = {
    'metadata': df,
    'base_vecs': base_embeddings,
    'target_vecs': target_embeddings
}

with open('models/paired_results.pkl', 'wb') as f:
    pickle.dump(results, f)
print("Saved paired vectors to models/paired_results.pkl")
