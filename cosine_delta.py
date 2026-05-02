import pickle
import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine

# Load the paired results
with open('models/paired_results.pkl', 'rb') as f:
    data = pickle.load(f)

df = data['metadata']
base_vecs = data['base_vecs']

# 1. Define the Dynamic Pole (Mean of Inchoative Bases)
inchoative_idx = df[df['category'] == 'inchoative'].index
dynamic_pole = np.mean(base_vecs[inchoative_idx], axis=0)

# 2. Calculate the BASE similarity (The starting point)
header = f"{'Category':<20} | {'Base Sim to Dynamic'}"
print(header)
delimiter = "-" * 45
print(delimiter)

stats = []
stats.append(header)
stats.append(delimiter)

for cat in df['category'].unique():
    idx = df[df['category'] == cat].index
    mean_base = np.mean(base_vecs[idx], axis=0)
    
    # Similarity of the BASE (Simple Present) to the Dynamic Pole
    sim_base_to_dyn = 1 - cosine(mean_base, dynamic_pole)
    line = f"{cat:<20} | {sim_base_to_dyn:.4f}"
    print(line)
    stats.append(line)

content = '\n'.join(stats)

with open("pairs_cosine_delta.txt", 'w') as f:
    f.write(content)



