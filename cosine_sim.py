import pickle
import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine

# 1. Load the paired results
with open('models/paired_results.pkl', 'rb') as f:
    data = pickle.load(f)

df = data['metadata']
base_vecs = data['base_vecs']
target_vecs = data['target_vecs']

# 2. We still need a "Dynamic Baseline" to measure movement TOWARD
# We can use the mean of our 'Inchoative' bases or a specific set of active verbs
# For consistency with your previous run, let's calculate the centroids by category
results = []

for cat in df['category'].unique():
    idx = df[df['category'] == cat].index
    
    # Category-specific centroids
    mean_base = np.mean(base_vecs[idx], axis=0)
    mean_target = np.mean(target_vecs[idx], axis=0)
    
    # Let's use the 'Inchoative' category as a proxy for the 'Dynamic/Punctual' pole
    # if we want to see how much the others move toward it.
    inchoative_idx = df[df['category'] == 'inchoative'].index
    dynamic_pole = np.mean(base_vecs[inchoative_idx], axis=0)

    # Calculate Similarities
    sim_to_base = 1 - cosine(mean_target, mean_base)
    sim_to_dynamic = 1 - cosine(mean_target, dynamic_pole)
    
    results.append({
        'Category': cat,
        'Sim to Self (Base)': sim_to_base,
        'Sim to Dynamic Pole': sim_to_dynamic
    })

# 3. Print the Hard Dataa
stats = []
header = f"{'Category':<20} | {'Retention (Sim to Base)':<25} | {'Coercion (Sim to Dynamic)'}"
delimiter = "-" * 80
stats.append(header)
stats.append(delimiter)
print(header)
print(delimiter)
for res in results:
    line = f"{res['Category']:<20} | {res['Sim to Self (Base)']:<25.4f} | {res['Sim to Dynamic Pole']:.4f}"
    print(line)
    stats.append(line)

filename = "data/pairs_cosine.txt"
content = '\n'.join(stats)

with open(filename, 'w') as f:
    f.write(content)

