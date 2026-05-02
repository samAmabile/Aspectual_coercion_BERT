import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import pandas as pd

# 1. Load data
with open('models/paired_results.pkl', 'rb') as f:
    data = pickle.load(f)

df = data['metadata']
base_vecs = data['base_vecs']
target_vecs = data['target_vecs']

# 2. PCA on all vectors combined to ensure they share the same space
all_vecs = np.vstack([base_vecs, target_vecs])
pca = PCA(n_components=2)
reduced = pca.fit_transform(all_vecs)

base_reduced = reduced[:len(df)]
target_reduced = reduced[len(df):]

# 3. Create Plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
colors = {'animate_posture': '#2ecc71', 'inanimate_posture': '#3498db', 'inchoative': '#e74c3c'}

# --- PLOT 1: Individual Pairwise Arrows ---
for i in range(len(df)):
    cat = df.iloc[i]['category']
    # Draw arrow from Base to Target
    ax1.annotate('', xy=target_reduced[i], xytext=base_reduced[i],
                 arrowprops=dict(arrowstyle='->', color=colors[cat], alpha=0.3))
    ax1.scatter(base_reduced[i,0], base_reduced[i,1], color='gray', s=10, alpha=0.5)

ax1.set_title("Individual Sentence Shifts (Base -> Progressive)")
ax1.set_xlabel("PC1 (Stasis vs. Activity)")

# --- PLOT 2: Aggregate Category Centroids ---
for cat in df['category'].unique():
    indices = df[df['category'] == cat].index
    
    # Calculate Mean of Bases and Mean of Targets
    mean_base = base_reduced[indices].mean(axis=0)
    mean_target = target_reduced[indices].mean(axis=0)
    
    # Draw large arrow for the category shift
    ax2.annotate('', xy=mean_target, xytext=mean_base,
                 arrowprops=dict(arrowstyle='fancy', color=colors[cat], mutation_scale=20))
    
    # Draw large "Target Circle"
    circle = plt.Circle(mean_target, 0.02, color=colors[cat], alpha=0.4, label=f"{cat} (Shifted)")
    ax2.add_patch(circle)
    ax2.scatter(mean_base[0], mean_base[1], color='black', marker='x', s=100)

ax2.set_title("Aggregate Category Shifts (Centroid Means)")
ax2.legend()

plt.tight_layout()
plt.savefig("data/aspect_shift_analysis.png")
print("Analysis saved to data/aspect_shift_analysis.png")

# --- PRINT NUMERICAL DATA ---
stats = []
header = f"\n{'Category':<20} | {'Base Sentence':<30} | {'Shift Mag':<10} | {'(Base X,Y) -> (Target X,Y)'}"
print(header)
delimiter = "-" * 110
print(delimiter)

stats.append(header)
stats.append(delimiter)

for cat in df['category'].unique():
    indices = df[df['category'] == cat].index
    category = f"\nCATEGORY: {cat.upper()}"
    stats.append(category)
    
    for i in indices:
        base_pt = base_reduced[i]
        target_pt = target_reduced[i]
        
        # Calculate Euclidean distance (magnitude of the shift)
        magnitude = np.linalg.norm(target_pt - base_pt)
        
        base_str = df.iloc[i]['base']
        # Truncate for clean printing
        base_print = (base_str[:27] + '..') if len(base_str) > 27 else base_str
        
        line = f"{'':<20} | {base_print:<30} | {magnitude:.4f}     | ({base_pt[0]:.3f}, {base_pt[1]:.3f}) -> ({target_pt[0]:.3f}, {target_pt[1]:.3f})"
        print(line)
        stats.append(line)

# Print Aggregate Summary

print(delimiter)
stats.append(delimiter)
summary = "PAIRED DATA SUMMARY"
stats.append(summary)
print(summary)
print(delimiter)
stats.append(delimiter)
for cat in df['category'].unique():
    indices = df[df['category'] == cat].index
    mean_base = base_reduced[indices].mean(axis=0)
    mean_target = target_reduced[indices].mean(axis=0)
    agg_magnitude = np.linalg.norm(mean_target - mean_base)
    mean_shift = f"{cat:<20}: Mean Shift Magnitude = {agg_magnitude:.4f}"
    print(mean_shift)
    stats.append(mean_shift)


filename = "data/paired_data_shift_stats.txt"
content = '\n'.join(stats)
with open(filename, 'w', encoding='utf-8') as f: 
    f.write(content)

print(f"Stats saved to {filename}")


