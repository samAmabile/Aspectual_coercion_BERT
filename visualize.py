import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns
from pathlib import Path

#df = pd.read_pickle('models/metadata.pkl')
#embeddings = np.load('models/embeddings.npy')
#df = pd.read_pickle('models/proto_metadata.pkl')
#embeddings = np.load('models/proto_embeddings.npy')
#df = pd.read_pickle('models/brown_metadata.pkl')
#embeddings = np.load('models/brown_embeddings.npy')
df = pd.read_pickle('models/curated_metadata.pkl')
embeddings = np.load('models/curated_embeddings.npy')



pca = PCA(n_components=2)
reduced_vectors = pca.fit_transform(embeddings)

df['x'] = reduced_vectors[:, 0]
df['y'] = reduced_vectors[:, 1]

plt.figure(figsize=(12, 8))
sns.set_style("whitegrid")

scatter = sns.scatterplot(data=df,x='x',y='y',hue='label',style='category',s=100,alpha=0.7)

plt.title("Aspectual Coercion in Semantic Space")
plt.xlabel(f"Principal Component 1 ({pca.explained_variance_ratio_[0]:.2%} variance")
plt.ylabel(f"Principal Component 2 ({pca.explained_variance_ratio_[1]:.2%} variance")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
grouped = df.groupby(['category', 'label'])

stats = []
print("--- PCA Coordinates Analysis ---")
for (cat, lab), group in grouped:
    header = f"\nCategory: {cat} | Label: {lab}"
    print(header)
    delimiter = "-" * 30
    print(delimiter)
    stats.append(header)
    stats.append(delimiter)
    for index, row in group.iterrows():
        # Truncate text for readability
        clean_text = row['text'][:50] + "..." if len(row['text']) > 50 else row['text']
        to_file = f"({row['x']:.4f}, {row['y']:.4f}) -> {clean_text}"
        stats.append(to_file)
        print(to_file)

plt.tight_layout()
plt.savefig("data/curated_coercion_pca_plot.png")

#plt.show()

path = Path("data")
filename = "curated_stats.txt"
filepath = path / filename

content = '\n'.join(stats)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)

print(f"Stats saved to {str(filepath)}")



