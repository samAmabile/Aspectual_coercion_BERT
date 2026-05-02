import pandas as pd
import numpy as np
from scipy.spatial.distance import cosine

#df = pd.read_pickle('models/metadata.pkl')
#embeddings = np.load('models/embeddings.npy')


df = pd.read_pickle('models/brown_metadata.pkl')
embeddings = np.load('models/brown_embeddings.npy')

#df = pd.read_pickle('models/curated_metadata.pkl')
#embeddings = np.load('models/curated_embeddings.npy')


posture_pres_idx = df[(df['category'] == 'posture') & (df['label'] == 'present')].index
posture_prog_idx = df[(df['category'] == 'posture') & (df['label'] == 'progressive')].index
dynamic_pres_idx = df[(df['category'] == 'dynamic') & (df['label'] == 'present')].index


#for curated_metadata:
#posture_pres_idx = np.where((df['category'] == 'posture') & (df['label'] == 'present'))[0]
#posture_prog_idx = np.where((df['category'] == 'posture') & (df['label'] == 'progressive'))[0]
# Use 'inchoative' as the Dynamic baseline instead of 'dynamic'
#inchoative_idx = np.where(df['category'] == 'inchoative')[0]


centroid_post_pres = np.mean(embeddings[posture_pres_idx], axis=0)
centroid_post_prog = np.mean(embeddings[posture_prog_idx], axis=0)
centroid_dyn_pres = np.mean(embeddings[dynamic_pres_idx], axis=0)
#centroid_dyn_pres = np.mean(embeddings[inchoative_idx], axis=0)


sim_to_dynamic = 1 - cosine(centroid_post_prog, centroid_dyn_pres)
sim_to_stative = 1 - cosine(centroid_post_prog, centroid_post_pres)

print(f"Similarity of Progressive Posture to Inchoative (Dynamic) Baseline: {sim_to_dynamic:.4f}")
print(f"Similarity of Progressive Posture to Stative Baseline: {sim_to_stative:.4f}")

A = f"Similarity of Progressive Posture to Inchoative (Dynamic) Baseline: {sim_to_dynamic:.4f}"
B = f"Similarity of Progressive Posture to Stative Baseline: {sim_to_stative:.4f}"

content = A+'\n'+B

with open("data/penn_cosine.txt", 'w') as f:
    f.write(content)


