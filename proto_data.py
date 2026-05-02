import pandas as pd
import os

data = []

# --- POSTURE PRESENT (The Stative Baseline) ---
posture_present = [
    "The ancient church stands on the hill.",
    "The statue stands in the center of the square.",
    "The village sits in a deep valley.",
    "The teapot sits on the kitchen counter.",
    "The ladder leans against the brick wall.",
    "The old book lies on the dusty shelf.",
    "A thick rug lies on the floor.",
    "The heavy mirror hangs above the fireplace.",
    "The fruit hangs from the low branches.",
    "The empty house stands at the end of the road."
]

# --- POSTURE PROGRESSIVE (The Coerced Activity) ---
posture_progressive = [
    "The man is standing on the street corner.",
    "The waiter is standing by the door.",
    "The student is sitting at the desk.",
    "The children are sitting in a circle.",
    "The painter is leaning against the fence.",
    "The cat is lying on the sunny rug.",
    "The patient is lying on the hospital bed.",
    "The worker is hanging the sign on the wall.",
    "The hiker is resting against the large rock.",
    "The guard is standing at the entrance."
]

# --- DYNAMIC PRESENT (The Activity Baseline) ---
dynamic_present = [
    "The athlete runs around the track.",
    "The commuters walk to the station.",
    "The swimmer swims across the pool.",
    "The chef builds a massive tower of cake.",
    "The carpenter builds a new wooden table.",
    "The driver drives the car down the highway.",
    "The children dance in the garden.",
    "The woman eats her lunch in the park.",
    "The boy kicks the ball over the fence.",
    "The students write in their notebooks."
]

# Combine into rows
for s in posture_present: data.append({"text": s, "label": "present", "category": "posture"})
for s in posture_progressive: data.append({"text": s, "label": "progressive", "category": "posture"})
for s in dynamic_present: data.append({"text": s, "label": "present", "category": "dynamic"})

df = pd.DataFrame(data)
os.makedirs('data', exist_ok=True)
df.to_csv("data/proto_sents.csv", index=False)

print(f"Generated {len(df)} prototypical sentences.")
