import pandas as pd
import os

def curate_dataset():
    data = []

    # 1. POSTURE PRESENT (Stative - The "Baseline")
    # Focus: Inanimate subjects, enduring location, no change.
    p_present = [
        "The red barn stands near the river.", "The lighthouse stands on the rocky coast.",
        "A large oak tree stands in the backyard.", "The skyscraper stands tall against the sky.",
        "The mountain range stands to the north.", "The piano sits in the corner of the room.",
        "The village sits at the foot of the hill.", "The teapot sits on the stove.",
        "The computer sits on the wooden desk.", "The heavy bowl sits on the shelf.",
        "A thick fog hangs over the valley.", "The chandelier hangs from the ceiling.",
        "The colorful painting hangs on the wall.", "The moss hangs from the tree branches.",
        "The wet laundry hangs on the line.", "The ladder leans against the garage.",
        "The bicycle leans against the brick wall.", "The broom leans in the corner.",
        "A shovel leans against the fence.", "The mirror leans on the mantel.",
        "The rug lies on the hardwood floor.", "The valley lies between two peaks.",
        "The old map lies on the table.", "A layer of snow lies on the field.",
        "The shadow lies across the path.", "The empty box sits in the hallway.",
        "The ancient ruins stand in the desert.", "The clock sits on the nightstand.",
        "The sculpture stands in the garden.", "The trophy sits on the mantelpiece."
    ]

    # 2. POSTURE PROGRESSIVE (Coerced - The "Activity")
    # Focus: Animate subjects, temporary maintenance of posture.
    p_progressive = [
        "The man is standing at the bus stop.", "The guard is standing by the vault.",
        "The teacher is standing at the chalkboard.", "The soldier is standing at attention.",
        "The performer is standing center stage.", "The woman is sitting on the park bench.",
        "The cat is sitting on the windowsill.", "The judge is sitting on the bench.",
        "The passengers are sitting in the lounge.", "The baby is sitting on the floor.",
        "The mechanic is leaning over the engine.", "The teenager is leaning against the locker.",
        "The coach is leaning on the dugout rail.", "The chef is leaning against the counter.",
        "The student is leaning back in the chair.", "The dog is lying on the porch.",
        "The patient is lying on the exam table.", "The swimmer is lying on the towel.",
        "The hiker is lying in the hammock.", "The lion is lying in the tall grass.",
        "The worker is hanging the banner now.", "The child is hanging from the monkey bars.",
        "The artist is hanging a new canvas.", "The gardener is hanging the flower pot.",
        "The athlete is resting on the sideline.", "The tired hiker is resting on a log.",
        "The bird is resting on the wire.", "The singer is leaning into the microphone.",
        "The traveler is sitting on their suitcase.", "The officer is standing near the car."
    ]

    # 3. INCHOATIVE / CHANGE OF STATE (The "Punctual" transition)
    # Focus: The moment of beginning or the transition.
    inchoative = [
        "Suddenly the glass broke into pieces.", "The train arrived at the station finally.",
        "The engine stopped without warning.", "The light exploded in a shower of sparks.",
        "The fragile vase fell off the table.", "The runners began the race at noon.",
        "The old man died peacefully in his sleep.", "The bubble popped instantly.",
        "The prisoner escaped during the night.", "The storm broke after a long silence.",
        "The guests arrived at the front door.", "The window cracked from the heat.",
        "The balloon burst when it touched the pin.", "The fire started in the kitchen.",
        "Suddenly he sat down in frustration.", "She stood up the moment he entered.",
        "The car stopped at the red light.", "The plane landed on the runway.",
        "The mirror shattered on the floor.", "The alarm went off at six.",
        "He suddenly realized the truth.", "The door slammed shut in the wind.",
        "The sun disappeared behind the clouds.", "The tree fell during the hurricane.",
        "The music ended abruptly.", "The ice melted in the sun.",
        "The game started with a whistle.", "The bomb exploded in the desert.",
        "The project failed after one week.", "The child woke up suddenly."
    ]

    for s in p_present: data.append({"text": s, "label": "present", "category": "posture"})
    for s in p_progressive: data.append({"text": s, "label": "progressive", "category": "posture"})
    for s in inchoative: data.append({"text": s, "label": "suddenly", "category": "inchoative"})

    df = pd.DataFrame(data)
    df.to_csv("data/curated_dataset.csv", index=False)
    print(f"Generated {len(df)} robust sentences.")

curate_dataset()
