## Vector-Space Validation of Aspectual Coercion

This project utilizes high-dimensional vector space analysis (SBERT) to empirically validate the tenets of **Construction Grammar (CxG)**, specifically focusing on the **English Progressive Construction** and its ability to coerce stative and inchoative predicates.

### Project Overview
The core objective is to measure the "semantic force" exerted by a grammatical construction on a lexical root. By comparing naturalistic corpus data with curated lexical pairs, we demonstrate that the progressive construction behaves as a top-down mathematical operator, displacing verbs along a consistent aspectual axis.

### Dataset Hierarchy
The project analyzes language across three levels of pragmatic "noise":
1.  **Naturalistic Baseline:** Tokens extracted from the **Penn Treebank** and **Brown Corpus** to observe the interference of lexical polysemy and genre-specific pragmatics.
2.  **Prototypical Signal:** A curated set of 90 sentences (30 per category) generated to represent the "ideal" semantic clusters of Posture (Stative), Progressive Posture (Coerced), and Inchoative (Eventive) classes.
3.  **Experimental Pairs:** A set of 20 identical lexical pairs (Simple Present vs. Present Progressive) used to isolate the **Coercion Delta**—the precise vector displacement attributable solely to the construction.

### Key Metrics
The project measures two primary forces within the vector space:
* **Semantic Retention:** The similarity of a coerced sentence to its base form (measuring lexical persistence).
* **Aspectual Displacement:** The movement of a sentence toward the "Dynamic Pole" (measuring constructional success).

### Results Summary
Analysis identifies a consistent **"Up and Left"** vector shift (visualized via PCA) across diverse lexical roots. 

| Metric | Curated Pairs | Brown Corpus | Penn Treebank |
| :--- | :--- | :--- | :--- |
| **Avg. Retention** | **0.91** | **0.80** | **0.14** |
| **Avg. Displacement**| **0.45** | **0.68** | **0.14** |

### Findings
* **Effects of Progressive Operator:** The parallel shift resulting from progressive construction in paired data provides empirical evidence that constructions are independent carriers of meaning.
* **Aspectual Dilation:** Inchoative verbs show consistent distance from the punctual mean, mathematically representing the "stretching" of a punctual point into a durative process.
* **Subject-Construction Interaction:** Detected measurable differences in magnitude of coercion based on subject animacy, supporting usage-based models of cognitive semantics.s

### Technical Stack
* **Language:** Python 3.12
* **Models:** `sentence-transformers` (SBERT)
* **Analysis:** `NumPy`, `Pandas`, `SciPy` (Cosine Distance), `Scikit-Learn` (PCA)
* **Environment:** Linux (WSL/Ubuntu) with Neovim
