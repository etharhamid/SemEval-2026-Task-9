# SemEval-2026-Task-9

# SemEval 2026 Task 9: System for Online Polarization Detection

This repository contains the official implementation of our system for **SemEval 2026 Task 9: Detect and Characterize Polarization in Online Media**. We provide solutions for all three subtasks across both **English** and **Arabic** tracks.

## 📂 Repository Structure

The code is organized into Jupyter Notebooks, separated by language (`eng` for English, `arb` for Arabic) and subtask.

| File Name | Language | Subtask | Description |
| :--- | :---: | :---: | :--- |
| `eng_Task1.ipynb` | English | 1 | Binary Polarization Detection using **DeBERTa-v3** + Adversarial Training (FGM). |
| `eng_Task2.ipynb` | English | 2 | Polarization Categorization (Multi-label) using **Twitter-RoBERTa-Hate**. |
| `eng_Task3.ipynb` | English | 3 | Manifestation Identification (Multi-label) using **Twitter-RoBERTa-Hate**. |
| `arb_Task1.ipynb` | Arabic | 1 | Binary Polarization Detection using **MARBERT**. |
| `arb_Task2.ipynb` | Arabic | 2 | Polarization Categorization (Multi-label) using **MARBERTv2**. |
| `arb_Task3.ipynb` | Arabic | 3 | Manifestation Identification (Multi-label) using **MARBERT** with Class Weights. |

## 🚀 Methodology

Our approach utilizes a unified framework focusing on **Domain-Adaptive Pre-training** and **Cost-Sensitive Learning**.

### Key Techniques
* **Models:** We leverage domain-specific transformers:
    * **English:** `microsoft/deberta-v3-base` and `cardiffnlp/twitter-roberta-base-hate`.
    * **Arabic:** `UBC-NLP/MARBERT` and `UBC-NLP/MARBERTv2` to handle dialectal variations.
* **Optimization:**
    * **Weighted Cross-Entropy Loss:** To handle extreme class imbalance (e.g., rare "Invalidation" classes).
    * **Adversarial Training (FGM):** Applied to English Subtask 1 to improve robustness against entity-specific overfitting.
    * **Dynamic Thresholding:** Post-hoc calibration of decision boundaries ($\tau$) to maximize F1 scores for multi-label tasks.
