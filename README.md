# Wikipedia Title Generation using Seq2Seq Models

A Sequence-to-Sequence (Seq2Seq) model built with PyTorch that generates titles for Wikipedia articles from their body text — framed as an extreme document summarization problem.

---

## Overview

The project implements a family of RNN-based Seq2Seq models trained to predict article titles from article bodies on a Wikipedia dataset. It progressively improves over a baseline model using:

- Pre-trained **GloVe embeddings**
- **Beam search** decoding

---

## Repository Structure

```
NLP/
├── taskA.ipynb               # Task A: Dataset loading & preprocessing pipeline
├── taskB.ipynb               # Task B: Seq2Seq model training, improvements & evaluation
└── .gitignore
```

> **Note:** The dataset files (`train.csv`, `test.csv`) and saved model checkpoints are **not** included in this repository.

## Dataset

The data is a CSV of Wikipedia articles with a `title` column (the target) and a `text` column (the article body). Splits used:

| Split | Articles |
|-------|----------|
| Train | 4,500 |
| Validation | 500 |
| Test | 100 |

Test results are therefore measured on only 100 articles.

---

## Task A — Data Preprocessing (`taskA.ipynb`)

Loads the Wikipedia CSV dataset and builds a clean text pipeline:

| Step | Description |
|------|-------------|
| Data used | 5,000 training articles (`random_state=42`) |
| Train/Val split | 4,500 for training, 500 for validation |
| Lowercasing | All text converted to lowercase |
| Non-ASCII removal | Removes characters outside the ASCII range |
| Punctuation removal | Strips all non-alphanumeric characters |
| Stopword removal | Filters common English stopwords via NLTK |
| Lemmatization | Reduces tokens to their base forms using `WordNetLemmatizer` |

Outputs three cleaned CSV files: `cleaned_train.csv`, `cleaned_val.csv`, `cleaned_test.csv`.

---

## Task B — Seq2Seq Models (`taskB.ipynb`)

### B1 — Baseline RNN Model

| Component | Description |
|-----------|-------------|
| `EncoderRNN` | Bidirectional GRU that maps token sequences to hidden embeddings |
| `DecoderRNN` | Unidirectional GRU that generates tokens step-by-step; uses teacher forcing during training |
| `Seq2seqRNN` | Wires encoder → decoder; stops at `<EOS>` or `max_new_tokens` |

**Vocabulary:** Only tokens appearing in ≥ 1% of training samples are retained; others are replaced with `<UNK>`.

### B2 — Model Improvements

| Improvement | Description |
|-------------|-------------|
| **GloVe Embeddings** | Pre-trained Wikipedia 6B vectors (300-d) loaded via `load_embeddings()` |
| **Beam Search** | Width-3 beam search replaces greedy decoding at inference time |

---

## Results

### ROUGE & Accuracy Scores (test set)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Accuracy |
|-------|---------|---------|---------|----------|
| Base RNN (greedy) | 0.509 | 0.206 | 0.509 | 0.230 |
| + GloVe | 0.492 | 0.179 | 0.492 | 0.190 |
| + Beam Search | **0.527** | **0.208** | **0.527** | **0.230** |

### Training Time

| Model | Time (s) |
|-------|----------|
| Base RNN | 131.4 |
| + GloVe | 124.1 |
| + Beam Search | 222.9 |

---

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Embedding dimension | 300 |
| Hidden dimension | 300 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Epochs | 15 |
| Beam width | 3 |

---

## Key Findings

- **Beam search** gave the highest ROUGE-1 (0.527 vs 0.509 for greedy decoding), with ROUGE-2 and accuracy essentially unchanged. It increased training time because validation decoding runs every epoch.
- **GloVe embeddings** did not improve over the randomly initialised baseline in this setup.

---

## Dependencies

```
torch
pandas
numpy
nltk
rouge-score
matplotlib
```

Notebooks are designed to run on **Google Colab** with dataset files stored in Google Drive.

---

## Usage

1. Upload `train.csv` and `test.csv` to your Google Drive.
2. Run **`taskA.ipynb`** to preprocess the data and generate cleaned CSVs.
3. Run **`taskB.ipynb`** to train models and evaluate on the test set.
