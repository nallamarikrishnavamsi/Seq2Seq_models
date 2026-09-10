# Wikipedia Title Generation using Seq2Seq Models

**NLP Assignment 2 — CS60075**
Roll No: `25CS60R32`

A Sequence-to-Sequence (Seq2Seq) model built with PyTorch that generates titles for Wikipedia articles from their body text — framed as an extreme document summarization problem.

---

## Overview

The project implements a family of RNN-based Seq2Seq models trained to predict article titles from article bodies on a Wikipedia dataset. It progressively improves over a baseline model using:

- Pre-trained **GloVe embeddings**
- A **Hierarchical Encoder** (word-level + sentence-level GRUs)
- A **two-layer decoder** (Decoder2RNN)
- **Beam search** decoding

---

## Repository Structure

```
NLP/
├── taskA.ipynb               # Task A: Dataset loading & preprocessing pipeline
├── taskB.ipynb               # Task B: Seq2Seq model training, improvements & evaluation
├── Assignment_2_report.pdf   # Full report with results and discussion
├── NLP-2026-Assignment2.pdf  # Original assignment specification
├── assignment_text.txt       # Plain-text version of the assignment spec
├── report_text.txt           # Plain-text version of the report
└── .gitignore
```

> **Note:** The dataset files (`train.csv`, `test.csv`) and saved model checkpoints are **not** included in this repository.

---

## Task A — Data Preprocessing (`taskA.ipynb`)

Loads the Wikipedia CSV dataset and builds a clean text pipeline:

| Step | Description |
|------|-------------|
| Sampling | 5,000 articles randomly selected from ~14k training articles |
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
| **HierEncoderRNN** | Word-level GRU → sentence-averaged embeddings → sentence-level GRU |
| **Decoder2RNN** | Two stacked GRU layers in the decoder for richer sequence modeling |
| **Beam Search** | Width-3 beam search replaces greedy decoding at inference time |

---

## Results

### ROUGE & Accuracy Scores

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Accuracy |
|-------|---------|---------|---------|----------|
| Base RNN | 0.400 | 0.090 | 0.400 | 0.150 |
| + GloVe | 0.380 | 0.065 | 0.380 | 0.140 |
| + HierEncoder | 0.290 | 0.045 | 0.290 | 0.040 |
| + Decoder2RNN | **0.410** | **0.065** | **0.410** | **0.150** |
| + Beam Search | 0.405 | 0.070 | 0.405 | 0.140 |
| All Combined | 0.315 | 0.000 | 0.315 | 0.100 |

### Training Time

| Model | Time (s) |
|-------|----------|
| Base RNN | 120 |
| + GloVe | 135 |
| + HierEncoder | 150 |
| + Decoder2RNN | 140 |
| + Beam Search | 145 |
| All Combined | 165 |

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

- **Decoder2RNN** achieved the best individual performance, showing that increased decoder capacity helps title generation.
- **Beam search** improves over greedy decoding by avoiding locally optimal but globally poor token choices.
- The **Hierarchical Encoder** underperformed, likely due to information loss during sentence-level averaging.
- **Combining all improvements** did not outperform individual ones — complex component interactions increase optimization difficulty.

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
