# Wikipedia Title Generation using Seq2Seq Models

**Course:** Natural Language Processing (CS60075)  
**Assignment:** Assignment 2 — Seq2Seq Language Models  
**Roll No.:** `25CS60R32`

This project implements a Recurrent Neural Network (RNN)-based Sequence-to-Sequence (Seq2Seq) model that generates a title from the body of a Wikipedia article. The task can be viewed as an extreme document summarization problem.

The original assignment specification is included in this repository as `NLP-2026-Assignment2.pdf`.

## Repository contents

```text
.
├── CS60075_Assignment2_Fixed.ipynb  # Combined Task A and Task B notebook
├── NLP-2026-Assignment2.pdf         # Original assignment specification
├── README.md
└── .gitignore
```

The dataset, GloVe archive/vectors, and trained model checkpoints are not included. They are stored separately in Google Drive or downloaded when required.

## Dataset

The dataset contains Wikipedia article bodies and their corresponding titles:

- **Input:** article body (`text`)
- **Target:** article title (`title`)

The notebook selects 5,000 examples from the original training set and divides them into:

| Split | Number of articles |
|---|---:|
| Training | 4,500 |
| Validation | 500 |
| Test | 100 |

The validation set is held out from the selected 5,000 training examples. The provided test set is used for final evaluation.

## Task A — Dataset preprocessing

Task A loads the CSV files, selects the training subset, preprocesses the text and title fields, and saves:

- `cleaned_train.csv`
- `cleaned_val.csv`
- `cleaned_test.csv`

The implemented preprocessing steps are:

1. **Lowercasing** of article bodies and titles.
2. **Non-ASCII character removal**.
3. **Punctuation handling:** punctuation is removed from titles and ordinary punctuation is removed from article text. Sentence-ending marks (`.`, `!`, `?`) are retained in article text as sentence boundaries for the hierarchical encoder; they are not treated as vocabulary tokens by the model.
4. **Stopword removal** from article bodies using the NLTK English stopword list. Stopwords are retained in titles so that target titles can preserve grammatical structure.
5. **Lemmatization** of article-body tokens using NLTK's `WordNetLemmatizer` (default noun lemmatization); tokens of length three or fewer are left unchanged.

The code uses a fixed random seed (`42`) for reproducible sampling and splitting. Rows with missing or empty text/title fields are removed.

## Task B — Seq2Seq RNN models

### Baseline model

The baseline consists of three main components:

- **`EncoderRNN`:** a bidirectional GRU that encodes the article body.
- **`DecoderRNN`:** a unidirectional GRU that generates the title token by token and maps decoder outputs to vocabulary logits.
- **`Seq2SeqRNN`:** connects the encoder and decoder. Teacher forcing is used during training. During inference, generation stops at the end-of-sequence token or the configured maximum output length.

The vocabulary is built from the training data using a 1% document-frequency threshold. Tokens outside the retained vocabulary are mapped to `<UNK>`.

### Model improvements

The notebook implements four improvements:

1. **GloVe embeddings:** initializes the encoder embedding layer with pretrained Wikipedia 6B, 300-dimensional GloVe vectors.
2. **Hierarchical encoder (`HierEncoderRNN`):** encodes each sentence at the word level, averages valid word-level outputs within each sentence, and processes sentence representations with a sentence-level GRU.
3. **Two-GRU decoder (`Decoder2RNN`):** uses two GRUs in the decoder, with the second GRU processing the first GRU's output.
4. **Beam search:** explores multiple candidate output sequences during inference. The configured beam width is 3.

### Experiment variants

Six configurations are evaluated:

| Variant | Configuration |
|---|---|
| 1 | Baseline Seq2Seq RNN with greedy decoding |
| 2 | Baseline + GloVe |
| 3 | Baseline + Hierarchical Encoder |
| 4 | Baseline + Decoder2RNN |
| 5 | Baseline + Beam Search |
| 6 | All improvements combined |

Beam search is an inference-time decoding strategy. The beam-search variant reuses the trained baseline model rather than training a separate set of weights.

## Training and evaluation

The notebook first performs hyperparameter selection for the baseline using the validation set. It tests:

- Learning rates: `0.001` and `0.0005`
- Batch sizes: `32` and `64`
- Tuning epochs: `5` per configuration

The best learning rate and batch size are then used for the six final configurations.

Main model settings include:

| Parameter | Value |
|---|---:|
| Embedding dimension | 300 |
| Hidden dimension | 300 |
| Main training epochs | 15 |
| Teacher-forcing ratio | 0.5 |
| Beam width | 3 |
| Maximum source tokens | 300 |
| Maximum title tokens | 20 |

Models are trained with Adam, negative log-likelihood loss, and gradient clipping. The best checkpoint during each training run is selected using validation ROUGE-L, with validation loss used to break ties.

### Metrics and generated outputs

The test set is evaluated using:

- ROUGE-1 F1
- ROUGE-2 F1
- ROUGE-L F1
- Exact-match accuracy

The notebook generates the metrics from the actual run and saves:

- `taskB_tuning.csv` — validation hyperparameter-tuning results
- `taskB_results.csv` — test metrics and timing for the six configurations
- `taskB_results.png` — comparison plot of the evaluation metrics

Numerical results are intentionally not hard-coded in this README. They should be taken from the generated `taskB_results.csv` after running the notebook, so the repository reports the results produced by the current code and runtime.

## Running the notebook

The combined notebook runs Task A followed by Task B.

1. Open `CS60075_Assignment2_Fixed.ipynb` in Google Colab.
2. Select a GPU runtime if one is available (`Runtime` → `Change runtime type`).
3. Run the notebook cells in order.
4. Authorize Google Drive access when prompted.
5. Task A downloads the dataset folder (which must be shared with access sufficient for the download), preprocesses the data, and writes the cleaned CSV files to `MyDrive/NLP_Assignment2/`.
6. Task B reads those cleaned files, builds the vocabulary, loads GloVe, trains the model variants, and evaluates them.

Task B depends on the three cleaned CSV files generated by Task A. If they already exist in the expected Google Drive folder, Task A does not need to be rerun, but the notebook's setup checks must still pass.

### GloVe dependency

The GloVe experiment uses the Stanford Wikipedia 6B embeddings and the 300-dimensional file `glove.6B.300d.txt`.

The notebook downloads `glove.6B.zip` if it is not already present in `MyDrive/NLP_Assignment2/`. If the Colab runtime has no network access, download the archive separately and place it in that folder. The notebook will extract the required vector file.

Official source: [Stanford GloVe](https://nlp.stanford.edu/projects/glove/).

## Dependencies

The notebook uses:

- Python
- PyTorch
- NumPy
- pandas
- NLTK
- Matplotlib
- `rouge-score`
- `gdown`

The notebook installs the required packages in its setup cells. NLTK stopwords and WordNet resources are also downloaded during Task A setup if they are not already available.

## Notes

- A GPU is recommended. Training all configurations can take considerable time and memory.
- The first run requires access to the dataset folder and, unless already cached, the GloVe archive and NLTK resources.
- The assignment specification is included in this repository for reference.
- Follow the course's academic-integrity and submission requirements when using or modifying this project.
