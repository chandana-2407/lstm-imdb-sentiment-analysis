# IMDB Movie Review Sentiment Analysis using LSTM

## Project Overview

This project implements a deep learning model using Long Short-Term Memory (LSTM) networks to classify IMDB movie reviews as positive or negative.

The model uses TensorFlow and Keras to process text sequences, learn word representations, and predict the sentiment of movie reviews.

## Objectives

- Perform sentiment classification on movie reviews.
- Preprocess text data using tokenization and sequence padding.
- Build an LSTM-based deep learning model.
- Train and evaluate the model.
- Analyze model performance using evaluation metrics and a confusion matrix.

## Dataset

**Dataset:** IMDB Movie Reviews Dataset

- 50,000 movie reviews
- 25,000 training reviews
- 25,000 testing reviews
- Binary sentiment labels: Positive and Negative

The dataset is loaded directly using TensorFlow Keras:

`tf.keras.datasets.imdb.load_data()`

The dataset is not stored separately in this repository.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Scikit-learn
- Google Colab
- GitHub

## Model Architecture

The project uses the following neural network layers:

1. Input Layer
2. Embedding Layer – 128 dimensions
3. LSTM Layer – 64 units
4. Dense Layer – 32 units with ReLU activation
5. Dropout Layer – 0.3
6. Output Layer – 1 neuron with Sigmoid activation

## Data Preprocessing

- Loaded the IMDB dataset.
- Limited vocabulary size to 10,000 words.
- Applied sequence padding.
- Set maximum sequence length to 250.
- Used post-padding and post-truncation.

## Model Training

- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Batch Size: 64
- Maximum Epochs: 5
- Early Stopping based on validation loss
- Random Seed: 42

## Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification Report
- Confusion Matrix

### Results

| Metric | Score |
|---|---:|
| Accuracy | 85.10% |
| Precision | 87.56% |
| Recall | 81.84% |
| F1-score | 84.60% |

These results are from the current training run and may vary slightly across environments.

## Project Structure

```text
lstm-imdb-sentiment-analysis/
│
├── artifacts/
│   ├── lstm_sentiment.keras
│   ├── metrics.json
│   └── confusion_matrix.png
│
├── src/
│   └── train.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/chandana-2407/lstm-imdb-sentiment-analysis.git
```

### 2. Navigate to the Project Directory

```bash
cd lstm-imdb-sentiment-analysis
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Project

```bash
python src/train.py
```

The dataset will be downloaded automatically by TensorFlow Keras during the first execution.

## Generated Artifacts

| File | Description |
|---|---|
| `lstm_sentiment.keras` | Trained LSTM model |
| `metrics.json` | Model evaluation metrics |
| `confusion_matrix.png` | Confusion matrix visualization |

## Key Learnings

- Text preprocessing and sequence padding.
- Word embeddings and LSTM architecture.
- Deep learning model training.
- Binary sentiment classification.
- Model evaluation using classification metrics.
- Saving trained models using Keras.

## Future Improvements

- Build an interactive sentiment prediction application.
- Test the model with custom movie reviews.
- Experiment with Bidirectional LSTM.
- Deploy the model as a web application.

## Author

**Hari Chandana Rayani**

GitHub: https://github.com/chandana-2407
