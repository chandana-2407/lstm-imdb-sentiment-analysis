# LSTM-Based Sentiment Analysis on IMDb Reviews

## Project Overview

This project implements a deep learning-based sentiment analysis system using Long Short-Term Memory (LSTM) networks to classify IMDb movie reviews as positive or negative.

The model is trained on 50,000 IMDb movie reviews using TensorFlow and Keras. It uses text preprocessing, word embeddings, LSTM layers, and Early Stopping to learn sentiment patterns and evaluate classification performance.

## Objectives

- Build an LSTM-based sentiment classification model.
- Classify movie reviews into positive and negative sentiments.
- Evaluate model performance using standard classification metrics.
- Analyze training behavior and incorrectly classified reviews.
- Visualize model performance through evaluation plots.

## Dataset

- **Dataset:** IMDb Movie Reviews Dataset
- **Total Reviews:** 50,000
- **Training Reviews:** 25,000
- **Testing Reviews:** 25,000
- **Classes:** Positive and Negative

The dataset is loaded directly using `tf.keras.datasets.imdb` and automatically downloads when the training script runs for the first time.

## Technologies Used

- Python
- TensorFlow & Keras
- NumPy
- Matplotlib
- Scikit-learn
- LSTM (Deep Learning)
- Google Colab
- GitHub

## Model Architecture

The LSTM model consists of:

| Layer | Configuration |
|---|---|
| Input | Sequence length: 250 |
| Embedding | 128 dimensions |
| LSTM | 64 units, dropout 0.2 |
| Dense | 32 units, ReLU activation |
| Dropout | 0.3 |
| Output | 1 unit, Sigmoid activation |

### Model Configuration

- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Batch Size: 64
- Maximum Epochs: 5
- Vocabulary Size: 10,000
- Maximum Sequence Length: 250
- Validation Split: 20%

## Model Training and Optimization

- Applied sequence padding and truncation to standardize review lengths.
- Used a validation split of 20% during training.
- Implemented Early Stopping by monitoring validation loss.
- Configured patience to 2 epochs and restored the best model weights to reduce overfitting.

## Model Performance

The trained model achieved the following results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 85.10% |
| Precision | 87.56% |
| Recall | 81.84% |
| F1-Score | 84.60% |

**Training Details:**
- Epochs completed: 4
- Best validation loss: 0.3299
- Misclassified test reviews: 3,724

*Note: Results correspond to the training run documented for this project. Results may vary slightly across different environments.*

## Model Evaluation and Analysis

The project includes the following evaluation components:

1. **Confusion Matrix:** Evaluates correct and incorrect positive and negative predictions.
2. **Training vs Validation Loss:** Visualizes learning performance and helps identify potential overfitting.
3. **Classification Metrics:** Evaluates model performance using accuracy, precision, recall, and F1-score.
4. **Misclassified Review Analysis:** Saves incorrectly predicted reviews with actual sentiment, predicted sentiment, and prediction probability for further inspection.

## Project Structure

```text
lstm-imdb-sentiment-analysis/
│
├── artifacts/
│   ├── lstm_sentiment.keras
│   ├── metrics.json
│   ├── confusion_matrix.png
│   ├── training_validation_loss.png
│   └── misclassified_reviews.csv
│
├── src/
│   └── train.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/chandana-2407/lstm-imdb-sentiment-analysis.git
```

### 2. Navigate to the Project Folder

```bash
cd lstm-imdb-sentiment-analysis
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Training Script

```bash
python src/train.py
```

The IMDb dataset will be downloaded automatically when required. The trained model and evaluation outputs will be generated inside the `artifacts/` directory.

## Generated Artifacts

| File | Description |
|---|---|
| `lstm_sentiment.keras` | Saved trained LSTM model |
| `metrics.json` | Model evaluation metrics and training details |
| `confusion_matrix.png` | Confusion matrix visualization |
| `training_validation_loss.png` | Training and validation loss graph |
| `misclassified_reviews.csv` | Incorrectly classified review analysis |

## Key Learnings

- Understanding text preprocessing and sequence padding.
- Building and training LSTM-based deep learning models.
- Applying word embeddings for text representation.
- Evaluating binary classification models.
- Using Early Stopping to control overfitting.
- Analyzing model errors and communicating results through visualizations.

## Future Improvements

- Experiment with Bidirectional LSTM architectures.
- Build an interactive sentiment prediction application.
- Deploy the trained model using a web framework.
- Explore additional NLP techniques to improve classification performance.

## Author

**Hari Chandana Rayani**

GitHub: https://github.com/chandana-2407
