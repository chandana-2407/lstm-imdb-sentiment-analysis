
import os
import json
import csv
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

SEED, VOCAB_SIZE, MAX_LEN = 42, 10000, 250

tf.keras.utils.set_random_seed(SEED)


def decode_review(sequence, reverse_word_index):
    words = [
        reverse_word_index.get(int(index), "?")
        for index in sequence
        if index != 0
    ]
    return " ".join(words)


def main():

    os.makedirs("artifacts", exist_ok=True)

    # 1. Load IMDb dataset
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.imdb.load_data(
            num_words=VOCAB_SIZE,
            seed=SEED
        )
    )

    # Prepare reverse word mapping for review decoding
    word_index = tf.keras.datasets.imdb.get_word_index()

    reverse_word_index = {
        index + 3: word
        for word, index in word_index.items()
    }

    reverse_word_index[0] = "<PAD>"
    reverse_word_index[1] = "<START>"
    reverse_word_index[2] = "<UNK>"
    reverse_word_index[3] = "<UNUSED>"

    # 2. Padding
    x_train = tf.keras.preprocessing.sequence.pad_sequences(
        x_train,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    x_test = tf.keras.preprocessing.sequence.pad_sequences(
        x_test,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    # 3. Build LSTM model
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(MAX_LEN,)),
        tf.keras.layers.Embedding(
            VOCAB_SIZE, 128, mask_zero=True
        ),
        tf.keras.layers.LSTM(64, dropout=0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # 4. Early Stopping
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )

    # 5. Train model
    history = model.fit(
        x_train,
        np.asarray(y_train),
        validation_split=0.2,
        epochs=5,
        batch_size=64,
        callbacks=[early]
    )

    # 6. Training vs Validation Loss Graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title("Training vs Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(
        "artifacts/training_validation_loss.png",
        dpi=160
    )
    plt.close()

    # 7. Model predictions
    prob = model.predict(
        x_test,
        batch_size=64
    ).ravel()

    pred = (prob >= 0.5).astype(int)

    # 8. Evaluation metrics
    metrics = {
        "accuracy": float(
            accuracy_score(y_test, pred)
        ),
        "precision": float(
            precision_score(y_test, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, pred, zero_division=0)
        ),
        "vocab_size": VOCAB_SIZE,
        "max_sequence_length": MAX_LEN,
        "embedding_dimension": 128,
        "lstm_units": 64,
        "epochs_trained": len(history.history["loss"]),
        "best_validation_loss": float(
            min(history.history["val_loss"])
        ),
        "early_stopping_monitor": "val_loss",
        "early_stopping_patience": 2
    }

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            pred,
            target_names=["negative", "positive"]
        )
    )

    print("\nModel Metrics:")
    print(json.dumps(metrics, indent=2))

    # 9. Save trained model
    model.save("artifacts/lstm_sentiment.keras")

    # 10. Save metrics
    with open(
        "artifacts/metrics.json",
        "w"
    ) as f:
        json.dump(metrics, f, indent=2)

    # 11. Confusion Matrix
    cm = confusion_matrix(y_test, pred)

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["negative", "positive"]
    ).plot(cmap="Blues")

    plt.title("LSTM Sentiment Analysis - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        "artifacts/confusion_matrix.png",
        dpi=160
    )

    plt.close()

    # 12. Misclassified Reviews Analysis
    misclassified_indices = np.where(pred != y_test)[0]

    with open(
        "artifacts/misclassified_reviews.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "review_index",
            "actual_sentiment",
            "predicted_sentiment",
            "predicted_probability",
            "review_text"
        ])

        for index in misclassified_indices:

            actual = (
                "positive" if y_test[index] == 1
                else "negative"
            )

            predicted = (
                "positive" if pred[index] == 1
                else "negative"
            )

            review_text = decode_review(
                x_test[index],
                reverse_word_index
            )

            writer.writerow([
                int(index),
                actual,
                predicted,
                float(prob[index]),
                review_text
            ])

    print(
        "\nMisclassified Reviews:",
        len(misclassified_indices)
    )

    print("\nAll artifacts saved successfully!")


if __name__ == "__main__":
    main()
