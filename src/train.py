import os, json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

SEED, VOCAB_SIZE, MAX_LEN = 42, 10000, 250
tf.keras.utils.set_random_seed(SEED)

def main():
    os.makedirs("artifacts", exist_ok=True)
    (x_train,y_train),(x_test,y_test)=tf.keras.datasets.imdb.load_data(num_words=VOCAB_SIZE, seed=SEED)
    x_train=tf.keras.preprocessing.sequence.pad_sequences(x_train,maxlen=MAX_LEN,padding="post",truncating="post")
    x_test=tf.keras.preprocessing.sequence.pad_sequences(x_test,maxlen=MAX_LEN,padding="post",truncating="post")
    model=tf.keras.Sequential([
        tf.keras.layers.Input(shape=(MAX_LEN,)),
        tf.keras.layers.Embedding(VOCAB_SIZE,128,mask_zero=True),
        tf.keras.layers.LSTM(64,dropout=0.2),
        tf.keras.layers.Dense(32,activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1,activation="sigmoid")
    ])
    model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
    early=tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=2,restore_best_weights=True)
    history=model.fit(x_train,np.asarray(y_train),validation_split=0.2,epochs=5,batch_size=64,callbacks=[early])
    prob=model.predict(x_test,batch_size=64).ravel()
    pred=(prob>=0.5).astype(int)
    metrics={"accuracy":float(accuracy_score(y_test,pred)),
             "precision":float(precision_score(y_test,pred,zero_division=0)),
             "recall":float(recall_score(y_test,pred,zero_division=0)),
             "f1_score":float(f1_score(y_test,pred,zero_division=0)),
             "vocab_size":VOCAB_SIZE,"max_sequence_length":MAX_LEN,
             "embedding_dimension":128,"lstm_units":64,"epochs_trained":len(history.history["loss"])}
    print(classification_report(y_test,pred,target_names=["negative","positive"]))
    print(json.dumps(metrics,indent=2))
    model.save("artifacts/lstm_sentiment.keras")
    with open("artifacts/metrics.json","w") as f: json.dump(metrics,f,indent=2)
    ConfusionMatrixDisplay(confusion_matrix(y_test,pred),display_labels=["negative","positive"]).plot(cmap="Blues")
    plt.tight_layout(); plt.savefig("artifacts/confusion_matrix.png",dpi=160); plt.close()

if __name__=="__main__": main()
