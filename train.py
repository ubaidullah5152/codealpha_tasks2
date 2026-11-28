"""Step 3 & 4: build and train an LSTM that learns note patterns."""
import argparse
import pickle
from pathlib import Path

from tensorflow.keras import layers, models

from data import SEQ_LEN, build_sequences, load_notes

BASE = Path(__file__).parent


def build_model(vocab_size):
    model = models.Sequential([
        layers.Input(shape=(SEQ_LEN,)),
        layers.Embedding(vocab_size, 64),
        layers.LSTM(256, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(256),
        layers.Dropout(0.3),
        layers.Dense(256, activation="relu"),
        layers.Dense(vocab_size, activation="softmax"),
    ])
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam")
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    notes = load_notes()
    X, y, vocab = build_sequences(notes)
    print(f"{len(X)} training sequences, vocabulary size {len(vocab)}")
    model = build_model(len(vocab))
    model.summary()
    model.fit(X, y, epochs=args.epochs, batch_size=args.batch, validation_split=0.1)
    model.save(BASE / "music_model.keras")
    (BASE / "vocab.pkl").write_bytes(pickle.dumps(vocab))
    print("Saved music_model.keras and vocab.pkl. Now run: python generate.py")
