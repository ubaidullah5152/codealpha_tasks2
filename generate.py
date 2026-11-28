"""Step 5: generate new music with the trained model and save it as MIDI."""
import argparse
import pickle
import random
from pathlib import Path

import numpy as np
from music21 import chord, instrument, note, stream
from tensorflow.keras.models import load_model

from data import SEQ_LEN, load_notes

BASE = Path(__file__).parent


def sample(probs, temperature):
    """Higher temperature = more random / creative music."""
    probs = np.log(np.asarray(probs, dtype="float64") + 1e-9) / temperature
    probs = np.exp(probs)
    probs /= probs.sum()
    return int(np.random.choice(len(probs), p=probs))


def generate_notes(model, vocab, length, temperature):
    note_to_int = {n: i for i, n in enumerate(vocab)}
    corpus_notes = [note_to_int[n] for n in load_notes()]
    start = random.randint(0, len(corpus_notes) - SEQ_LEN - 1)
    pattern = corpus_notes[start:start + SEQ_LEN]
    out = []
    for _ in range(length):
        pred = model.predict(np.array([pattern]), verbose=0)[0]
        idx = sample(pred, temperature)
        out.append(vocab[idx])
        pattern = pattern[1:] + [idx]
    return out


def to_midi(generated, path):
    """Convert note strings back to music21 objects and write a .mid file."""
    offset, elements = 0.0, []
    for token in generated:
        if "." in token or token.isdigit():          # chord
            chord_notes = []
            for n in token.split("."):
                nn = note.Note(int(n))
                nn.storedInstrument = instrument.Piano()
                chord_notes.append(nn)
            el = chord.Chord(chord_notes)
        else:                                        # single note
            el = note.Note(token)
            el.storedInstrument = instrument.Piano()
        el.offset = offset
        elements.append(el)
        offset += 0.5
    stream.Stream(elements).write("midi", fp=str(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=200, help="number of notes to generate")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--out", default="generated_music.mid")
    args = ap.parse_args()

    model = load_model(BASE / "music_model.keras")
    vocab = pickle.loads((BASE / "vocab.pkl").read_bytes())
    notes = generate_notes(model, vocab, args.length, args.temperature)
    to_midi(notes, args.out)
    print(f"Saved {args.out} - open it with VLC / Windows Media Player / any MIDI player.")
