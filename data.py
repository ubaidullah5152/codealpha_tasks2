"""Step 1 & 2: collect MIDI data and preprocess it into note sequences (music21)."""
import glob
import pickle
from pathlib import Path

import numpy as np
from music21 import chord, converter, corpus, instrument, note

SEQ_LEN = 50
BASE = Path(__file__).parent
NOTES_FILE = BASE / "notes.pkl"


def _extract(stream_obj):
    """Turn a music21 score into a list of strings: 'C4' for notes, '0.4.7' for chords."""
    parts = instrument.partitionByInstrument(stream_obj)
    elements = parts.parts[0].recurse() if parts else stream_obj.flat.notes
    out = []
    for el in elements:
        if isinstance(el, note.Note):
            out.append(str(el.pitch))
        elif isinstance(el, chord.Chord):
            out.append(".".join(str(n) for n in el.normalOrder))
    return out


def load_notes(midi_dir=BASE / "midi_songs", max_corpus_files=40):
    """Use your own .mid files if present, otherwise the Bach chorales that ship with music21."""
    if NOTES_FILE.exists():
        return pickle.loads(NOTES_FILE.read_bytes())

    notes = []
    files = glob.glob(str(Path(midi_dir) / "*.mid")) + glob.glob(str(Path(midi_dir) / "*.midi"))
    if files:
        print(f"Parsing {len(files)} MIDI files from {midi_dir} ...")
        for f in files:
            try:
                notes += _extract(converter.parse(f))
            except Exception as exc:
                print("  skipped", f, exc)
    else:
        print(f"No MIDI files in {midi_dir}. Using Bach chorales (classical) from the music21 corpus ...")
        for i, path in enumerate(corpus.getComposer("bach")[:max_corpus_files]):
            try:
                notes += _extract(corpus.parse(path))
            except Exception as exc:
                print("  skipped", path, exc)
    if len(notes) < SEQ_LEN * 2:
        raise RuntimeError("Not enough notes found. Put some .mid files in the midi_songs folder.")
    NOTES_FILE.write_bytes(pickle.dumps(notes))
    print(f"Collected {len(notes)} notes/chords.")
    return notes


def build_sequences(notes, seq_len=SEQ_LEN):
    """Sliding window: 50 previous notes -> predict the next one."""
    vocab = sorted(set(notes))
    note_to_int = {n: i for i, n in enumerate(vocab)}
    X, y = [], []
    for i in range(len(notes) - seq_len):
        X.append([note_to_int[n] for n in notes[i:i + seq_len]])
        y.append(note_to_int[notes[i + seq_len]])
    return np.array(X), np.array(y), vocab
