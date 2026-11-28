# CodeAlpha_MusicGenerationAI
**CodeAlpha AI Internship - Task 3: Music Generation with AI**

An LSTM (RNN) neural network learns patterns from classical MIDI music and composes new music.

## Pipeline
1. **Collect data** - put your own `.mid` files in `midi_songs/` (classical, jazz, ...).
   If the folder is empty, the Bach chorales bundled with `music21` are used automatically.
2. **Preprocess** (`data.py`) - `music21` extracts notes and chords as strings; sliding windows of
   50 notes are used to predict the next note.
3. **Model** (`train.py`) - Embedding -> 2x LSTM(256) -> Dropout -> Dense(softmax).
4. **Train** - `python train.py --epochs 30`
5. **Generate** (`generate.py`) - starts from a random seed pattern, samples the next note with a
   temperature setting, and converts the sequence back to a `.mid` file.

## Run
```bash
pip install -r requirements.txt
python train.py --epochs 30
python generate.py --length 200 --temperature 0.8   # creates generated_music.mid
```
Play `generated_music.mid` in VLC or any MIDI player. To get an audio file, convert it
with FluidSynth (`fluidsynth -ni soundfont.sf2 generated_music.mid -F out.wav`) or an online MIDI-to-MP3 converter.

Training takes a few minutes on CPU; more epochs / more MIDI files = better music.

## Run on Google Colab (no installation needed)
1. Go to https://colab.research.google.com and choose **File -> Upload notebook**, then select `Music_Generation_AI.ipynb`
   (or open it from this GitHub repo using the Colab "Open from GitHub" option).
2. Click **Runtime -> Run all**.
3. Choose a **T4 GPU** runtime for faster training. The generated `.mid` / `.wav` files can be downloaded from the last cells.
