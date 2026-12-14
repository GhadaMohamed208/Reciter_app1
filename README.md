# Quran Reciter AI

Developer notes. Users see none of this in the app.

## Run
1. `pip install -r requirements.txt` (keep your existing CUDA build of PyTorch if you have one)
2. `models/cnn40_crosssurah_best.pt` is your trained checkpoint (already included)
3. `streamlit run app.py`

No checkpoint means no predictions. The app never uses placeholder or random weights.
Load only checkpoints you made yourself: they are Python pickle files.

## Test and improve on YouTube audio
Open `external_eval_and_finetune.ipynb` in this folder and follow it from the top.
It needs `jupyter` and your `features/` folder. It writes `models/calibration.json` and,
only if validation accuracy improves, `models/cnn40_external_ft.pt`, which the app then picks first.

## What matches training, and what does not
- Mel features: same as the notebook (16 kHz, n_fft 1024, hop 256, 64 mels, dB relative to max).
- Segments: 4 s, zero-padded, tail under 2 s dropped, as in `segs_of`.
- Added by the app: skipping silent segments, optional noise reduction (off by default), the 'could not be identified' rules.
- Not verified: the script that built the training features is not in the notebook.
  Section 1 of the evaluation notebook checks this.

Text is in `reciter/i18n.py`; fonts (SIL Open Font License) are in `reciter/fonts/`.

## Limits
- Accuracy on external recordings has not been measured.
- With your checkpoint, white noise, pink noise and a buzzing tone were each named a reciter with 83-99.6% confidence.
- Unknown detection relies on confidence and segment agreement. It will miss some outsiders.
- Only WAV and MP3 are accepted. Convert M4A or WebM first.
