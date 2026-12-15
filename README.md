# Quran Reciter AI (`Reciter_app1`)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://reciterapp1-csgsvwr9drfni7zilz2y9u.streamlit.app/)

**Live App:** [https://reciterapp1-csgsvwr9drfni7zilz2y9u.streamlit.app/](https://reciterapp1-csgsvwr9drfni7zilz2y9u.streamlit.app/)

A deep learning system and bilingual (Arabic / English) **Streamlit** web application for identifying **40 Quranic reciters and recitation styles** from audio recordings using 64-band log-Mel spectrograms and a compact 2D CNN.

---

## App Preview

![Home — Upload Recitation](assets/app_home.jpg)

| Identification Result | Audio Waveform & Mel Spectrogram |
| :---: | :---: |
| ![Identification Result](assets/app_result.jpg) | ![Waveform and Mel Spectrogram](assets/app_audio_analysis.jpg) |

| About & How It Works | Supported Reciters (40 Classes) |
| :---: | :---: |
| ![About Page](assets/app_about.jpg) | ![Supported Reciters](assets/app_reciters.jpg) |

---

## Key Features

- **40 Recitation Classes**: Trained on EveryAyah recordings across Surahs 1–11 (220,723 feature segments total), distinguishing both distinct reciters and styles (e.g., *Al-Husary* vs. *Al-Husary Mu'allim*, *AbdulBaset Murattal* vs. *AbdulBaset Mujawwad*).
- **Cross-Surah Generalization**: Evaluated by holding out entire surahs unseen during training and validation (`97.86%` test accuracy on Surahs 9 & 10; `97.03%` on Surahs 2 & 3).
- **Bilingual Web Interface (`app.py`)**:
  - Arabic (RTL) and English (LTR) UI with Dark and Light themes.
  - Bundled WOFF2 fonts (`Amiri`, `IBM Plex Sans Arabic`, `Cormorant Garamond`, `Inter`) for consistent offline rendering.
  - Supports `WAV` and `MP3` uploads (up to 100 MB / 30 minutes).
  - Automatic silent-segment filtering, optional spectral-subtraction noise reduction, Top-3 reciter matches, confidence ring, waveform & Mel-spectrogram plots, and uncertainty rejection for low-confidence or inconsistent clips.
- **Robustness & Open-Set Evaluation (`EveryAyah_40_classes.ipynb`)**:
  - Short-audio evaluation (1 s – 4 s), Mel-domain & waveform noise stress tests (white & pink noise, 0–20 dB SNR), noise-augmented fine-tuning, open-set unknown-reciter detection (32 known vs. 8 held-out), and external MP3Quran evaluation.
- **External Fine-Tuning & Calibration (`external_eval_and_finetune.ipynb`)**:
  - Verify feature alignment, evaluate on external recordings (e.g., YouTube audio), optionally fine-tune, and write `models/calibration.json`.

---

## Quickstart

### 1. Install Dependencies

> Keep your existing CUDA build of PyTorch if you already have one installed.

```bash
pip install -r requirements.txt
```

### 2. Run the Web App

The trained cross-surah checkpoint (`models/cnn40_crosssurah_best.pt`) is already included in the repository.

```bash
streamlit run app.py
```

The app automatically loads the highest-priority checkpoint found in `models/`:
1. `cnn40_external_ft.pt` (optional fine-tuned checkpoint)
2. `cnn40_crosssurah_best.pt` (included default)
3. `cnn40_best.pt`

---

## Model & Preprocessing

| Component | Configuration |
|---|---|
| **Sample Rate** | `16,000 Hz` (mono) |
| **Segmentation** | Non-overlapping `4 s` windows (`64,000` samples); tails `< 2 s` dropped, `2–4 s` zero-padded |
| **Features** | `64`-band log-Mel spectrogram (`n_fft=1024`, `hop_length=256`, dB relative to max), shape `(64, 251)` |
| **Backbone** | 4 × `[Conv2d(3×3, pad=1) → BatchNorm2d → ReLU → MaxPool2d(2)]` (`1 → 32 → 64 → 128 → 256`) |
| **Classifier Head** | `AdaptiveAvgPool2d(1) → Flatten → Dropout(0.3) → Linear(256, 40)` |

---

## Experimental Results

Summary from [`reciter_project_40/table_summary.csv`](reciter_project_40/table_summary.csv) and [`reciter_project_40/results_extra_experiments.json`](reciter_project_40/results_extra_experiments.json):

| Experiment | Metric | Value |
|---|---|---|
| **Ayah split** (upper bound, same surahs across splits) | Test Accuracy | **99.76%** |
| **Cross-surah split** (`SURAH_SEED=0`, test Surahs 9, 10) | Test Accuracy / Macro F1 | **97.86%** / **0.9782** |
| **Cross-surah Exp. 1** (20 epochs, test Surahs 2, 3) | Test Accuracy / Macro F1 | **97.03%** / **0.9689** |
| **Mean-spectrum + Logistic Regression baseline** | Ayah Split / Cross-Surah | 97.53% / 94.18% |
| **Short Audio** (cross-surah model: 1 s / 2 s / 3 s / 4 s) | Test Accuracy | 90.98% / 96.16% / 97.46% / 97.86% |
| **Open-Set Detection** (32 known, 8 unknown reciters) | Closed-Set Acc / AUROC | 96.91% / 0.9355 |
| **Open-Set Operating Point** (5% known-val threshold) | Known Accepted / Unknown Rejected | 95.31% / 64.00% |
| **External MP3Quran** (main, duplicates removed) | Segment Acc / File Acc | 57.67% / 66.67% |
| **External MP3Quran** (all 34 covered classes) | Segment Acc / File Acc | 79.83% / 86.03% |

---

## Supported Reciters (40 Classes)

<details>
<summary>View all 40 supported recitation classes</summary>

1. `Minshawi_Murattal` — Muhammad Siddiq Al-Minshawi (Murattal)
2. `Alafasy` — Mishary Alafasy
3. `AbdulBaset_Murattal` — AbdulBaset AbdulSamad (Murattal)
4. `Husary` — Mahmoud Khalil Al-Husary
5. `Mahmoud_Ali_AlBanna` — Mahmoud Ali Al-Banna
6. `Tablawi` — Muhammad Mahmoud Al-Tablawi
7. `Sudais` — Abdurrahman As-Sudais
8. `Shuraym` — Saud Al-Shuraim
9. `Maher_AlMuaiqly` — Maher Al-Muaiqly
10. `Ghamadi` — Saad Al-Ghamdi
11. `Yasser_AlDosari` — Yasser Al-Dosari
12. `Hudhaify` — Ali Al-Hudhaify
13. `Shatri` — Abu Bakr Al-Shatri
14. `AbdulSamad` — AbdulSamad
15. `Ahmed_AlAjamy` — Ahmed Al-Ajamy
16. `Rifai` — Hani Al-Rifai
17. `Muhammad_Ayyoub` — Muhammad Ayyoub
18. `Salah_AlBudair` — Salah Al-Budair
19. `Abdullah_Basfar` — Abdullah Basfar
20. `Husary_Muallim` — Mahmoud Khalil Al-Husary (Mu'allim)
21. `Muhammad_Jibreel` — Muhammad Jibreel
22. `Parhizgar` — Shahriar Parhizgar
23. `Salah_Bukhatir` — Salah Bukhatir
24. `Muhsin_AlQasim` — Muhsin Al-Qasim
25. `Abdullah_AlJuhaynee` — Abdullah Al-Juhany
26. `Abdullah_Matroud` — Abdullah Al-Matroud
27. `Ahmed_Neana` — Ahmed Naina
28. `AbdulBaset_Mujawwad` — AbdulBaset AbdulSamad (Mujawwad)
29. `Khalefa_AlTunaiji` — Khalifa Al-Tunaiji
30. `Karim_Mansoori` — Karim Mansouri
31. `Khaalid_AlQahtaani` — Khalid Al-Qahtani
32. `Nasser_AlQatami` — Nasser Al-Qatami
33. `Ali_Hajjaj_AlSuesy` — Ali Hajjaj Al-Suwaisi
34. `Sahl_Yassin` — Sahl Yassin
35. `Aziz_Alili` — Aziz Alili
36. `Yaser_Salamah` — Yasser Salamah
37. `Akram_AlAlaqimy` — Akram Al-Alaqimi
38. `Ali_Jaber` — Ali Jaber
39. `Fares_Abbad` — Fares Abbad
40. `Ayman_Sowaid` — Ayman Suwaid

</details>

---

## Repository Structure

```text
Reciter_app1/
├── app.py                              # Bilingual Streamlit web application
├── requirements.txt                    # Python dependencies
├── assets/                             # App screenshots displayed in README
├── EveryAyah_40_classes.ipynb          # Main training, cross-surah, noise & open-set notebook
├── external_eval_and_finetune.ipynb    # External audio evaluation, fine-tuning & calibration
├── models/
│   └── cnn40_crosssurah_best.pt        # Default cross-surah 40-class checkpoint used by app.py
├── reciter/                            # App package (audio, model, prediction, i18n, names, fonts)
│   ├── audio.py
│   ├── config.py
│   ├── i18n.py
│   ├── model.py
│   ├── names.py
│   ├── predict.py
│   └── fonts/                          # Bundled WOFF2 fonts + SIL OFL licenses
└── reciter_project_40/                 # Experiment outputs, checkpoints, audits & figures
    ├── cnn40_best.pt                   # Ayah-split baseline checkpoint
    ├── cnn_openset_best.pt             # Open-set 32-class checkpoint
    ├── table_summary.csv               # Summary metrics table
    ├── results_extra_experiments.json  # Detailed experiment metrics
    ├── data_audit_*.csv                # Dataset statistics per reciter & surah
    ├── fig_*.png                       # Evaluation plots & confusion matrices
    └── experiment1_results/            # Cross-surah Exp. 1 report, config, curves & matrix
```

> **Note:** Large pre-extracted Mel feature files (`reciter_project_40/features/*.npz`), cached NumPy arrays (`experiment1_cache/`), and the full balanced dataset (`dataset_balanced_40.npz`) are excluded via `.gitignore` to keep the repository lightweight.

---

## Known Limitations

- **Noise sensitivity (without noise augmentation)**: Accuracy on the clean-trained cross-surah model drops sharply under additive noise (`23.42%` at 20 dB Mel-domain SNR; `20.78%` white / `35.21%` pink at 20 dB waveform SNR). Mixed clean+noisy fine-tuning recovers noisy performance (`90.33%` white / `75.18%` pink at 20 dB) while retaining `92.06%` clean accuracy.
- **Out-of-distribution / non-speech inputs**: High-confidence false positives can occur on pure noise or synthetic tones; unknown rejection relies on softmax confidence and segment-agreement thresholds (`reciter/predict.py`).
- **Audio formats**: The Streamlit app accepts `WAV` and `MP3` only (convert `M4A` or `WebM` beforehand).
- **External domain shift**: Recordings from different publishers/microphones/reverberation conditions show lower accuracy (`57.67%`–`79.83%` segment accuracy on MP3Quran) without external fine-tuning.
