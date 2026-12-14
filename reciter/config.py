"""Constants copied from the training notebook (EveryAyah_40_classes.ipynb)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
CALIBRATION_FILE = MODELS_DIR / "calibration.json"

# Cell 3 - order defines the class ids. Do not reorder.
RECITERS = [
    'Minshawi_Murattal','Alafasy','AbdulBaset_Murattal','Husary',
    'Mahmoud_Ali_AlBanna','Tablawi','Sudais','Shuraym','Maher_AlMuaiqly',
    'Ghamadi','Yasser_AlDosari','Hudhaify','Shatri','AbdulSamad',
    'Ahmed_AlAjamy',
    'Rifai','Muhammad_Ayyoub','Salah_AlBudair','Abdullah_Basfar',
    'Husary_Muallim','Muhammad_Jibreel','Parhizgar','Salah_Bukhatir',
    'Muhsin_AlQasim','Abdullah_AlJuhaynee','Abdullah_Matroud','Ahmed_Neana',
    'AbdulBaset_Mujawwad','Khalefa_AlTunaiji','Karim_Mansoori',
    'Khaalid_AlQahtaani','Nasser_AlQatami','Ali_Hajjaj_AlSuesy',
    'Sahl_Yassin','Aziz_Alili','Yaser_Salamah','Akram_AlAlaqimy',
    'Ali_Jaber','Fares_Abbad','Ayman_Sowaid'
]

SR = 16000
SEG_SEC = 4
MIN_SEG_SEC = 2
SEG_LEN = SR * SEG_SEC
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 64

# App limits (not part of training)
MIN_AUDIO_SEC = 1.0
MAX_AUDIO_SEC = 30 * 60
MAX_FILE_MB = 100
SILENCE_DBFS = -55.0       # absolute level below which audio counts as silence
SILENCE_REL_DB = 35.0      # a segment this far below the loudest one is skipped

# Used only until the notebook writes models/calibration.json
DEFAULT_THRESHOLDS = {"temperature": 1.0, "min_confidence": 0.70, "min_agreement": 0.60}

CHECKPOINT_PREFERENCE = ["cnn40_external_ft.pt", "cnn40_crosssurah_best.pt", "cnn40_best.pt"]
