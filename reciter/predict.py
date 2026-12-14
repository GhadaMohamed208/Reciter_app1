"""Segment-level inference, aggregation and the Uncertain decision."""
import json
from dataclasses import dataclass

import numpy as np
import torch

from . import audio, config as C


def thresholds(checkpoint_name: str) -> dict:
    """Calibrated thresholds for this exact checkpoint, else provisional defaults."""
    try:
        entry = json.loads(C.CALIBRATION_FILE.read_text())[checkpoint_name]
        return {**C.DEFAULT_THRESHOLDS, **entry, "calibrated": True}
    except (OSError, KeyError, ValueError):
        return {**C.DEFAULT_THRESHOLDS, "calibrated": False}


@torch.no_grad()
def logits_for(model, mels, mean, std, batch=32) -> np.ndarray:
    """mels: list of equally shaped (64, T) arrays."""
    out = []
    for i in range(0, len(mels), batch):
        xb = np.stack(mels[i:i + batch]).astype(np.float32)
        xb = torch.from_numpy((xb - mean) / (std + 1e-8)).unsqueeze(1)
        out.append(model(xb).numpy())
    return np.concatenate(out)


def softmax(z, temperature=1.0):
    z = z / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


@dataclass
class Result:
    probs: np.ndarray          # mean class probabilities, shape (40,)
    seg_probs: np.ndarray      # (n_segments, 40)
    starts: list               # start time of each analysed segment
    agreement: float           # share of segments voting for the winner
    duration: float
    skipped: int               # silent segments left out
    reasons: list              # why the result is uncertain (empty = accepted)

    @property
    def top(self):
        return int(self.probs.argmax())

    @property
    def confidence(self):
        return float(self.probs[self.top])

    @property
    def uncertain(self):
        return bool(self.reasons)

    def top3(self):
        return [(C.RECITERS[i], float(self.probs[i])) for i in self.probs.argsort()[::-1][:3]]


def predict(y, model, mean, std, th, use_denoise=False) -> Result:
    x = audio.denoise(y) if use_denoise else y
    all_segs = audio.segments(x)
    segs = audio.voiced(all_segs)
    if not segs:
        raise audio.AudioError("e_no_voice")
    seg_probs = softmax(logits_for(model, [audio.to_mel(s) for _, s in segs], mean, std), th["temperature"])
    probs = seg_probs.mean(axis=0)
    top = int(probs.argmax())
    agreement = float((seg_probs.argmax(axis=1) == top).mean())
    duration = len(y) / C.SR

    reasons = []               # (i18n key, parameters)
    if th["min_confidence"] > 1:
        reasons.append(("r_never", {}))
    elif probs[top] < th["min_confidence"]:
        reasons.append(("r_low", {"p": f"{probs[top]:.0%}", "t": f"{th['min_confidence']:.0%}"}))
    if agreement < th["min_agreement"]:
        reasons.append(("r_agree", {"p": f"{agreement:.0%}"}))
    if duration < C.MIN_SEG_SEC:
        reasons.append(("r_short", {}))
    if use_denoise:
        raw = predict(y, model, mean, std, th, use_denoise=False)
        if raw.top != top:
            reasons.append(("r_denoise", {}))
    return Result(probs, seg_probs, [t for t, _ in segs], agreement, duration,
                  len(all_segs) - len(segs), reasons)
