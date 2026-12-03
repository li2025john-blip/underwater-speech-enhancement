"""Frozen Whisper transcription with the fixed CLAUDE.md evaluation settings (shared by QA and
evaluation, so every method is transcribed identically)."""
import numpy as np

_MODEL = {}


def whisper_model(cfg):
    """The process-wide Whisper model (loaded once; shared by transcription and the P1a loss)."""
    import torch
    import whisper

    if "model" not in _MODEL:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL.update(model=whisper.load_model(cfg["whisper"]["model"], device=dev), fp16=dev == "cuda")
    return _MODEL["model"]


def transcribe(audios, cfg):
    """Transcribe 16 kHz mono float arrays: small.en, temperature 0, en, no previous-text context."""
    import torch
    import whisper

    wc = cfg["whisper"]
    whisper_model(cfg)
    out = []
    for a in audios:
        r = _MODEL["model"].transcribe(np.asarray(a, dtype=np.float32), temperature=wc["temperature"],
                                       language=wc["language"],
                                       condition_on_previous_text=wc["condition_on_previous_text"],
                                       fp16=_MODEL["fp16"])
        out.append(r["text"])
    return out
