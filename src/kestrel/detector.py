"""The v5 3-model human-vs-AI ensemble (ModernBERT-base + DeBERTa-v3-large + RoBERTa-base).

Loads `human_detector_v5/` from https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5 (MIT; see
NOTICE) and scores like `SuperEnsembleV5.predict_p_human`: p_human = 0.40 MB + 0.35 DeBERTa + 0.25 RoBERTa.
Held-out AUC 92.6% on unseen authors. Weights are ~2.8 GB and load once per process (lazy).
"""

from __future__ import annotations

import threading
from pathlib import Path

from .config import DETECTOR_REPO

DB_BASE = "desklib/ai-text-detector-v1.01"
WEIGHTS = {"modernbert_base": 0.40, "deberta_v3_large": 0.35, "roberta_base": 0.25}


def detector_installed() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def weights_cached() -> bool:
    if not detector_installed():
        return False
    from huggingface_hub import try_to_load_from_cache

    hit = try_to_load_from_cache(DETECTOR_REPO, "human_detector_v5/deberta_v3_large/state_dict.pt")
    return isinstance(hit, str)


class Detector:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False

    def _load(self) -> None:
        import torch
        import torch.nn as nn
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        class DebertaMeanPoolDetector(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                try:
                    cfg = AutoConfig.from_pretrained(DB_BASE, local_files_only=True)
                except OSError:
                    cfg = AutoConfig.from_pretrained(DB_BASE)
                self.model = AutoModel.from_config(cfg)
                self.classifier = nn.Linear(cfg.hidden_size, 1)

            def forward(self, input_ids, attention_mask):
                h = self.model(input_ids=input_ids, attention_mask=attention_mask)[0]
                m = attention_mask.unsqueeze(-1).expand(h.size()).float()
                pooled = (h * m).sum(1) / torch.clamp(m.sum(1), min=1e-9)
                return self.classifier(pooled).view(-1)

        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        try:  # cached weights first, so scoring works offline and skips a network round trip
            snap = snapshot_download(
                DETECTOR_REPO, allow_patterns=["human_detector_v5/*"], local_files_only=True
            )
        except Exception:
            snap = snapshot_download(DETECTOR_REPO, allow_patterns=["human_detector_v5/*"])
        root = Path(snap) / "human_detector_v5"
        self.torch = torch
        self.device = device
        self.mb_tok = AutoTokenizer.from_pretrained(root / "modernbert_base")
        self.mb = (
            AutoModelForSequenceClassification.from_pretrained(root / "modernbert_base").to(device).eval()
        )
        self.rb_tok = AutoTokenizer.from_pretrained(root / "roberta_base")
        self.rb = AutoModelForSequenceClassification.from_pretrained(root / "roberta_base").to(device).eval()
        self.db_tok = AutoTokenizer.from_pretrained(root / "deberta_v3_large")
        db = DebertaMeanPoolDetector()
        db.load_state_dict(torch.load(root / "deberta_v3_large" / "state_dict.pt", map_location="cpu"))
        self.db = db.to(device).eval()
        self._loaded = True

    def _probs(self, model, tok, texts: list[str], batch: int, sigmoid: bool) -> list[float]:
        torch = self.torch
        out: list[float] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = tok(
                    texts[i : i + batch], padding=True, truncation=True, max_length=256, return_tensors="pt"
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                if sigmoid:
                    logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                    probs = torch.sigmoid(logits)
                else:
                    probs = torch.softmax(model(**enc).logits, dim=-1)[:, 1]
                out.extend(float(p) for p in probs.detach().cpu().tolist())
        return out

    def p_human(self, texts: list[str]) -> list[float]:
        """Probability each text was written by a person (0..1). Thread-safe; loads on first call."""
        if not texts:
            return []
        with self._lock:
            if not self._loaded:
                self._load()
            mb = self._probs(self.mb, self.mb_tok, texts, 24, sigmoid=False)
            rb = self._probs(self.rb, self.rb_tok, texts, 24, sigmoid=False)
            db = self._probs(self.db, self.db_tok, texts, 16, sigmoid=True)
        w = WEIGHTS
        return [
            round(w["modernbert_base"] * a + w["deberta_v3_large"] * c + w["roberta_base"] * b, 4)
            for a, b, c in zip(mb, rb, db, strict=True)
        ]
