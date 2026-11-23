"""Reads the precomputed dashboard payload (model-data.js, analysis-data.js). Nothing here recomputes a model."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "dashboard/md-promo-site/dist"
MODEL_PREFIX = "window.MODEL_DATA = "
ANALYSIS_PREFIX = "window.PROMO_DATA = "


def _body(path: Path, prefix: str) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text.startswith(prefix):
        raise ValueError(f"{path.name} does not start with {prefix!r}")
    return text[len(prefix):].rstrip(";")


class Payload:
    def __init__(self, model: dict, analysis: dict, digest: str):
        self.model = model
        self.analysis = analysis
        self.meta = model["meta"]
        self.arms = list(model["arms"])
        self.items = {item["id"]: item for item in model["items"]}
        self._shares = self.meta.get("supplier_shares") or {}
        self._share_default = float(self.meta.get("supplier_share_default") or 0.0)
        # Content hash, so the same numbers always carry the same version whatever the checkout's line endings.
        self.data_version = f"{self.meta['decision_day']}-{digest[:10]}"

    def default_share(self, arm: str) -> float:
        """Supplier share used when the user gives none: the benefit's own measured share, else the common default.
        Same rule as compare.js `supplierShare` with an empty input."""
        return float(self._shares.get(arm, self._share_default))

    def goods_per_paid(self, arm: str) -> float:
        """Recorded quantity per paid unit of a benefit (free units of pre-settled gifts are goods the retailer
        buys). 1 when the payload does not carry it, which is the older all-units basis."""
        return float((self.meta.get("goods_per_paid") or {}).get(arm, 1.0))

    def few_items(self, arm: str) -> bool:
        """True when one product moves the benefit's overall lift by more than a fifth (the dashboard's
        "소수 상품에 민감" label). The type-level effect of such a benefit rests on a handful of products."""
        return bool(((self.model.get("influence") or {}).get(arm) or {}).get("sensitive"))

    def stock_per_paid(self, arm: str) -> float:
        """Units that leave the shelf per paid unit of a benefit: the recorded quantity plus the free units of
        post-settled gifts, which the POS does not record. 1 when the payload does not carry it."""
        return float((self.meta.get("stock_per_paid") or {}).get(arm, 1.0))

    @classmethod
    def from_dir(cls, directory: Path) -> "Payload":
        model = _body(directory / "model-data.js", MODEL_PREFIX)
        analysis = _body(directory / "analysis-data.js", ANALYSIS_PREFIX)
        digest = hashlib.sha256((model + analysis).encode("utf-8")).hexdigest()
        return cls(json.loads(model), json.loads(analysis), digest)

    @classmethod
    def from_dicts(cls, model: dict, analysis: dict) -> "Payload":
        text = json.dumps([model, analysis], ensure_ascii=False, sort_keys=True)
        return cls(model, analysis, hashlib.sha256(text.encode("utf-8")).hexdigest())


_loaded: dict[str, tuple[tuple, Payload]] = {}


def load(directory: str | os.PathLike | None = None) -> Payload:
    """The payload in `directory`, re-read whenever its files change so a running server never serves numbers the
    dashboard no longer shows. A file caught half-written keeps the last good payload until the next call."""
    folder = Path(directory or os.environ.get("PAYLOAD_DIR") or DEFAULT_DIR).resolve()
    stamp = tuple((folder / name).stat().st_mtime_ns for name in ("model-data.js", "analysis-data.js"))
    cached = _loaded.get(str(folder))
    if cached and cached[0] == stamp:
        return cached[1]
    try:
        payload = Payload.from_dir(folder)
    except (ValueError, KeyError, OSError):       # a JSON error is a ValueError
        if cached is None:
            raise
        return cached[1]
    _loaded[str(folder)] = (stamp, payload)
    return payload
