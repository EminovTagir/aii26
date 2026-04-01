from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_COMPETITION = "cu-intro2ai-nlp-26"
DEFAULT_SEED = 42


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def data_raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def prepared(self) -> Path:
        return self.root / "artifacts" / "prepared"

    @property
    def oof(self) -> Path:
        return self.root / "artifacts" / "oof"

    @property
    def test_preds(self) -> Path:
        return self.root / "artifacts" / "test_preds"

    @property
    def submissions(self) -> Path:
        return self.root / "artifacts" / "submissions"

