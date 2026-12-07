from pathlib import Path
from exmarket.wording import FORBIDDEN

def test_forbidden_wording_absent() -> None:
    root = Path(__file__).resolve().parents[1]
    files = [p for folder in ("app", "src") for p in (root / folder).rglob("*.py") if p.name != "wording.py"]
    text = "\n".join(p.read_text(encoding="utf-8").lower() for p in files)
    assert not [phrase for phrase in FORBIDDEN if phrase in text]
