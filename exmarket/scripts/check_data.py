from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "src"))
from exmarket.validation import run_checks
checks=run_checks()
for c in checks: print(("PASS" if c.ok else "FAIL"),c.name,"—",c.message)
raise SystemExit(0 if all(c.ok for c in checks) else 1)
