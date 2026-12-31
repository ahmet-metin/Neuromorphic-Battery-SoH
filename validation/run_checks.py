"""Run offline result and bundle verification; stop on the first failure."""
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
for name in ("audit_results.py", "verify_predictions.py", "verify_bundles.py"):
    print(f"\n{name}", flush=True)
    subprocess.run([sys.executable,str(here/name)],check=True)
