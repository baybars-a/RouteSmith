"""Put the repository root on sys.path so scripts can `import data.schema` etc.

Every script in scripts/ imports this first. Keeps the repo runnable with a bare
`python scripts/foo.py` and no packaging step, which is the right trade for a
research artifact -- one less thing between a reader and reproducing a number.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
