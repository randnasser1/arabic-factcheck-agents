"""Download AraFacts (2024 update, ~18.6k claims; Sheikh Ali et al., WANLP 2021; CC BY-NC 4.0) into data/.

The dataset is not redistributed in this repository. See
https://gitlab.com/bigirqu/AraFacts for the license and citation.
"""

import pathlib
import urllib.request

URL = (
    "https://gitlab.com/api/v4/projects/bigirqu%2FAraFacts/repository/files/"
    "Dataset%2FAraFacts%202%2FAraFacts%202.csv/raw?ref=master"
)
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "AraFacts.csv"


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "arabic-factcheck-agents"})
    with urllib.request.urlopen(req, timeout=120) as r:
        OUT.write_bytes(r.read())
    print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
