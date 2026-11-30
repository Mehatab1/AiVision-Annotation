"""
Download the optional SAM 3 weights into models/sam3/.

The weights are gated: accept Meta's licence at
https://huggingface.co/facebook/sam3, then log in with `hf auth login`
(or set HF_TOKEN) before running this script.
"""

import hashlib
import os
import sys

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from config import SAM3_DIR, SAM3_WEIGHTS  # noqa: E402

REPO = "facebook/sam3"


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("Needs huggingface_hub: pip install huggingface_hub")

    # None: huggingface_hub uses the token saved by `hf auth login`.
    token = os.environ.get("HF_TOKEN") or None

    SAM3_DIR.mkdir(parents=True, exist_ok=True)
    print(f"download  {SAM3_WEIGHTS} from huggingface.co/{REPO} into {SAM3_DIR}")

    try:
        path = hf_hub_download(REPO, SAM3_WEIGHTS, local_dir=SAM3_DIR, token=token)
    except Exception as error:  # gated repo, missing or wrong token
        sys.exit(
            f"Download failed: {error}\n"
            f"Accept the licence at https://huggingface.co/{REPO} with your account, then "
            "log in with `hf auth login` (or set HF_TOKEN) and run this again."
        )

    print(f"saved     {path} ({Path(path).stat().st_size / 1e9:.2f} GB)")
    print(f"sha256    {sha256(path)}")


if __name__ == "__main__":
    main()
