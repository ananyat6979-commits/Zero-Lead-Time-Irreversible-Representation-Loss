# DATA INGESTION — PHASE 2.5
# Single-corpus, public-domain text ingestion.
# No normalization beyond minimal hygiene.

import re
from pathlib import Path


# Older files say "THIS" where newer ones say "THE".
GUTENBERG_HEADER = re.compile(r"START OF TH(E|IS) PROJECT GUTENBERG EBOOK", re.IGNORECASE)
GUTENBERG_FOOTER = re.compile(r"END OF TH(E|IS) PROJECT GUTENBERG EBOOK", re.IGNORECASE)


def load_raw_text(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()

    start_idx = None
    end_idx = None

    for i, line in enumerate(lines):
        if GUTENBERG_HEADER.search(line):
            start_idx = i
        if GUTENBERG_FOOTER.search(line):
            end_idx = i
            break

    if start_idx is None or end_idx is None or end_idx <= start_idx:
        raise ValueError(
            f"Gutenberg boundaries not found or invalid: "
            f"start={start_idx}, end={end_idx}"
        )

    # Skip the header line itself
    content_lines = lines[start_idx + 1 : end_idx]
    return "\n".join(content_lines)


def tokenize(text: str):
    # INTENTIONALLY NAIVE TOKENIZATION
    # No lowercasing, no punctuation stripping.
    # We want natural distributional artifacts.
    return text.split()


def main():
    raw_path = Path("data/raw/pride_and_prejudice.txt")
    out_path = Path("data/processed/pride_and_prejudice.tokens.txt")

    text = load_raw_text(raw_path)
    tokens = tokenize(text)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(tokens), encoding="utf-8", newline="\n")

    print(f"Saved {len(tokens)} tokens to {out_path}")

    # ---- LINEAGE RECORDING (PHASE 2.5 ONLY) ----
    from src.data.lineage import record_dataset

    record_dataset(
        dataset_path=out_path,
        source="Project Gutenberg: Pride and Prejudice",
        params={
            "tokenization": "whitespace",
            "normalization": "none",
        },
        output_dir=Path("data/lineage"),
    )

if __name__ == "__main__":
    main()
