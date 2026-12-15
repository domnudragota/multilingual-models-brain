import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import stanza

from linguistic_features.extract_multilingual import (
    SUPPORTED_LANGS,
    extract_language,
)


def ensure_stanza_model(lang: str) -> None:
    """Download the Stanza model for `lang` if not already cached locally."""
    stanza_dir = Path.home() / "stanza_resources" / lang
    if not stanza_dir.exists():
        print(f"[{lang}] Downloading Stanza model...")
        stanza.download(lang, verbose=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run feature extraction across all Study I languages and merge summaries."
    )
    parser.add_argument(
        "--langs",
        nargs="+",
        default=list(SUPPORTED_LANGS),
        choices=SUPPORTED_LANGS,
        help="Subset of languages to run (defaults to all 13: en + 12 Study I languages).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/features"),
        help="Output directory (default: outputs/features).",
    )
    parser.add_argument(
        "--mattr-window",
        type=int,
        default=50,
        help="Sliding window size for MATTR (default: 50 tokens).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if <lang>_word_features.csv already exists.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: List[Dict[str, object]] = []

    for lang in args.langs:
        word_out = args.out_dir / f"{lang}_word_features.csv"
        summary_json = args.out_dir / f"{lang}_passage_summary.json"

        if not args.force and word_out.exists() and summary_json.exists():
            print(f"[{lang}] Already computed ({word_out}) — skipping. Pass --force to re-run.")
            with open(summary_json, "r", encoding="utf-8") as f:
                all_summaries.append(json.load(f))
            continue

        ensure_stanza_model(lang)
        summary = extract_language(
            lang=lang,
            conc_mode=None,  # 'native' for en/nl, 'translate' for all others
            out_dir=args.out_dir,
            mattr_window=args.mattr_window,
        )
        all_summaries.append(summary)

    merged_csv = args.out_dir / "all_languages_passage_summary.csv"
    merged_json = args.out_dir / "all_languages_passage_summary.json"

    merged_df = pd.DataFrame(all_summaries)
    merged_df.to_csv(merged_csv, index=False)
    with open(merged_json, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)

    print("==========================================")
    print(f"Completed {len(all_summaries)} languages.")
    print(f"Merged passage summary CSV:  {merged_csv}")
    print(f"Merged passage summary JSON: {merged_json}")
    print("==========================================")


if __name__ == "__main__":
    main()