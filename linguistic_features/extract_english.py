import argparse
import json
import string
from pathlib import Path
from typing import List

import pandas as pd
import stanza

from linguistic_features.concreteness import (
    compute_word_concreteness,
    load_brysbaert_norms,
    summarize_passage_concreteness,
)
from linguistic_features.lexical_complexity import (
    compute_word_complexity,
    summarize_passage_complexity,
)

PUNCT_CHARS = string.punctuation + "“”‘’—–…«»"
EN_NORMS_PATH = Path("resources/Concreteness_ratings_Brysbaert_et_al_BRM.xlsx")


def find_english_transcript(transcribed_dir: Path) -> Path:
    """Locate the English transcript CSV in transcribed/."""
    for candidate in ["English.csv", "english.csv", "en.csv", "eng.csv"]:
        path = transcribed_dir / candidate
        if path.exists():
            return path

    matches = [
        p
        for p in transcribed_dir.glob("*.csv")
        if "english" in p.stem.lower()
        or p.stem.lower().startswith(("en_", "en-"))
        or p.stem.lower().endswith(("_en", "-en"))
    ]
    if len(matches) == 1:
        return matches[0]

    available = [p.name for p in sorted(transcribed_dir.glob("*.csv"))]
    raise FileNotFoundError(
        f"Could not uniquely identify the English transcript in {transcribed_dir}. "
        f"Available CSVs: {available}. Pass --transcript explicitly."
    )


def clean_token(raw_text: str) -> str:
    """Strip whitespace and surrounding punctuation from a Whisper transcript token."""
    if not isinstance(raw_text, str):
        return ""
    return raw_text.strip().strip(PUNCT_CHARS).strip()


def annotate_with_stanza(df: pd.DataFrame, lang: str = "en") -> pd.DataFrame:
    """
    Run Stanza POS tagging and lemmatization with tokenize_pretokenized=True
    so every valid word row maintains a strict 1-to-1 mapping with its timestamps.
    """
    out = df.copy()
    out["clean_token"] = out["text"].apply(clean_token)
    out["is_word"] = out["clean_token"].str.len() > 0

    sentences_tokens: List[List[str]] = []
    sentences_row_indices: List[List[int]] = []
    curr_tokens: List[str] = []
    curr_indices: List[int] = []

    for idx, row in out.iterrows():
        if not row["is_word"]:
            continue
        curr_tokens.append(row["clean_token"])
        curr_indices.append(idx)

        raw_str = str(row["text"]).strip()
        if raw_str.endswith((".", "!", "?")):
            sentences_tokens.append(curr_tokens)
            sentences_row_indices.append(curr_indices)
            curr_tokens = []
            curr_indices = []

    if curr_tokens:
        sentences_tokens.append(curr_tokens)
        sentences_row_indices.append(curr_indices)

    nlp = stanza.Pipeline(
        lang=lang,
        processors="tokenize,pos,lemma",
        tokenize_pretokenized=True,
        verbose=False,
    )
    doc = nlp(sentences_tokens)

    lemmas = pd.Series([None] * len(out), index=out.index, dtype="object")
    upos_tags = pd.Series([None] * len(out), index=out.index, dtype="object")

    for sent, row_idxs in zip(doc.sentences, sentences_row_indices):
        for word, r_idx in zip(sent.words, row_idxs):
            lemmas.loc[r_idx] = (word.lemma or word.text).lower()
            upos_tags.loc[r_idx] = word.upos

    out["lemma"] = lemmas
    out["upos"] = upos_tags
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract English lexical complexity and concreteness features."
    )
    parser.add_argument(
        "--transcript",
        type=Path,
        default=None,
        help="Path to English transcript CSV (auto-detected in transcribed/ if omitted).",
    )
    parser.add_argument(
        "--norms",
        type=Path,
        default=EN_NORMS_PATH,
        help=f"Path to Brysbaert concreteness file (default: {EN_NORMS_PATH}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/features"),
        help="Directory where output CSV and JSON files will be saved.",
    )
    parser.add_argument(
        "--mattr-window",
        type=int,
        default=50,
        help="Sliding window size for MATTR (default: 50 tokens).",
    )
    args = parser.parse_args()

    transcript_path = args.transcript or find_english_transcript(Path("transcribed"))
    if not transcript_path.exists():
        raise FileNotFoundError(f"Transcript not found: {transcript_path}")
    if not args.norms.exists():
        raise FileNotFoundError(f"Brysbaert norms file not found at: {args.norms.resolve()}")

    print(f"Loading transcript: {transcript_path}")
    df = pd.read_csv(transcript_path)

    print("Running Stanza POS tagging & lemmatization...")
    df = annotate_with_stanza(df, lang="en")

    print("Computing lexical complexity metrics (wordfreq + MATTR + entropy)...")
    df = compute_word_complexity(df, lang="en")

    print(f"Loading Brysbaert concreteness norms from: {args.norms}")
    norms = load_brysbaert_norms(args.norms)
    df = compute_word_concreteness(df, norms)

    passage_summary = {
        "language": "en",
        "transcript_file": transcript_path.name,
        **summarize_passage_complexity(df, mattr_window=args.mattr_window),
        **summarize_passage_concreteness(df),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    word_out_path = args.out_dir / "en_word_features.csv"
    summary_json_path = args.out_dir / "en_passage_summary.json"
    summary_csv_path = args.out_dir / "en_passage_summary.csv"

    df.to_csv(word_out_path, index=False)
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(passage_summary, f, indent=2)
    pd.DataFrame([passage_summary]).to_csv(summary_csv_path, index=False)

    print("\n--- Passage Summary (English) ---")
    for k, v in passage_summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
    print(f"\nSaved word-level features to: {word_out_path}")
    print(f"Saved passage summary to:     {summary_json_path}")


if __name__ == "__main__":
    main()