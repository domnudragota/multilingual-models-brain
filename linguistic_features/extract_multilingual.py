import argparse
import json
import string
from pathlib import Path
from typing import Dict, List

import pandas as pd
import stanza

from linguistic_features.concreteness import (
    compute_word_concreteness_native,
    compute_word_concreteness_translated,
    load_brysbaert_norms,
    summarize_passage_concreteness,
    validate_translation_projection,
)
from linguistic_features.lexical_complexity import (
    compute_word_complexity,
    summarize_passage_complexity,
)

PUNCT_CHARS = string.punctuation + "“”‘’—–…«»„‚؟।॥"
SENTENCE_ENDINGS = (".", "!", "?", "…", "؟", "।", "॥")

EN_NORMS_PATH = Path("resources/Concreteness_ratings_Brysbaert_et_al_BRM.xlsx")
NL_NORMS_PATH = Path("resources/Brysbaert2014a.csv")
SUPPORTED_LANGS = ("af", "nl", "en", "fa", "fr", "lt", "mr", "no", "ro", "es", "ta", "tr", "vi")


def clean_token(raw_text: str) -> str:
    if not isinstance(raw_text, str):
        return ""
    return raw_text.strip().strip(PUNCT_CHARS).strip()


def annotate_with_stanza(df: pd.DataFrame, lang: str) -> pd.DataFrame:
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
        if raw_str.endswith(SENTENCE_ENDINGS) or len(curr_tokens) >= 100:
            sentences_tokens.append(curr_tokens)
            sentences_row_indices.append(curr_indices)
            curr_tokens = []
            curr_indices = []

    if curr_tokens:
        sentences_tokens.append(curr_tokens)
        sentences_row_indices.append(curr_indices)

    try:
        nlp = stanza.Pipeline(
            lang=lang,
            processors="tokenize,pos,lemma",
            tokenize_pretokenized=True,
            verbose=False,
        )
    except Exception:
        # Fallback for languages without a separate lemma processor (e.g., Vietnamese)
        nlp = stanza.Pipeline(
            lang=lang,
            processors="tokenize,pos",
            tokenize_pretokenized=True,
            verbose=False,
        )

    doc = nlp(sentences_tokens)

    sentence_ids = pd.Series([pd.NA] * len(out), index=out.index, dtype="Int64")
    lemmas = pd.Series([None] * len(out), index=out.index, dtype="object")
    upos_tags = pd.Series([None] * len(out), index=out.index, dtype="object")

    for sent_idx, (sent, row_idxs) in enumerate(zip(doc.sentences, sentences_row_indices)):
        for word, r_idx in zip(sent.words, row_idxs):
            sentence_ids.loc[r_idx] = sent_idx
            lemmas.loc[r_idx] = (getattr(word, "lemma", None) or word.text).lower()
            upos_tags.loc[r_idx] = word.upos

    out["sentence_id"] = sentence_ids
    out["lemma"] = lemmas
    out["upos"] = upos_tags
    return out


def extract_language(
    lang: str,
    conc_mode: str | None = None,
    out_dir: Path = Path("outputs/features"),
    mattr_window: int = 50,
) -> Dict[str, object]:
    """Run full lexical complexity and concreteness extraction for one language."""
    lang = lang.lower()
    if conc_mode is None:
        conc_mode = "native" if lang in {"en", "nl"} else "translate"

    transcript_path = Path(f"transcribed/{lang}.csv")
    if not transcript_path.exists():
        raise FileNotFoundError(f"Transcript not found: {transcript_path}")

    print(f"[{lang}] Loading transcript: {transcript_path}")
    df = pd.read_csv(transcript_path)

    print(f"[{lang}] Running Stanza POS tagging & lemmatization...")
    df = annotate_with_stanza(df, lang=lang)

    print(f"[{lang}] Computing lexical complexity...")
    df = compute_word_complexity(df, lang=lang)

    conc_source = "native_brysbaert" if conc_mode in {"native", "validate"} else "nllb_simalign_en"
    passage_summary: Dict[str, object] = {
        "language": lang,
        "transcript_file": transcript_path.name,
        "concreteness_mode": conc_mode,
        "concreteness_source": conc_source,
        **summarize_passage_complexity(df, lang=lang, mattr_window=mattr_window),
    }

    if conc_mode in {"native", "validate"}:
        if lang == "nl":
            print(f"[{lang}] Loading native norms: {NL_NORMS_PATH}")
            native_norms = load_brysbaert_norms(
                NL_NORMS_PATH, word_col="word_dutch", score_col="concrete_mean"
            )
        elif lang == "en":
            print(f"[{lang}] Loading native norms: {EN_NORMS_PATH}")
            native_norms = load_brysbaert_norms(
                EN_NORMS_PATH, word_col="Word", score_col="Conc.M"
            )
        else:
            raise ValueError(f"No native norms configured for '{lang}'. Use --conc-mode translate.")

        df = compute_word_concreteness_native(df, native_norms, prefix="conc")
        passage_summary.update(summarize_passage_concreteness(df, prefix="conc"))

    if conc_mode in {"translate", "validate"}:
        print(f"[{lang}] Projecting concreteness via NLLB-200 + SimAlign using {EN_NORMS_PATH}...")
        en_norms = load_brysbaert_norms(
            EN_NORMS_PATH, word_col="Word", score_col="Conc.M"
        )
        # In pure 'translate' mode, write directly to canonical 'conc_*' columns
        trans_prefix = "conc_trans" if conc_mode == "validate" else "conc"
        df = compute_word_concreteness_translated(
            df, en_norms=en_norms, src_lang=lang, prefix=trans_prefix
        )
        passage_summary.update(summarize_passage_concreteness(df, prefix=trans_prefix))

    if conc_mode == "validate":
        passage_summary.update(
            validate_translation_projection(df, native_prefix="conc", trans_prefix="conc_trans")
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    word_out_path = out_dir / f"{lang}_word_features.csv"
    summary_json_path = out_dir / f"{lang}_passage_summary.json"
    summary_csv_path = out_dir / f"{lang}_passage_summary.csv"

    df.to_csv(word_out_path, index=False)
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(passage_summary, f, indent=2)
    pd.DataFrame([passage_summary]).to_csv(summary_csv_path, index=False)

    print(f"--- Passage Summary ({lang.upper()}) ---")
    for k, v in passage_summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Saved: {word_out_path} & {summary_json_path}\n")

    return passage_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract lexical complexity and concreteness for Study I languages."
    )
    parser.add_argument(
        "--lang",
        type=str,
        required=True,
        choices=SUPPORTED_LANGS,
        help="ISO 639-1 language code matching transcribed/<lang>.csv.",
    )
    parser.add_argument(
        "--conc-mode",
        choices=["native", "translate", "validate"],
        default=None,
        help="Defaults to 'native' for en/nl and 'translate' for all other languages.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/features"),
        help="Directory for output CSV and JSON files.",
    )
    parser.add_argument(
        "--mattr-window",
        type=int,
        default=50,
        help="Sliding window size for MATTR (default: 50 tokens).",
    )
    args = parser.parse_args()

    extract_language(
        lang=args.lang,
        conc_mode=args.conc_mode,
        out_dir=args.out_dir,
        mattr_window=args.mattr_window,
    )


if __name__ == "__main__":
    main()