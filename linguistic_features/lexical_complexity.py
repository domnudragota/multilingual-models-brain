import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from wordfreq import available_languages, word_frequency, zipf_frequency

LEIPZIG_WORDS_FILES: Dict[str, Path] = {
    "af": Path("resources/afr_mixed_2019_1M-words.txt"),
    "mr": Path("resources/mar_newscrawl_2016_1M-words.txt"),
}

WORDFREQ_LANG_MAP: Dict[str, str] = {
    "no": "nb",
}


def load_leipzig_frequencies(words_path: Path) -> Tuple[Dict[str, int], int]:
    """
    Load a Leipzig Corpora `*-words.txt` file (tab-separated: word_id, word, freq)
    into a case-folded {token: total_count} dictionary and total corpus token count.
    """
    if not words_path.exists():
        raise FileNotFoundError(f"Leipzig frequency file not found: {words_path}")

    counts: Dict[str, int] = {}
    total_tokens = 0

    with open(words_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            token = parts[1].strip().lower()
            if not token:
                continue
            freq = int(parts[2])
            counts[token] = counts.get(token, 0) + freq
            total_tokens += freq

    return counts, total_tokens


def _leipzig_metrics(
    token: str,
    counts: Dict[str, int],
    total_tokens: int,
    min_freq: float,
) -> Tuple[float, float]:
    """Return (zipf_frequency, surprisal_bits) matching wordfreq's definitions."""
    count = counts.get(token, 0)
    if count <= 0 or total_tokens <= 0:
        return 0.0, -math.log2(min_freq)

    p_raw = count / total_tokens
    zipf_val = max(0.0, math.log10(p_raw) + 9.0)
    surprisal_val = -math.log2(max(p_raw, min_freq))
    return zipf_val, surprisal_val


def compute_word_complexity(
    df: pd.DataFrame,
    lang: str = "en",
    min_freq: float = 1e-9,
) -> pd.DataFrame:
    """
    Add word-level lexical complexity columns to a transcript DataFrame.
    Uses Leipzig Corpora word lists for `af` and `mr`, and `wordfreq` (with
    `no` mapped to `nb`) for all other Study I languages.
    """
    out = df.copy()
    use_leipzig = lang in LEIPZIG_WORDS_FILES
    wf_lang = WORDFREQ_LANG_MAP.get(lang, lang)
    has_wordfreq = wf_lang in available_languages()

    leipzig_counts: Dict[str, int] = {}
    leipzig_total = 0
    if use_leipzig:
        leipzig_counts, leipzig_total = load_leipzig_frequencies(LEIPZIG_WORDS_FILES[lang])

    char_lengths = []
    zipf_surface = []
    zipf_lemma = []
    surprisal_surface = []
    surprisal_lemma = []

    for row in out.itertuples(index=False):
        if not row.is_word or not row.clean_token:
            char_lengths.append(np.nan)
            zipf_surface.append(np.nan)
            zipf_lemma.append(np.nan)
            surprisal_surface.append(np.nan)
            surprisal_lemma.append(np.nan)
            continue

        tok = row.clean_token.lower()
        lem = (row.lemma or tok).lower()
        char_lengths.append(len(tok))

        if use_leipzig:
            z_surf, s_surf = _leipzig_metrics(tok, leipzig_counts, leipzig_total, min_freq)
            z_lem, s_lem = _leipzig_metrics(lem, leipzig_counts, leipzig_total, min_freq)
            zipf_surface.append(z_surf)
            zipf_lemma.append(z_lem)
            surprisal_surface.append(s_surf)
            surprisal_lemma.append(s_lem)
        elif has_wordfreq:
            zipf_surface.append(zipf_frequency(tok, wf_lang))
            zipf_lemma.append(zipf_frequency(lem, wf_lang))
            p_surf = word_frequency(tok, wf_lang, minimum=min_freq)
            p_lem = word_frequency(lem, wf_lang, minimum=min_freq)
            surprisal_surface.append(-math.log2(p_surf))
            surprisal_lemma.append(-math.log2(p_lem))
        else:
            zipf_surface.append(np.nan)
            zipf_lemma.append(np.nan)
            surprisal_surface.append(np.nan)
            surprisal_lemma.append(np.nan)

    out["char_length"] = char_lengths
    out["zipf_surface"] = zipf_surface
    out["zipf_lemma"] = zipf_lemma
    out["surprisal_surface"] = surprisal_surface
    out["surprisal_lemma"] = surprisal_lemma
    return out


def compute_mattr(tokens: List[str], window_size: int = 50) -> float:
    """Compute Moving-Average Type-Token Ratio (MATTR) over a fixed sliding window."""
    n = len(tokens)
    if n == 0:
        return float("nan")
    if n <= window_size:
        return len(set(tokens)) / n

    ttrs = [
        len(set(tokens[i : i + window_size])) / window_size
        for i in range(n - window_size + 1)
    ]
    return float(np.mean(ttrs))


def compute_shannon_entropy(tokens: List[str]) -> float:
    """Compute unigram Shannon lexical entropy (in bits) over a token sequence."""
    n = len(tokens)
    if n == 0:
        return float("nan")
    counts = Counter(tokens)
    probs = np.array(list(counts.values()), dtype=float) / n
    return float(-np.sum(probs * np.log2(probs)))


def summarize_passage_complexity(
    df: pd.DataFrame,
    lang: str = "en",
    mattr_window: int = 50,
) -> Dict[str, object]:
    """Compute passage-level lexical complexity summary metrics."""
    valid = df[df["is_word"]].copy()
    surf_tokens = valid["clean_token"].str.lower().tolist()
    lem_tokens = valid["lemma"].fillna(valid["clean_token"]).str.lower().tolist()

    n_tokens = len(surf_tokens)
    n_types_surf = len(set(surf_tokens))
    n_types_lem = len(set(lem_tokens))

    wf_lang = WORDFREQ_LANG_MAP.get(lang, lang)
    has_wordfreq = wf_lang in available_languages()

    if lang in LEIPZIG_WORDS_FILES:
        freq_source = "leipzig_corpora"
    elif has_wordfreq:
        freq_source = "wordfreq"
    else:
        freq_source = "none"

    return {
        "wordfreq_supported": has_wordfreq,
        "frequency_source": freq_source,
        "num_tokens": n_tokens,
        "num_types_surface": n_types_surf,
        "num_types_lemma": n_types_lem,
        "ttr_surface": n_types_surf / n_tokens if n_tokens else float("nan"),
        "ttr_lemma": n_types_lem / n_tokens if n_tokens else float("nan"),
        f"mattr_{mattr_window}_surface": compute_mattr(surf_tokens, mattr_window),
        f"mattr_{mattr_window}_lemma": compute_mattr(lem_tokens, mattr_window),
        "lexical_entropy_surface": compute_shannon_entropy(surf_tokens),
        "lexical_entropy_lemma": compute_shannon_entropy(lem_tokens),
        "char_length_mean": float(valid["char_length"].mean()),
        "char_length_sd": float(valid["char_length"].std()),
        "zipf_surface_mean": float(valid["zipf_surface"].mean()),
        "zipf_surface_sd": float(valid["zipf_surface"].std()),
        "zipf_lemma_mean": float(valid["zipf_lemma"].mean()),
        "zipf_lemma_sd": float(valid["zipf_lemma"].std()),
        "surprisal_surface_mean": float(valid["surprisal_surface"].mean()),
        "surprisal_surface_sd": float(valid["surprisal_surface"].std()),
        "surprisal_lemma_mean": float(valid["surprisal_lemma"].mean()),
        "surprisal_lemma_sd": float(valid["surprisal_lemma"].std()),
    }