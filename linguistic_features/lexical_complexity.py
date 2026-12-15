import math
from collections import Counter
from typing import Dict, List

import numpy as np
import pandas as pd
from wordfreq import available_languages, word_frequency, zipf_frequency


def compute_word_complexity(
    df: pd.DataFrame,
    lang: str = "en",
    min_freq: float = 1e-9,
) -> pd.DataFrame:
    """
    Add word-level lexical complexity columns to a transcript DataFrame.
    Sets corpus frequency/surprisal to NaN if `lang` is not in `wordfreq` (e.g., af, mr).
    """
    out = df.copy()
    has_wordfreq = lang in available_languages()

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

        if not has_wordfreq:
            zipf_surface.append(np.nan)
            zipf_lemma.append(np.nan)
            surprisal_surface.append(np.nan)
            surprisal_lemma.append(np.nan)
            continue

        zipf_surface.append(zipf_frequency(tok, lang))
        zipf_lemma.append(zipf_frequency(lem, lang))

        p_surf = word_frequency(tok, lang, minimum=min_freq)
        p_lem = word_frequency(lem, lang, minimum=min_freq)
        surprisal_surface.append(-math.log2(p_surf))
        surprisal_lemma.append(-math.log2(p_lem))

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

    return {
        "wordfreq_supported": lang in available_languages(),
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