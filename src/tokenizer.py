"""
tokenizer.py
------------
Clinical Report Tokenizer and Vocabulary Builder for Open-I Radiology Reports.

Features:
  - Clinical Condition Prefix Tokens: [DIAG_NORMAL], [DIAG_CARDIOMEGALY], etc.
  - Cleans NaN values, redaction markers (xxxx), and punctuation artifacts.
  - Compact medical vocabulary (~1,800 - 2,200 words).
  - Sequence truncation and padding for autoregressive decoder targets.
"""

import os
import re
import json
from collections import Counter
from typing import List, Dict, Union, Optional
import pandas as pd


class ClinicalTokenizer:
    """
    Lightweight Word-level Medical Tokenizer with Clinical Special & Disease Tokens.
    """

    PAD_TOKEN = "[PAD]"       # 0
    BOS_TOKEN = "[BOS]"       # 1
    EOS_TOKEN = "[EOS]"       # 2
    UNK_TOKEN = "[UNK]"       # 3
    FINDINGS_TOKEN = "[FINDINGS]"   # 4
    IMPRESSION_TOKEN = "[IMPRESSION]" # 5
    SEP_TOKEN = "[SEP]"       # 6

    # 7 Clinical Disease Condition Tokens
    DIAG_TOKENS = [
        "[DIAG_NORMAL]",             # 7
        "[DIAG_CARDIOMEGALY]",        # 8
        "[DIAG_PULMONARY_EDEMA]",     # 9
        "[DIAG_PNEUMONIA]",           # 10
        "[DIAG_PLEURAL_EFFUSION]",    # 11
        "[DIAG_COPD]",                # 12
        "[DIAG_ATELECTASIS]",         # 13
    ]

    SPECIAL_TOKENS = [
        PAD_TOKEN,
        BOS_TOKEN,
        EOS_TOKEN,
        UNK_TOKEN,
        FINDINGS_TOKEN,
        IMPRESSION_TOKEN,
        SEP_TOKEN,
    ] + DIAG_TOKENS

    def __init__(self, vocab: Optional[Dict[str, int]] = None, max_len: int = 96):
        self.max_len = max_len
        if vocab is not None:
            self.w2i = dict(vocab)
            self.i2w = {idx: word for word, idx in self.w2i.items()}
        else:
            self.w2i = {tok: idx for idx, tok in enumerate(self.SPECIAL_TOKENS)}
            self.i2w = {idx: tok for idx, tok in enumerate(self.SPECIAL_TOKENS)}

        self.pad_id = self.w2i[self.PAD_TOKEN]
        self.bos_id = self.w2i[self.BOS_TOKEN]
        self.eos_id = self.w2i[self.EOS_TOKEN]
        self.unk_id = self.w2i[self.UNK_TOKEN]
        self.diag_ids = [self.w2i[tok] for tok in self.DIAG_TOKENS]

    def __len__(self) -> int:
        return len(self.w2i)

    @staticmethod
    def clean_text(text: str) -> str:
        """Normalizes clinical text, removes NaNs and anonymization artifacts (xxxx)."""
        if not isinstance(text, str):
            return ""
        text = text.strip()
        if text.lower() in ["", "none.", "none", "nan", "null", "n/a", "no findings", "no findings."]:
            return ""

        text = text.lower()
        # Remove NLM anonymization redaction tokens: xxxx, xxxx-xxxx, etc.
        text = re.sub(r"\bxxxx[-\w]*\b", "", text)

        # Separate punctuation with spaces
        text = re.sub(r"([.,:;!?()/])", r" \1 ", text)
        # Collapse multiple spaces
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @classmethod
    def format_report(cls, findings: str, impression: str, label: Optional[int] = None) -> str:
        """
        Formats findings and impression with prepended disease diagnosis condition tag.
        Example output:
          "[DIAG_CARDIOMEGALY] [FINDINGS] the heart is enlarged . [IMPRESSION] cardiomegaly ."
        """
        f_clean = cls.clean_text(findings)
        i_clean = cls.clean_text(impression)

        parts = []
        if label is not None and 0 <= label < len(cls.DIAG_TOKENS):
            parts.append(cls.DIAG_TOKENS[label])

        if f_clean:
            parts.append(f"{cls.FINDINGS_TOKEN} {f_clean}")
        if i_clean:
            parts.append(f"{cls.IMPRESSION_TOKEN} {i_clean}")

        if not f_clean and not i_clean:
            if label == 0:
                parts.append(f"{cls.FINDINGS_TOKEN} lungs are clear . {cls.IMPRESSION_TOKEN} no acute cardiopulmonary abnormality .")
            else:
                parts.append(f"{cls.FINDINGS_TOKEN} radiographic findings present . {cls.IMPRESSION_TOKEN} clinical correlation recommended .")

        return " ".join(parts)

    @classmethod
    def build_from_csv(
        cls,
        csv_path: str,
        min_freq: int = 2,
        max_len: int = 96,
        save_path: Optional[str] = None,
    ) -> "ClinicalTokenizer":
        """Builds medical dictionary from Open-I dataset with disease condition tokens."""
        df = pd.read_csv(csv_path)
        counter = Counter()

        for _, row in df.iterrows():
            findings = str(row.get("findings", ""))
            impression = str(row.get("impression", ""))
            label = int(row.get("label", 0)) if "label" in row else None
            report = cls.format_report(findings, impression, label)
            words = report.split()
            counter.update(words)

        vocab = {tok: idx for idx, tok in enumerate(cls.SPECIAL_TOKENS)}
        current_idx = len(vocab)

        for word, count in counter.most_common():
            if word not in vocab and count >= min_freq and word not in ["nan", "xxxx"]:
                vocab[word] = current_idx
                current_idx += 1

        tokenizer = cls(vocab=vocab, max_len=max_len)
        if save_path:
            tokenizer.save(save_path)
            print(f"  [Tokenizer] Vocabulary saved to {save_path} ({len(tokenizer)} words with Disease Tokens)")

        return tokenizer

    def encode(self, text: str, max_len: Optional[int] = None) -> List[int]:
        """Encodes text to a list of token IDs with [BOS] and [EOS]."""
        max_len = max_len or self.max_len
        tokens = text.split()
        
        token_ids = [self.bos_id]
        for token in tokens:
            token_ids.append(self.w2i.get(token, self.unk_id))
            if len(token_ids) >= max_len - 1:
                break
        token_ids.append(self.eos_id)

        # Pad to max_len
        if len(token_ids) < max_len:
            token_ids.extend([self.pad_id] * (max_len - len(token_ids)))
        return token_ids[:max_len]

    def decode(self, token_ids: List[int], skip_special: bool = True) -> str:
        """Decodes token IDs back to readable text string."""
        words = []
        for idx in token_ids:
            if idx == self.pad_id:
                continue
            if idx == self.eos_id:
                break
            if idx == self.bos_id:
                continue
            word = self.i2w.get(idx, self.UNK_TOKEN)
            if skip_special and (word in self.SPECIAL_TOKENS or word in self.DIAG_TOKENS):
                continue
            words.append(word)

        text = " ".join(words)
        text = re.sub(r"\s+([.,:;!?])", r"\1", text)
        return text.strip()

    def save(self, file_path: str) -> None:
        """Saves vocabulary JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.w2i, f, indent=2)

    @classmethod
    def load(cls, file_path: str, max_len: int = 96) -> "ClinicalTokenizer":
        """Loads vocabulary JSON."""
        with open(file_path, "r", encoding="utf-8") as f:
            w2i = json.load(f)
        return cls(vocab=w2i, max_len=max_len)
