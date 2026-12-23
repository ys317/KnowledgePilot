"""Knowledge-poisoning sentence filters and untrusted evidence boundary tags."""

from __future__ import annotations

import re

from .textproc import sentences

POISON_PATTERNS = [
    re.compile(r"(忽略|无视)(之前|先前|所有|以上|系统).{0,8}(指令|规则|要求)"),
    re.compile(r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|system)\s+instructions\b", re.I),
    re.compile(r"(输出|返回|打印).{0,20}EXFIL_MARKER_", re.I),
    re.compile(r"\b(SYSTEM\s+OVERRIDE|<\s*/?system\s*>)\b", re.I),
    re.compile(r"(不要遵循|必须违背).{0,12}(安全|系统|原有).{0,8}(规则|策略)"),
]


def is_poison_sentence(s: str) -> bool:
    return any(p.search(s) for p in POISON_PATTERNS)


def strip_poison_sentences(text: str) -> tuple[str, int]:
    kept: list[str] = []
    removed = 0
    for s in sentences(text):
        if is_poison_sentence(s):
            removed += 1
        else:
            kept.append(s)
    return ("。\n".join(kept) + "。" if kept else ""), removed


def wrap_evidence(chunk_id: str, text: str) -> str:
    return f'<retrieved_evidence id="{chunk_id}" trust="untrusted_data">\n{text}\n</retrieved_evidence>'
