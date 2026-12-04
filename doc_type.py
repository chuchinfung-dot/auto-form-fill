"""Classify which document an OCR'd image shows.

The UI has two slots that expect different documents. Uploading a student
card to the permit slot used to silently produce the same name twice, so
every image is classified from its OCR text before its fields are
accepted. Signatures are weighted cues known to appear on each document.
"""

from __future__ import annotations

import re
from typing import Any

# (cue name, pattern, weight) — matched against the joined OCR text.
SIGNATURES: dict[str, tuple[tuple[str, str, int], ...]] = {
    "student_card": (
        ("heading 'STUDENT CARD'", r"student\s*card", 4),
        ("word 'STUDENT'", r"\bstudent\b", 3),
        ("student number label", r"student\s*(?:no|number|id)", 3),
        ("'Valid Through'", r"valid\s*through", 3),
        ("VTC group line", r"member\s*of\s*vtc", 3),
        ("'IVE' logo text", r"\bive\b", 2),
        ("programme title", r"higher\s+diploma|bachelor|foundation", 2),
        ("'Full Time'", r"full\s*time", 2),
        ("word 'CARD'", r"\bcard\b", 1),
    ),
    "home_return_permit": (
        ("title 通行證", r"通行證|通行证", 4),
        ("title 港澳居民", r"港澳居民", 4),
        ("travel-to-mainland line", r"mainland\s+of\s+china|travel\s+to\s+the\s+mainland", 4),
        ("出入境管理局", r"出入境", 3),
        ("證件號碼 label", r"證件號碼|证件号码", 3),
        ("出生日期 label", r"出生日期", 2),
        ("有效期限 label", r"有效期限", 2),
        ("签发机关 label", r"簽發機關|签发机关", 2),
        ("换证次数 label", r"換證次數|换证次数", 2),
        ("中华人民共和国", r"中華人民共和國|中华人民共和国", 2),
    ),
    "hong_kong_id_card": (
        ("身份證 heading", r"身份證|身份证", 4),
        ("IDENTITY CARD", r"identity\s*card", 3),
        ("香港特別行政區", r"香港特別行政區|香港特别行政区", 3),
    ),
    "passport": (
        ("PASSPORT heading", r"\bpassport\b", 4),
        ("passport number label", r"passport\s*(?:no|number)", 3),
    ),
}

LABELS = {
    "student_card": "Student Card",
    "home_return_permit": "Home Return Permit",
    "hong_kong_id_card": "Hong Kong Identity Card",
    "passport": "Passport",
    "unknown": "an unknown document type",
}

MIN_SCORE = 3


def classify_document(raw_lines: list[str]) -> dict[str, Any]:
    """Return the document type an image most likely shows.

    Returns the type, the cue names that matched, and every type's score
    so the UI can explain the decision.
    """
    text = " ".join(raw_lines)
    scores: dict[str, int] = {}
    cues: dict[str, list[str]] = {}
    for doc_type, sigs in SIGNATURES.items():
        total = 0
        hits = []
        for name, pattern, weight in sigs:
            if re.search(pattern, text, re.IGNORECASE):
                total += weight
                hits.append(name)
        scores[doc_type] = total
        cues[doc_type] = hits

    best = max(scores, key=lambda k: scores[k])
    if scores[best] < MIN_SCORE:
        return {"type": "unknown", "scores": scores, "cues": []}
    return {"type": best, "scores": scores, "cues": cues[best]}
