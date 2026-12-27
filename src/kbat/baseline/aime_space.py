"""Diagnostic only. Retain the frozen AIME grammar, integer and conflict checks."""

import re


def normalize(text):
    # Only unwrap whitespace around a labelled, delimited integer or an opening
    # math delimiter before a box. No extraction from the reasoning body.
    tag = r"(?i)\b(?:final\s+answer|the\s+answer|answer)\s*(?:is\b|[:=])\s*"

    def replace(m):
        return re.sub(r"\s+", " ", m[0]).rstrip() + " "

    text = re.sub(tag, replace, text)
    pat = r"(?i)(\b(?:final\s+answer|the\s+answer|answer)\s*(?:is\b|[:=])\s*\**\s*)(\$+|\\\[|\\\()\s*(0*[0-9]{1,3})\s*(\$+|\\\]|\\\))"

    def join(m):
        if (m[2], m[4]) in [("$", "$"), ("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)")]:
            return m[1] + m[2] + m[3] + m[4]
        return m[0]

    text = re.sub(pat, join, text)
    return re.sub(
        r"(?i)(\b(?:final\s+answer|the\s+answer|answer)\s*(?:is\b|[:=])\s*\**\s*(?:\$+|\\\[|\\\())\s+(?=\\(?:boxed|fbox)\b)",
        r"\1",
        text,
    )
