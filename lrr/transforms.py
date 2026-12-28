"""Text transforms used for training pairs and canonical inference."""

import re
import unicodedata


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).split())


def insert_codepoint(text, codepoint, stride=24):
    if len(text) <= stride:
        middle = max(1, len(text) // 2)
        return text[:middle] + codepoint + text[middle:]
    return codepoint.join(text[index : index + stride] for index in range(0, len(text), stride))


def perturb(text, kind):
    if kind == "zwsp":
        return insert_codepoint(text, "\u200b")
    if kind == "zwnj":
        return insert_codepoint(text, "\u200c")
    if kind == "zwj":
        return insert_codepoint(text, "\u200d")
    if kind == "swapcase":
        value = text.swapcase()
        return value if norm(value) != norm(text) else insert_codepoint(text, "\u200b")
    if kind == "uppercase":
        value = text.upper()
        return value if norm(value) != norm(text) else insert_codepoint(text, "\u200c")
    if kind == "quoted":
        return "\u201c" + text + "\u201d"
    if kind == "bracketed":
        return "[ " + text + " ]"
    raise ValueError(f"unknown perturbation: {kind}")


def self_view(text):
    # Avoid changing case inside ordinary text, preserving internal punctuation.
    r = re.sub("[\u200b\u200c\u200d\u2060\ufeff]", "", text)
    if r != text:
        return r or text
    if len(r) > 2 and (r[0], r[-1]) in [("“", "”"), ("«", "»"), ("【", "】"), ("[", "]")]:
        return r[1:-1].strip() or text
    letters = [a for a in r if a.lower() != a.upper()]
    if len(letters) > 4:
        share = sum(a.isupper() for a in letters) / len(letters)
        if share == 1:
            s = r.lower()
            return re.sub(r"(^|[.?!]\s+)([a-z])", lambda m: m[1] + m[2].upper(), s)
        if share > 0.68:
            return r.swapcase()
    return text
