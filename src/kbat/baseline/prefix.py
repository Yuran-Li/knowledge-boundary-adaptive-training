from ..evaluation.prefix import prefix as qwen_prefix
from .core import G


def prefix(model, tok, ids, cap):
    return (gemma_prefix if model == G else qwen_prefix)(tok, ids, cap)


def gemma_prefix(d, t, b):
    import re, codecs

    u = t[:b]
    end = u[-1] in (1, 106)
    s = d.decode(u, skip_special_tokens=True)
    held = False
    if s.endswith("\ufffd") and not end:
        raw = []
        for i in u[-4:][::-1]:
            m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", d.id_to_token(i) or "")
            if not m:
                break
            raw.insert(0, int(m[1], 16))
        dec = codecs.getincrementaldecoder("utf8")("replace")
        dec.decode(bytes(raw), final=False)
        residual = dec.getstate()[0]
        if residual:
            held = True
            s = d.decode(u[: -len(residual)], skip_special_tokens=True)
    return s, end, held
