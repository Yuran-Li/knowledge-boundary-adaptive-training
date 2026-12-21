from functools import lru_cache


@lru_cache(1)
def byte_map():
    vis = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    return {
        **{chr(i): i for i in vis},
        **{
            chr(256 + j): i for j, i in enumerate(i for i in range(256) if i not in vis)
        },
    }


def prefix(d, t, b):
    u = t[:b]
    end = u[-1] in (151645, 151643)
    s = d.decode(u, skip_special_tokens=True)
    held = False
    if s.endswith("\ufffd") and not end:
        import codecs

        raw = bytes(
            byte_map()[ch] for k in u[-4:] if k < 151643 for ch in d.id_to_token(k)
        )
        decoder = codecs.getincrementaldecoder("utf8")("replace")
        decoder.decode(raw, final=False)
        if decoder.getstate()[0]:
            s = s[:-1]
            held = True
    return s, end, held
