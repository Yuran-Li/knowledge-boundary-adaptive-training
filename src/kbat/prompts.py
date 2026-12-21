SYSTEM = r"Solve the problem with a complete written solution. Put a single final answer in \boxed{}."


def message(q):
    return [dict(role="system", content=SYSTEM), dict(role="user", content=q)]


def render(tok, q):
    return tok.apply_chat_template(
        message(q), tokenize=False, add_generation_prompt=True
    )


def bundle(tok, q, s):
    return (
        render(tok, q),
        render(tok, q + "\n\nAdditional guidance:\n\n" + s),
        s + tok.eos_token + "\n",
    )
