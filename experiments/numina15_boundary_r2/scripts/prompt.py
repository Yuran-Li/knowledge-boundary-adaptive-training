"""Frozen single-final-answer instruction shared by preparation, SFT and GRPO."""
SYSTEM = r"Solve the problem with a complete written solution. Put a single final answer in \boxed{}."


def math_messages(question):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
