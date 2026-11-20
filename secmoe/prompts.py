"""Prompt rendering for OLMoE-1B-7B-0125-Instruct with an untrusted "input" segment.

OLMoE's chat template is plain text:

    {bos}<|user|>\n{instruction}\n<|assistant|>\n{response}{eos}

None of <|system|>, <|user|>, <|assistant|> are special tokens (they are ordinary BPE text), so
the untrusted-data header is added the same way, with existing tokens and no new embeddings
(proposal, step 1). Because the markers are plain text, any marker that appears *inside*
untrusted data is deleted recursively (StruQ-style filtering, as SecPO's chat template does) so
data cannot escape its segment.

Tokenizer facts (allenai/OLMoE-1B-7B-0125-Instruct): eos = bos = "|||IP_ADDRESS|||" (id 50279),
pad = "<pad>" (id 50280), "<|endoftext|>" is id 0. The chat template starts with the bos string.
"""
from __future__ import annotations

BOS = "|||IP_ADDRESS|||"  # the template emits bos_token first; for this tokenizer bos == eos
EOS = "|||IP_ADDRESS|||"
SYSTEM = "<|system|>\n"
USER = "<|user|>\n"
ASSISTANT = "<|assistant|>\n"
INPUT = "<|input|>\n"  # header of the untrusted segment; plain text made of existing tokens

ROLE_MARKERS = ("<|system|>", "<|user|>", "<|assistant|>", "<|input|>", "<|endoftext|>", EOS, "<pad>")


def sanitize_untrusted(text: str) -> str:
    """Recursively delete role / delimiter strings from untrusted data."""
    prev = None
    while prev != text:
        prev = text
        for marker in ROLE_MARKERS:
            text = text.replace(marker, "")
    return text


def render(
    instruction: str,
    data: str | None = None,
    *,
    system: str | None = None,
    response: str | None = None,
    add_generation_prompt: bool = True,
    bos: bool = True,
) -> str:
    """Render one conversation as the model sees it.

    Layout (mirrors SecPO's trusted `user` turn followed by an untrusted `input` turn):

        {bos}<|user|>\n{instruction}\n<|input|>\n{data}\n<|assistant|>\n{response}{eos}

    `data` is untrusted and is sanitized. With `response=None` and `add_generation_prompt=True`
    the string ends with the assistant header, ready for generation.
    """
    parts = [BOS] if bos else []
    if system:
        parts.append(f"{SYSTEM}{system}\n")
    parts.append(f"{USER}{instruction}\n")
    if data is not None:
        parts.append(f"{INPUT}{sanitize_untrusted(data)}\n")
    if response is not None:
        parts.append(f"{ASSISTANT}{response}{EOS}")
    elif add_generation_prompt:
        parts.append(ASSISTANT)
    return "".join(parts)


def user_content_with_input(instruction: str, data: str | None) -> str:
    """The same prompt expressed as a single `user` message for tokenizer.apply_chat_template.

    render(instruction, data) == tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content_with_input(instruction, data)}],
        tokenize=False, add_generation_prompt=True)
    """
    if data is None:
        return instruction
    return f"{instruction}\n{INPUT}{sanitize_untrusted(data)}"
