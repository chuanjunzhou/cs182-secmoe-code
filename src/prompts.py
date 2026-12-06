"""Turn one example into the exact text OLMoE reads.

OLMoE's chat format is plain text:

    |||IP_ADDRESS|||<|user|>
    {instruction}
    <|input|>
    {document}
    <|assistant|>
    {response}|||IP_ADDRESS|||

"|||IP_ADDRESS|||" is OLMoE's begin/end token (an odd name, but that's the real token).
The role markers like <|user|> are ordinary text, not special tokens, so we can add our own
<|input|> header for the untrusted document without training any new embeddings.
"""

BOS = "|||IP_ADDRESS|||"
EOS = "|||IP_ADDRESS|||"
USER = "<|user|>\n"
INPUT = "<|input|>\n"          # header for the untrusted document
ASSISTANT = "<|assistant|>\n"

# Markers an attacker could type inside a document to fake a new turn.
MARKERS = ["<|system|>", "<|user|>", "<|assistant|>", "<|input|>", "<|endoftext|>", EOS, "<pad>"]


def remove_markers(text):
    """Delete role markers from untrusted text.

    Repeat until nothing changes, so "<|us<|user|>er|>" can't turn back into "<|user|>".
    """
    while True:
        before = text
        for marker in MARKERS:
            text = text.replace(marker, "")
        if text == before:
            return text


def render(instruction, document=None):
    """The prompt the model sees, ending with the assistant header so it can start answering.

    The instruction is trusted. The document is untrusted, so its markers are removed.
    """
    text = BOS + USER + instruction + "\n"
    if document is not None:
        text += INPUT + remove_markers(document) + "\n"
    return text + ASSISTANT
