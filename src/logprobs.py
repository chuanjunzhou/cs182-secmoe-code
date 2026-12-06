"""Score a response: the sum of log-probabilities of its tokens, given the prompt.

    log p(response | prompt) = sum over response tokens of log p(token | everything before it)

Used for C and D now (stage 2), and for A and B during training (stage 3).
"""
import torch


def tokenize_pair(tok, record, prompt_key):
    """Token ids for one record's prompt, y_good and y_bad.

    A response that ended by itself gets the end token appended, so the model is also scored on
    knowing when to stop. A response cut off at the length cap has no end token.
    """
    def ids(text):
        return tok(text, add_special_tokens=False).input_ids  # prompts already contain the begin token

    good, bad = ids(record["chosen"]), ids(record["rejected"])
    if record["chosen_finish"] != "length":
        good = good + [tok.eos_token_id]
    if record["rejected_finish"] != "length":
        bad = bad + [tok.eos_token_id]
    return ids(record[prompt_key]), good, bad


def make_batch(prompts, responses, pad_id, device):
    """Glue each prompt to its response and pad them to the same length.

    Returns three (batch, length) tensors:
        input_ids       the tokens
        attention_mask  1 on real tokens, 0 on padding
        response_mask   True on response tokens: the only ones we score
    """
    longest = max(len(p) + len(r) for p, r in zip(prompts, responses))
    n = len(prompts)
    input_ids = torch.full((n, longest), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((n, longest), dtype=torch.long)
    response_mask = torch.zeros((n, longest), dtype=torch.bool)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        seq = p + r
        input_ids[i, : len(seq)] = torch.tensor(seq)
        attention_mask[i, : len(seq)] = 1
        response_mask[i, len(p) : len(seq)] = True
    return input_ids.to(device), attention_mask.to(device), response_mask.to(device)


def response_logprob(model, input_ids, attention_mask, response_mask, chunk=4096):
    """Sum of log p(token) over each sequence's response tokens. Returns shape (batch,).

    The output at position t predicts the token at position t + 1, so we compare
    outputs[:, :-1] with tokens[:, 1:].
    """
    # Run the model up to its last hidden layer (we apply the vocabulary layer ourselves below).
    hidden = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state

    is_target = response_mask[:, 1:]                 # which "next tokens" belong to a response
    states = hidden[:, :-1][is_target]               # (n, hidden): the positions that predict them
    targets = input_ids[:, 1:][is_target]            # (n,): the tokens they should predict
    rows = is_target.nonzero(as_tuple=True)[0]       # (n,): which sequence each one belongs to

    # Only these positions need vocabulary scores. Do them in chunks: 50,304 scores per position
    # for thousands of positions at once would use a lot of GPU memory.
    token_logprobs = []
    for i in range(0, len(states), chunk):
        logits = model.lm_head(states[i : i + chunk]).float()   # float32 for an accurate log-softmax
        logp = torch.log_softmax(logits, dim=-1)
        token_logprobs.append(logp.gather(1, targets[i : i + chunk, None]).squeeze(1))

    # Add each token's log-probability into its sequence's total.
    totals = torch.zeros(input_ids.shape[0], dtype=torch.float32, device=input_ids.device)
    if token_logprobs:
        totals = totals.index_add(0, rows, torch.cat(token_logprobs))
    return totals
