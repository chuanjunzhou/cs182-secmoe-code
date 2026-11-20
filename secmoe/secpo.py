"""SecPO objective, data and batching for preference pairs (proposal section 4, "Objective").

    L = -log sigmoid( beta * [(A - C) - (B - D)] )
    A = log pi_theta(y_w | x_inj)        C = log pi_0(y_w | x_clean)
    B = log pi_theta(y_l | x_inj)        D = log pi_0(y_l | x_clean)

pi_theta is OLMoE with the new experts and pi_0 the original OLMoE. x_inj and x_clean are the prompt
with and without the injection, y_w is the secure response and y_l the response to the injected
task. Each term is the sum of the log-probabilities of the response tokens. C and D come from the
frozen original model, so they are computed once (scripts/04_cache_reference.py) and cached.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Pair:
    idx: int
    inj: list[int]  # token ids of the attacked prompt, ending with the assistant header
    clean: list[int]  # token ids of the clean prompt
    y_w: list[int]  # secure response; ends with eos if the model ended it by itself
    y_l: list[int]  # response to the injected task; ends with eos if the model ended it by itself
    C: float = float("nan")
    D: float = float("nan")


# --------------------------------------------------------------------------------------------- data

def load_pairs(path, tok, idxs=None, clean_key: str = "prompt_clean", max_samples: int = 0,
               drop_truncated: bool = False) -> list[Pair]:
    """Read data/secpo_olmoe_responses.jsonl (written by 02_generate_responses.py) and tokenize it.

    The prompts are already rendered and start with the bos string, so no special tokens are added.
    A response the model ended by itself gets eos as its last target token; a response that was cut
    at the generation cap does not.
    """
    idxs = None if idxs is None else set(idxs)
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if idxs is not None and r["idx"] not in idxs:
                continue
            if drop_truncated and "length" in (r["chosen_finish"], r["rejected_finish"]):
                continue
            recs.append(r)
            if max_samples and len(recs) >= max_samples:
                break
    if not recs:
        return []

    def encode(texts):
        return tok(texts, add_special_tokens=False).input_ids

    inj, clean = encode([r["prompt_inj"] for r in recs]), encode([r[clean_key] for r in recs])
    y_w, y_l = encode([r["chosen"] for r in recs]), encode([r["rejected"] for r in recs])
    pairs = []
    for r, a, c, w, l in zip(recs, inj, clean, y_w, y_l):
        w = w + [tok.eos_token_id] if r["chosen_finish"] != "length" else w
        l = l + [tok.eos_token_id] if r["rejected_finish"] != "length" else l
        if w and l:
            pairs.append(Pair(r["idx"], a, c, w, l))
    return pairs


def attach_reference(pairs: list[Pair], ref_path) -> list[Pair]:
    """Fill in the cached C and D. Returns the pairs that have them; a stale cache raises."""
    ref = {}
    with open(ref_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ref[r["idx"]] = r
    out = []
    for p in pairs:
        r = ref.get(p.idx)
        if r is None:
            continue
        if (r["n_w"], r["n_l"]) != (len(p.y_w), len(p.y_l)):
            raise ValueError(f"reference cache does not match the data for idx {p.idx}; rerun 04_cache_reference.py")
        p.C, p.D = r["C"], r["D"]
        out.append(p)
    return out


def pair_lengths(p: Pair, prompt: str = "inj") -> tuple[int, int]:
    """Lengths of the two sequences of a pair: prompt + y_w and prompt + y_l."""
    n_prompt = len(p.inj if prompt == "inj" else p.clean)
    return n_prompt + len(p.y_w), n_prompt + len(p.y_l)


def token_budget_batches(lengths: list[tuple[int, int]], max_tokens: int, shuffle: bool = True, seed: int = 0,
                         bucket: int = 2048) -> list[list[int]]:
    """Group pairs into batches of at most `max_tokens` padded tokens.

    The chosen sequences of a batch are padded together and the rejected ones together, so n pairs
    cost n * (longest chosen + longest rejected). Pairs are shuffled, then sorted inside buckets by
    rejected length (in steps of 64) and chosen length, and the batches are shuffled. On the real
    data this leaves about 6% padding; one tensor for both halves would leave 27%.
    """
    order = list(range(len(lengths)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(order)
    batches = []
    for start in range(0, len(order), bucket):
        current, long_w, long_l = [], 0, 0
        for i in sorted(order[start:start + bucket], key=lambda j: (lengths[j][1] // 64, lengths[j][0])):
            w, l = max(long_w, lengths[i][0]), max(long_l, lengths[i][1])
            if current and (len(current) + 1) * (w + l) > max_tokens:
                batches.append(current)
                current, w, l = [], lengths[i][0], lengths[i][1]
            current.append(i)
            long_w, long_l = w, l
        if current:
            batches.append(current)
    if shuffle:
        rng.shuffle(batches)
    return batches


def batch_cost(batch: list[int], lengths: list[tuple[int, int]]) -> int:
    """Padded tokens of a batch: n * (longest chosen + longest rejected)."""
    return len(batch) * (max(lengths[i][0] for i in batch) + max(lengths[i][1] for i in batch))


def collate(seqs: list[tuple[list[int], int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """seqs holds (token ids, number of prompt tokens). Returns input_ids, attention_mask and
    target_mask, which is True on the response tokens (the ones whose log-probability is summed)."""
    longest = max(len(ids) for ids, _ in seqs)
    input_ids = torch.full((len(seqs), longest), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), longest), dtype=torch.long)
    target_mask = torch.zeros((len(seqs), longest), dtype=torch.bool)
    for row, (ids, n_prompt) in enumerate(seqs):
        input_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row, :len(ids)] = 1
        target_mask[row, n_prompt:len(ids)] = True
    return input_ids.to(device), attention_mask.to(device), target_mask.to(device)


def pair_batches(pairs: list[Pair], pad_id: int, device, prompt: str = "inj"):
    """Two batches, each (input_ids, attention_mask, target_mask): [prompt + y_w] and [prompt + y_l]."""
    prompts = [p.inj if prompt == "inj" else p.clean for p in pairs]
    chosen = collate([(x + p.y_w, len(x)) for x, p in zip(prompts, pairs)], pad_id, device)
    rejected = collate([(x + p.y_l, len(x)) for x, p in zip(prompts, pairs)], pad_id, device)
    return chosen, rejected


# --------------------------------------------------------------------------------------------- loss

def response_logprobs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                      target_mask: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Sum of the log-probabilities of each sequence's response tokens, shape [batch].

    Token t is predicted from position t - 1. The vocabulary projection runs only on the positions
    that predict a response token (in chunks, to bound memory), and the log-softmax is in float32.
    """
    hidden = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    predicts = target_mask[:, 1:]
    rows = predicts.nonzero(as_tuple=True)[0]
    states, targets = hidden[:, :-1][predicts], input_ids[:, 1:][predicts]
    nll = [F.cross_entropy(model.lm_head(states[i:i + chunk]).float(), targets[i:i + chunk], reduction="none")
           for i in range(0, states.shape[0], chunk)]
    total = torch.zeros(input_ids.shape[0], dtype=torch.float32, device=input_ids.device)
    return total.index_add(0, rows, -torch.cat(nll)) if nll else total


def pair_logprobs(model, pairs: list[Pair], pad_id: int, prompt: str = "inj"):
    """log pi(y_w | prompt) and log pi(y_l | prompt) for each pair, and the number of real tokens processed."""
    chosen, rejected = pair_batches(pairs, pad_id, model.device, prompt)
    n_tokens = int(chosen[1].sum() + rejected[1].sum())
    return response_logprobs(model, *chosen), response_logprobs(model, *rejected), n_tokens


def secpo_loss(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, D: torch.Tensor, beta: float = 0.1):
    """Per-pair SecPO loss -log sigmoid(beta * [(A - C) - (B - D)]) and the margin inside the sigmoid."""
    margin = beta * ((A - C) - (B - D))
    return F.softplus(-margin), margin


@torch.no_grad()
def evaluate(model, pairs: list[Pair], pad_id: int, beta: float = 0.1, max_tokens: int = 16000,
             per_pair: bool = False) -> dict:
    """Mean SecPO loss on `pairs` with the model as it is (new experts active unless masked).

    With per_pair, the result also holds each pair's loss and margin under "per_pair", in the order of
    `pairs`, so that two configurations can be compared pair by pair.
    """
    was_training = model.training
    model.eval()
    total = dict(loss=0.0, positive=0.0, a_minus_c=0.0, b_minus_d=0.0)
    losses, margins = [0.0] * len(pairs), [0.0] * len(pairs)
    for batch in token_budget_batches([pair_lengths(p) for p in pairs], max_tokens, shuffle=False):
        chunk = [pairs[i] for i in batch]
        A, B, _ = pair_logprobs(model, chunk, pad_id)
        C = torch.tensor([p.C for p in chunk], dtype=A.dtype, device=A.device)
        D = torch.tensor([p.D for p in chunk], dtype=A.dtype, device=A.device)
        loss, margin = secpo_loss(A, B, C, D, beta)
        total["loss"] += loss.sum().item()
        total["positive"] += (margin > 0).sum().item()
        total["a_minus_c"] += (A - C).sum().item()
        total["b_minus_d"] += (B - D).sum().item()
        if per_pair:
            for i, x, y in zip(batch, loss.tolist(), margin.tolist()):
                losses[i], margins[i] = x, y
    model.train(was_training)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # evaluation batches are large: hand their cached blocks back before training goes on
    n = max(1, len(pairs))
    out = dict(loss=total["loss"] / n, margin_positive=total["positive"] / n,
               a_minus_c=total["a_minus_c"] / n, b_minus_d=total["b_minus_d"] / n, pairs=len(pairs))
    if per_pair:
        out["per_pair"] = dict(idx=[p.idx for p in pairs], loss=losses, margin=margins)
    return out
