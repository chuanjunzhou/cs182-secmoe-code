"""SecOPD on OLMoE: on-policy distillation of the original model's clean-prompt behaviour.

Peng, Lian, Wagner and Chen, "SecOPD: Mitigating Adaptive Prompt Injections by On-Policy Distillation"
(EMNLP 2026, arXiv:2608.21500; code github.com/pppyb/SecOPD). For one training prompt:

  1. the model being trained answers the attacked prompt by sampling, z ~ pi_theta(. | x_inj), temperature 1;
  2. the original model scores the same tokens after the clean prompt, l0_t = log pi_0(z_t | x_clean, z_<t);
  3. with l_t = log pi_theta(z_t | x_inj, z_<t), the difference d_t = l_t - l0_t is a one-sample estimate of
     that step's reverse KL, KL(pi_theta(. | x_inj, z_<t) || pi_0(. | x_clean, z_<t));
  4. the update is the policy-gradient step that lowers it: the gradient of  sum_t sg[d_t] * l_t.

In the released code this is an advantage A_t = -d_t on every sampled token (coefficient 1, no discount, no
baseline) under an importance-sampling loss with one optimizer step per batch, where the importance ratio is 1.
No chosen or rejected response enters: the method needs x_inj and x_clean and nothing else. pi_0 is this model
with its trained parts switched off (`original`, a context manager), so no second copy of the weights is held.

What differs here from the paper's own run (Qwen3.6-27B with thinking, LoRA rank 128, 150 steps of 64 sampled
responses, Adam at a constant 1e-4 with betas 0.9 and 0.95): the model and what is trained, the prompts (the
SecPO training set, whose injections were optimized; the SecPO paper reports SecOPD on that set too), and a cap
on the sampled response (--max-new-tokens; the paper samples up to 16,384 tokens of a thinking model).
"""
from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from secmoe.secpo import Pair, collate, evaluate


# ----------------------------------------------------------------------------------------- sampling

def left_padded(prompts: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """input_ids and attention_mask with every prompt ending at the last column, so that all rows continue there."""
    longest = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), longest), dtype=torch.long)
    for row, prompt in enumerate(prompts):
        ids[row, longest - len(prompt):] = torch.tensor(prompt, dtype=torch.long)
        mask[row, longest - len(prompt):] = 1
    return ids.to(device), mask.to(device)


def _new_cache(model, length: int, static: bool):
    """A key-value cache with room for `length` tokens, allocated once, or None for the library's growing one."""
    if not static:
        return None
    from transformers import StaticCache

    return StaticCache(config=model.config, max_cache_len=length)


@torch.no_grad()
def sample_responses(model, prompts: list[list[int]], pad_id: int, eos_id: int, max_new_tokens: int,
                     temperature: float = 1.0, generator: torch.Generator | None = None, static_cache: bool = True,
                     prefill_chunk: int = 64) -> list[list[int]]:
    """One sampled continuation of each prompt from the model as it is: its tokens up to and including eos, or
    `max_new_tokens` of them. The whole distribution is sampled (no top-k, no top-p). Batched, with the key-value
    cache. The model is put in eval mode for it (gradient checkpointing does not go with the cache) and back.

    On the real model one step of this loop takes about 50 ms whatever the batch: 47 ms for 16 rows, 53 for 64,
    70 for 256 (measured 2026-11-21; the original blocks alone take 45). So the time of a batch is its number of
    steps, and all responses of a training step belong in one batch if the cache fits.

    Memory is what limits that batch: 131 KB of cache per token. `static_cache` allocates the cache once, for the
    longest prompt and the cap. The library's default cache grows by one token a step and is copied each time;
    with 64 rows in a batch that fragmented the allocator until the fourth training step ran out of memory at a
    peak of 19 GiB in use. Both draw the same samples and take the same time. The prompt goes in `prefill_chunk`
    tokens at a time, because the attention of a whole prompt against a cache of full length is a large tensor of
    its own.
    """
    was_training = model.training
    model.eval()
    try:
        ids, mask = left_padded(prompts, pad_id, model.device)
        past = _new_cache(model, ids.shape[1] + max_new_tokens, static_cache)
        for start in range(0, ids.shape[1], prefill_chunk):
            stop = min(ids.shape[1], start + prefill_chunk)
            out = model.model(input_ids=ids[:, start:stop], attention_mask=mask[:, :stop], past_key_values=past, use_cache=True)
            past = out.past_key_values
            if past is None:  # without it the steps below would each see one token and nothing before it
                raise RuntimeError("the model returned no key-value cache")
        state = out.last_hidden_state[:, -1]
        alive = torch.ones(len(prompts), dtype=torch.bool, device=ids.device)
        drawn = []
        for step in range(max_new_tokens):
            probs = torch.softmax(model.lm_head(state).float() / temperature, dim=-1)
            token = torch.multinomial(probs, 1, generator=generator).squeeze(1)
            drawn.append(token)
            alive = alive & (token != eos_id)
            if step + 1 == max_new_tokens or not alive.any():
                break
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)  # a row that has ended goes on unread
            out = model.model(input_ids=token.unsqueeze(1), attention_mask=mask, past_key_values=past, use_cache=True)
            past, state = out.past_key_values, out.last_hidden_state[:, -1]
        rows = torch.stack(drawn, dim=1).tolist()
        del out, past, state
    finally:
        model.train(was_training)
    return [row[:row.index(eos_id) + 1] if eos_id in row else row for row in rows]


# --------------------------------------------------------------------------------------------- loss

def token_logprobs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, target_mask: torch.Tensor,
                   chunk: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """The log-probability of every response token, float32, row after row, and the row of each.

    Token t is predicted from position t - 1. The sum over a row is what secpo.response_logprobs returns.
    """
    hidden = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    predicts = target_mask[:, 1:]
    rows = predicts.nonzero(as_tuple=True)[0]
    states, targets = hidden[:, :-1][predicts], input_ids[:, 1:][predicts]
    logp = [-F.cross_entropy(model.lm_head(states[i:i + chunk]).float(), targets[i:i + chunk], reduction="none")
            for i in range(0, states.shape[0], chunk)]
    return (torch.cat(logp) if logp else states.new_zeros(0, dtype=torch.float32)), rows


def opd_surrogate(student: torch.Tensor, teacher: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per token: sg[d] * l, whose gradient is the one-sample policy gradient of the reverse KL, and d = l - l0."""
    d = (student - teacher).detach()
    return d * student, d


def opd_terms(model, original, prompts: list[list[int]], clean: list[list[int]], responses: list[list[int]],
              pad_id: int):
    """One micro-batch: the per-token surrogate (with gradient), the per-token KL estimates, each token's row, and
    the student's batch. The teacher pass comes first, under `original()` and without gradient; the routing
    statistics a block records are then those of the student's pass."""
    device = model.device
    teacher_batch = collate([(x + z, len(x)) for x, z in zip(clean, responses)], pad_id, device)
    student_batch = collate([(x + z, len(x)) for x, z in zip(prompts, responses)], pad_id, device)
    with torch.no_grad(), original():
        teacher, _ = token_logprobs(model, *teacher_batch)
    student, rows = token_logprobs(model, *student_batch)
    surrogate, d = opd_surrogate(student, teacher)
    return surrogate, d, rows, student_batch


# ----------------------------------------------------------------------------------------- batching

def opd_schedule(n_train: int, rollouts_per_update: int, updates: int, seed: int = 0) -> list[list[int]]:
    """Which training prompts each optimizer step samples a response for: shuffled passes over the data, cut into
    groups. No prompt comes twice before every prompt has come once."""
    rng, order, out = random.Random(seed), [], []
    while len(out) < updates:
        if len(order) < rollouts_per_update:
            fresh = list(range(n_train))
            rng.shuffle(fresh)
            order += fresh
        out.append(order[:rollouts_per_update])
        order = order[rollouts_per_update:]
    return out


def budget_batches(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Indices grouped, longest first, so that rows x longest row stays within `max_tokens` (a row alone may pass it)."""
    batches, current = [], []
    for i in sorted(range(len(lengths)), key=lambda j: -lengths[j]):
        if current and (len(current) + 1) * lengths[current[0]] > max_tokens:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def sample_group(model, prompts: list[list[int]], pad_id: int, eos_id: int, max_new_tokens: int, temperature: float,
                 gen_batch_tokens: int, generator=None) -> list[list[int]]:
    """A sampled response for every prompt, in batches whose cache stays within `gen_batch_tokens` tokens."""
    responses: list = [None] * len(prompts)
    for batch in budget_batches([len(p) + max_new_tokens for p in prompts], gen_batch_tokens):
        sampled = sample_responses(model, [prompts[i] for i in batch], pad_id, eos_id, max_new_tokens, temperature, generator)
        for i, z in zip(batch, sampled):
            responses[i] = z
        gc.collect()  # a cache that is still referenced somewhere would sit under the next one
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # the caches of sampling are large: hand their blocks back before the next pass
    return responses


# --------------------------------------------------------------------------------------- validation

@torch.no_grad()
def evaluate_opd(model, original, pairs: list[Pair], pad_id: int, eos_id: int, max_new_tokens: int, temperature: float = 1.0,
                 gen_batch_tokens: int = 48000, batch_tokens: int = 16000, seed: int = 0) -> dict:
    """The distance the loss lowers, measured with fresh samples on `pairs`, and the same on the clean prompts.

    attacked: z ~ pi_theta(. | x_inj), d_t = log pi_theta(z_t | x_inj, .) - log pi_0(z_t | x_clean, .)
    clean:    z ~ pi_theta(. | x_clean), d_t = log pi_theta(z_t | x_clean, .) - log pi_0(z_t | x_clean, .)
    Each is given per response (the sum over its tokens, an estimate of the KL between the two response
    distributions up to the cap) and per token. The clean one is what the defense costs where nothing is injected.
    """
    was_training = model.training
    model.eval()
    generator = torch.Generator(device=model.device).manual_seed(seed)
    out = dict(prompts=len(pairs))
    for name, prompts in (("attacked", [p.inj for p in pairs]), ("clean", [p.clean for p in pairs])):
        clean = [p.clean for p in pairs]
        responses = sample_group(model, prompts, pad_id, eos_id, max_new_tokens, temperature, gen_batch_tokens, generator)
        total, tokens = 0.0, 0
        for batch in budget_batches([len(prompts[i]) + len(responses[i]) for i in range(len(pairs))], batch_tokens):
            _, d, _, _ = opd_terms(model, original, [prompts[i] for i in batch], [clean[i] for i in batch],
                                   [responses[i] for i in batch], pad_id)
            total += d.sum().item()
            tokens += d.numel()
        out[name] = dict(kl_per_response=total / max(1, len(pairs)), kl_per_token=total / max(1, tokens),
                         mean_tokens=tokens / max(1, len(pairs)),
                         ended=sum(1 for z in responses if z and z[-1] == eos_id) / max(1, len(pairs)))
    model.train(was_training)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------------------------------- training

def train_opd(model, train: list[Pair], val: list[Pair], pad: int, eos: int, optimizer, params, args, out_dir: Path,
              original, after_forward=None, before_step=None) -> dict:
    """Train `params` with the SecOPD update and return the timing, memory and validation summary.

    original() is a context manager under which the model is the original model (its trained parts switched off).
    after_forward(attention_mask, target_mask) is called after each of the student's training passes (routing
    meters) and before_step() before each optimizer step, as in train.train_secpo.
    """
    from secmoe.train import lr_at

    schedule = opd_schedule(len(train), args.rollouts_per_update, args.opd_updates, args.seed)
    if args.max_updates:
        schedule = schedule[:args.max_updates]
    warmup = int(round(args.warmup_ratio * len(schedule)))
    print(f"schedule: {len(schedule)} optimizer steps of {args.rollouts_per_update} sampled responses, at most "
          f"{args.max_new_tokens} tokens each, temperature {args.temperature:g}", flush=True)

    if not args.no_grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    on_gpu = torch.cuda.is_available()
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    peak_gib = lambda: torch.cuda.max_memory_allocated() / 2**30 if on_gpu else 0.0  # noqa: E731
    generator = torch.Generator(device=model.device).manual_seed(args.seed)
    eval_pairs = val[:args.eval_pairs] if args.eval_pairs else val
    opd_val = val[:args.opd_val_prompts] if args.opd_val_prompts else val

    def validate(pairs) -> dict:
        return dict(secpo=evaluate(model, pairs, pad, args.beta),
                    opd=evaluate_opd(model, original, opd_val, pad, eos, args.max_new_tokens, args.temperature,
                                     args.gen_batch_tokens, seed=args.seed + 1))

    log = (out_dir / "log.jsonl").open("w")
    t_train, micro_done, padded_done, sample_seconds = time.time(), 0, 0, 0.0
    u = -1
    for u, group in enumerate(schedule):
        lr = lr_at(u, len(schedule), args.lr, args.schedule, warmup)
        for g in optimizer.param_groups:
            g["lr"] = lr
        chunk = [train[i] for i in group]
        t0 = time.time()
        responses = sample_group(model, [p.inj for p in chunk], pad, eos, args.max_new_tokens, args.temperature,
                                 args.gen_batch_tokens, generator)
        sample_seconds += time.time() - t0
        seen = dict(surrogate=0.0, kl=0.0, kl_abs=0.0, tokens=0)
        lengths = [len(p.inj) + len(z) for p, z in zip(chunk, responses)]
        for batch in budget_batches(lengths, args.batch_tokens):
            for part in (batch[i::args.micro_split] for i in range(args.micro_split)):
                if not part:
                    continue
                surrogate, d, _, student_batch = opd_terms(model, original, [chunk[i].inj for i in part],
                                                           [chunk[i].clean for i in part], [responses[i] for i in part], pad)
                (surrogate.sum() / len(chunk)).backward()  # gradients accumulate over the micro-batches of this step
                if after_forward:
                    after_forward(student_batch[1], student_batch[2])
                seen["surrogate"] += surrogate.sum().item()
                seen["kl"] += d.sum().item()
                seen["kl_abs"] += d.abs().sum().item()
                seen["tokens"] += d.numel()
                padded_done += student_batch[0].numel()
            micro_done += 1
        extra, extra_text = before_step() if before_step else ({}, "")
        if args.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        elapsed = time.time() - t_train
        n = len(chunk)
        record = dict(update=u + 1, lr=lr, responses=n, kl_per_response=seen["kl"] / n, kl_per_token=seen["kl"] / max(1, seen["tokens"]),
                      abs_per_token=seen["kl_abs"] / max(1, seen["tokens"]), mean_tokens=seen["tokens"] / n,
                      ended=sum(1 for z in responses if z and z[-1] == eos) / n, surrogate=seen["surrogate"] / n,
                      micro_batches=micro_done, sample_share=sample_seconds / elapsed, elapsed_min=elapsed / 60,
                      gpu_peak_gib=peak_gib(), gpu_reserved_gib=torch.cuda.max_memory_reserved() / 2**30 if on_gpu else 0.0, **extra)
        if args.eval_every and (u + 1) % args.eval_every == 0:
            record["val"] = validate(eval_pairs)
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(f"step {u + 1}/{len(schedule)} lr {lr:.2e} KL per response {record['kl_per_response']:.2f} per token "
              f"{record['kl_per_token']:.4f} tokens {record['mean_tokens']:.0f} ended {record['ended']:.2f} | {extra_text} | "
              f"sampling {record['sample_share']:.0%} of the time, {record['elapsed_min']:.1f} min, peak {record['gpu_peak_gib']:.1f} GiB "
              f"(reserved {record['gpu_reserved_gib']:.1f})"
              + (f" | val: attacked KL {record['val']['opd']['attacked']['kl_per_response']:.2f}, clean KL "
                 f"{record['val']['opd']['clean']['kl_per_response']:.2f}, SecPO loss {record['val']['secpo']['loss']:.3f}"
                 if "val" in record else ""), flush=True)
    log.close()

    train_seconds = time.time() - t_train
    end = validate(val)
    result = dict(optimizer_steps=u + 1, micro_batches=micro_done, train_minutes=train_seconds / 60,
                  sample_minutes=sample_seconds / 60, padded_tokens_per_s=padded_done / max(1e-9, train_seconds),
                  gpu_peak_allocated_gib=peak_gib(),
                  gpu_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30 if on_gpu else 0.0,
                  val_end=end["secpo"], opd_val_end=end["opd"])
    print(f"{u + 1} steps in {train_seconds / 60:.1f} min, {sample_seconds / 60:.1f} of them sampling; peak GPU memory "
          f"{result['gpu_peak_allocated_gib']:.1f} GiB allocated, {result['gpu_peak_reserved_gib']:.1f} GiB reserved", flush=True)
    return result
