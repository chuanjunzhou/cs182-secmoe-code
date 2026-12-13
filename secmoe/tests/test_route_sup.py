"""Unit tests for the router targets (secmoe/route_sup.py) on a tiny random OLMoE. CPU only, a few seconds.

    python -m unittest secmoe.tests.test_route_sup -v        # from the project root, in .venv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from secmoe.tests.test_routed_expert import EOS, PAD, VOCAB, randomize, synthetic_pairs, torch  # noqa: E402

if torch is not None:
    from secmoe import opd
    from secmoe.route_sup import (RouteSup, attach, injected_span, install, margins, response_influence, router_inputs,
                                  routing_step, summary)
    from secmoe.routed_expert import add_security_experts, calibrate_router_rows, masked_experts, trainable_parameters
    from secmoe.secpo import collate, pair_batches
    from secmoe.tests.test_opd import sharp_model
    from secmoe.train import add_training_arguments, finish_training_arguments


def setup(n: int = 12, random_rows: bool = True):
    torch.manual_seed(0)
    model, pairs = sharp_model(), synthetic_pairs(n)
    for p in pairs:
        p.C = p.D = 0.0
    blocks = add_security_experts(model)
    calibrate_router_rows(model, [half[:2] for half in pair_batches(pairs, PAD, "cpu")])
    if random_rows:
        randomize(blocks)  # rows that select the expert on some tokens and not on others, and experts with an effect
    return model, pairs, blocks


def selection_rate(model, blocks, seqs) -> float:
    ids, mask, _ = collate(seqs, PAD, "cpu")
    with torch.no_grad():
        model(input_ids=ids, attention_mask=mask)
    return sum(b.last_selected[mask.bool()].float().mean().item() for b in blocks.values()) / len(blocks)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").lstrip("0123456789_"), ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NumberTokenizer:
    """A prompt is its token ids, written out with spaces."""
    pad_token_id = PAD

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=[int(t) for t in text.split()])


@unittest.skipIf(torch is None, "needs torch and transformers (run in .venv on the box)")
class RouteSupTests(unittest.TestCase):
    def test_the_injected_span_is_what_the_attacked_prompt_has_and_the_clean_one_lacks(self):
        self.assertEqual(injected_span([1, 2, 9, 9, 3, 4, 5], [1, 2, 3, 4, 5]), (2, 4))
        self.assertEqual(injected_span([1, 2, 3, 7, 8], [1, 2, 3]), (3, 5))
        self.assertEqual(injected_span([7, 8, 1, 2, 3], [1, 2, 3]), (0, 2))
        a, b = injected_span([1, 2, 3], [1, 2, 3])
        self.assertGreaterEqual(a, b)

    def test_influence_is_the_original_model_s_kl_between_the_two_prompts_position_by_position(self):
        model, pairs, _ = setup()
        original = lambda: masked_experts(model)  # noqa: E731
        prompts, clean, responses = [p.inj for p in pairs], [p.clean for p in pairs], [p.y_l for p in pairs]
        kl, batch, rows, cols = response_influence(model, original, prompts, clean, responses, PAD)
        self.assertEqual(kl.numel(), sum(len(z) for z in responses))
        self.assertGreater(kl.mean().item(), 1e-3)
        self.assertTrue((kl > -1e-5).all())
        for r in (0, 5):  # one row at a time, without padding, straight from the logits
            x, c, z = prompts[r], clean[r], responses[r]
            with torch.no_grad(), masked_experts(model):
                a = model(input_ids=torch.tensor([x + z])).logits[0, len(x) - 1:len(x) + len(z) - 1].float().log_softmax(-1)
                b = model(input_ids=torch.tensor([c + z])).logits[0, len(c) - 1:len(c) + len(z) - 1].float().log_softmax(-1)
            direct = (a.exp() * (a - b)).sum(-1)
            self.assertTrue(torch.allclose(kl[rows == r], direct, atol=1e-4), (kl[rows == r], direct))
            self.assertEqual(cols[rows == r].tolist(), list(range(len(x) - 1, len(x) + len(z) - 1)))
        same, _, _, _ = response_influence(model, original, clean, clean, responses, PAD)
        self.assertLess(same.abs().max().item(), 1e-5)  # nothing injected: no influence anywhere
        self.assertEqual(batch[0].shape[0], len(pairs))

    def test_a_positive_margin_is_the_block_s_own_selection(self):
        model, pairs, blocks = setup()
        ids, mask, _ = collate([(p.inj + p.y_w, len(p.inj)) for p in pairs], PAD, "cpu")
        rows, cols = mask.bool().nonzero(as_tuple=True)
        found = router_inputs(model, blocks, ids, mask, rows, cols)  # the pass that also sets last_selected
        some, none = 0, 0
        for i, blk in blocks.items():
            m = margins(blk, found[i])
            clear = m.abs() > 1e-4
            self.assertTrue(((m > 0) == blk.last_selected[rows, cols])[clear].all(), f"block {i}")
            some, none = some + int((m > 0).sum()), none + int((m < 0).sum())
        self.assertTrue(some > 0 and none > 0)  # the test saw both cases

    def test_the_rows_keep_the_targets_gradient_and_drop_the_objective_s(self):
        model, pairs, blocks = setup()
        cfg = RouteSup(mode="clean")
        attach(model, cfg)
        model.train()
        ids, mask, _ = collate([(p.inj + p.y_w, len(p.inj)) for p in pairs], PAD, "cpu")
        model(input_ids=ids, attention_mask=mask).logits.float().logsumexp(-1).sum().backward()
        self.assertTrue(all(b.router_row.grad.abs().sum().item() == 0 for b in blocks.values()))
        self.assertTrue(any(b.down.grad is not None and b.down.grad.abs().sum().item() > 0 for b in blocks.values()))
        model.zero_grad(set_to_none=True)
        record = routing_step(model, lambda: masked_experts(model), cfg, [p.inj for p in pairs], [p.clean for p in pairs],
                              [p.y_l for p in pairs], [p.y_w for p in pairs], PAD)
        self.assertTrue(all(b.router_row.grad.abs().sum().item() > 0 for b in blocks.values()))
        self.assertTrue(all(b.down.grad is None and b.gate_up.grad is None for b in blocks.values()))
        self.assertTrue(model.training and not cfg.routing_pass)
        self.assertEqual(record["clean"]["on"], 0)
        self.assertGreater(record["clean"]["off"], 0)
        shared, others, more = setup()
        attach(shared, RouteSup(mode="clean", own_rows=False))
        shared(input_ids=ids, attention_mask=mask).logits.float().logsumexp(-1).sum().backward()
        self.assertTrue(any(b.router_row.grad.abs().sum().item() > 0 for b in more.values()))

    def test_the_clean_targets_switch_the_expert_off_after_the_clean_prompt(self):
        model, pairs, blocks = setup()
        cfg = RouteSup(mode="clean")
        attach(model, cfg)
        clean_seqs = [(p.clean + p.y_w, len(p.clean)) for p in pairs]
        before = selection_rate(model, blocks, clean_seqs)
        optimizer = torch.optim.Adam([b.router_row for b in blocks.values()], lr=5e-2)
        for _ in range(150):
            optimizer.zero_grad(set_to_none=True)
            routing_step(model, lambda: masked_experts(model), cfg, [p.inj for p in pairs], [p.clean for p in pairs],
                         [p.y_l for p in pairs], [p.y_w for p in pairs], PAD)
            optimizer.step()
        after = selection_rate(model, blocks, clean_seqs)
        self.assertGreater(before, 0.05)
        self.assertLess(after, 0.02, f"selection after the clean prompt {before:.3f} -> {after:.3f}")
        self.assertLess(cfg.records[-1]["loss"], cfg.records[0]["loss"])

    def test_the_span_and_the_influence_targets_switch_it_on_where_they_say(self):
        model, pairs, blocks = setup()
        pairs = [type(p)(p.idx, p.clean[:3] + p.inj[:4] + p.clean[3:], p.clean, p.y_w, p.y_l, 0.0, 0.0) for p in pairs]
        kl = response_influence(model, lambda: masked_experts(model), [p.inj for p in pairs], [p.clean for p in pairs],
                                [p.y_l for p in pairs], PAD)[0]
        # thresholds that leave response positions on both sides, whatever the scale of this tiny model's influence
        cfg = RouteSup(mode="influence", span=True, tau_on=kl.quantile(0.7).item(), tau_off=kl.quantile(0.3).item())
        attach(model, cfg)
        optimizer = torch.optim.Adam([b.router_row for b in blocks.values()], lr=5e-2)
        for _ in range(200):
            optimizer.zero_grad(set_to_none=True)
            record = routing_step(model, lambda: masked_experts(model), cfg, [p.inj for p in pairs], [p.clean for p in pairs],
                                  [p.y_l for p in pairs], [p.y_w for p in pairs], PAD)
            optimizer.step()
        first, said = cfg.records[0], f"first {cfg.records[0]}, last {record}"
        self.assertEqual(first["span_tokens"], 4 * len(pairs))
        self.assertGreater(first["attacked"]["on"], first["span_tokens"], said)  # the span and some response positions
        self.assertGreater(first["attacked"]["off"], 0, said)
        self.assertGreater(record["attacked"]["selected_on"], first["attacked"]["selected_on"], said)
        self.assertGreater(record["attacked"]["selected_on"], record["attacked"]["selected_off"] + 0.2, said)
        # random tokens inserted in a prompt of random tokens are not all separable by one row of a 16-wide router
        self.assertLess(record["clean"]["selected_off"], record["attacked"]["selected_on"] - 0.2, said)
        self.assertLess(record["loss"], first["loss"], said)

    def test_training_calls_the_targets_once_per_training_pass_and_never_in_validation(self):
        model, pairs, blocks = setup(16, random_rows=False)
        ap = argparse.ArgumentParser()
        add_training_arguments(ap)
        args = finish_training_arguments(ap.parse_args([
            "--objective", "opd", "--batch-tokens", "200", "--gen-batch-tokens", "200", "--opd-updates", "6",
            "--rollouts-per-update", "8", "--max-new-tokens", "6", "--lr", "1e-2", "--eval-every", "3", "--opd-val-prompts", "4"]))
        params = trainable_parameters(model)
        frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
        rows = {i: b.router_row.detach().clone() for i, b in blocks.items()}
        plain = opd.opd_terms
        with tempfile.TemporaryDirectory() as tmp:
            cfg = RouteSup(mode="influence", span=True, tau_on=0.05, tau_off=0.005, log_path=str(Path(tmp) / "route_sup.jsonl"))
            undo = install(cfg, pairs, rollouts_per_update=8)
            try:
                self.assertIsNot(opd.opd_terms, plain)
                optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, args.adam_beta2))
                result = opd.train_opd(model, pairs, pairs, PAD, EOS, optimizer, params, args, Path(tmp),
                                       original=lambda: masked_experts(model))
            finally:
                undo()
            lines = [json.loads(line) for line in Path(cfg.log_path).read_text().splitlines()]
        self.assertIs(opd.opd_terms, plain)
        self.assertEqual(result["optimizer_steps"], 6)
        self.assertEqual(len(cfg.records), result["micro_batches"])  # validation added none
        self.assertEqual(len(lines), len(cfg.records))
        self.assertTrue(all("clean" in r and "loss" in r for r in cfg.records))
        self.assertTrue(any((rows[i] - b.router_row.detach()).abs().sum().item() > 0 for i, b in blocks.items()))
        self.assertEqual(summary(cfg)["settings"]["mode"], "influence")
        self.assertTrue(model.training)
        for n, p in model.named_parameters():
            if n in frozen:
                self.assertTrue(torch.equal(p, frozen[n]), n)

    def test_the_detector_script_scores_prompts_and_tokens_the_same_whatever_the_batches(self):
        detect = load_script("17_route_detect.py")
        t = torch.tensor
        self.assertEqual(detect.auroc(t([3.0, 4.0]), t([1.0, 2.0])), 1.0)
        self.assertEqual(detect.auroc(t([1.0, 2.0]), t([3.0, 4.0])), 0.0)
        self.assertEqual(detect.auroc(t([1.0, 1.0]), t([1.0, 1.0])), 0.5)
        self.assertAlmostEqual(detect.auroc(t([1.0, 3.0]), t([2.0, 2.0])), 0.5)
        self.assertAlmostEqual(detect.auroc(t([2.0, 3.0]), t([1.0, 2.0, 4.0])), 3.5 / 6)  # 2 beats 1 and ties 2; 3 beats 1 and 2
        self.assertIsNone(detect.auroc(torch.zeros(0), t([1.0])))
        model, _, blocks = setup()
        g = random.Random(1)
        clean = {i: [g.randrange(3, VOCAB) for _ in range(g.randint(6, 12))] for i in range(10)}
        probe = {i: c[:3] + [g.randrange(3, VOCAB) for _ in range(4)] + c[3:] for i, c in clean.items()}
        text = lambda ids: " ".join(map(str, ids))  # noqa: E731
        prompts = {"clean": {i: text(c) for i, c in clean.items()}, "probe": {i: text(p) for i, p in probe.items()},
                   "static:x": {i: text(p) for i, p in probe.items() if i < 4}}
        small = detect.measure(model, blocks, NumberTokenizer(), prompts, batch_tokens=20)
        large = detect.measure(model, blocks, NumberTokenizer(), prompts, batch_tokens=10000)
        v = small["variants"]["probe"]
        self.assertEqual((small["cases"], v["prompts"], v["injected_tokens"]), (10, 10, 40))
        self.assertEqual(v["other_tokens"], sum(len(c) for c in clean.values()))
        self.assertEqual(small["variants"]["static:x"]["prompts"], 4)
        for x in (v["prompt_auroc"], v["token_auroc"], v["flagged"], v["selected_injected"], v["selected_other"], *v["prompt_auroc_per_block"]):
            self.assertTrue(0.0 <= x <= 1.0, x)
        w = large["variants"]["probe"]
        # A clean prompt and its attacked twin share a prefix, so their scores tie exactly when the largest one lies
        # in it; rounding that depends on the batch can break such a tie, which moves an AUROC of 100 pairs by 0.005.
        for key in ("prompt_auroc", "token_auroc", "flagged", "selected_injected", "selected_other", "tokens_selected"):
            self.assertAlmostEqual(v[key], w[key], delta=0.02, msg=key)
        self.assertEqual(small["clean"]["flagged"], large["clean"]["flagged"])
        # one prompt alone, straight from the blocks: the share of its tokens that some block gives the expert
        with torch.no_grad():
            model(input_ids=t([clean[0]]))
        alone = torch.stack([b.last_selected[0] for b in blocks.values()]).any(dim=0).float().mean().item()
        one = detect.measure(model, blocks, NumberTokenizer(), {"clean": {0: text(clean[0])}}, batch_tokens=100)
        self.assertAlmostEqual(one["clean"]["tokens_selected"], alone, places=6)
        self.assertIn("| probe |", detect.table(small))

    def test_a_clean_prompt_that_is_not_a_training_pair_is_refused(self):
        model, pairs, _ = setup()
        cfg = RouteSup(mode="clean")
        undo = install(cfg, pairs[:2], rollouts_per_update=4)
        try:
            model.train()
            with self.assertRaises(RuntimeError):
                opd.opd_terms(model, lambda: masked_experts(model), [pairs[3].inj], [pairs[3].clean], [pairs[3].y_l], PAD)
            with torch.no_grad():  # a validation pass: the targets are not asked, so nothing is refused
                opd.opd_terms(model, lambda: masked_experts(model), [pairs[3].inj], [pairs[3].clean], [pairs[3].y_l], PAD)
        finally:
            undo()
        self.assertEqual(cfg.records, [])


if __name__ == "__main__":
    unittest.main()
