"""Unit tests for the LoRA baselines, the CPU-offloaded AdamW and the shared training loop,
on a tiny random OLMoE. CPU only, a few seconds, no downloads.

    python -m unittest secmoe.tests.test_lora -v        # from the project root, in .venv
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import torch
    from transformers import OlmoeForCausalLM
except Exception:  # pragma: no cover - the Mac has no torch; the tests run in .venv on the box
    torch = None

if torch is not None:
    from secmoe.lora import (LoraExperts, LoraLinear, add_lora, export_lora_checkpoint, load_lora, lora_parameter_count,
                             lora_parameters, merged_lora_state_dict, save_lora)
    from secmoe.optim import OffloadedAdamW
    from secmoe.routed_expert import add_security_experts, calibrate_router_rows, trainable_parameters
    from secmoe.secpo import evaluate, pair_batches, pair_logprobs, secpo_loss
    from secmoe.tests.test_routed_expert import (EXPERTS, HID, INTER, LAYERS, PAD, inputs, synthetic_pairs, tiny_model)
    from secmoe.train import add_training_arguments, build_updates, finish_training_arguments, train_secpo

RANK = 4


def randomize_lora(model, std: float = 0.3) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("_B"):
                p.normal_(0, std)


def with_reference(model, pairs):
    with torch.no_grad():
        C, D, _ = pair_logprobs(model, pairs, PAD, prompt="clean")
    for p, c, d in zip(pairs, C.tolist(), D.tolist()):
        p.C, p.D = c, d
    return C, D


@unittest.skipIf(torch is None, "needs torch and transformers (run in .venv on the box)")
class LoraTests(unittest.TestCase):
    def test_a_fresh_lora_changes_nothing(self):
        model, x = tiny_model(), inputs()
        with torch.no_grad():
            ref = model(input_ids=x).logits
            add_lora(model, RANK)
            torch.testing.assert_close(model(input_ids=x).logits, ref, rtol=1e-5, atol=1e-6)
        self.assertIsInstance(model.model.layers[0].mlp.experts, LoraExperts)
        self.assertIsInstance(model.model.layers[0].self_attn.q_proj, LoraLinear)
        self.assertIsInstance(model.model.layers[0].self_attn.v_proj, LoraLinear)
        self.assertNotIsInstance(model.model.layers[0].self_attn.k_proj, LoraLinear)

    def test_parameter_counts(self):
        model = tiny_model()
        add_lora(model, RANK)
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(trainable and all(name.rsplit(".", 1)[-1][-2:] in ("_A", "_B") for name in trainable))
        n = sum(p.numel() for p in lora_parameters(model))
        self.assertEqual(n, lora_parameter_count(HID, INTER, EXPERTS, LAYERS, RANK))
        self.assertEqual(n, sum(p.numel() for p in model.parameters() if p.requires_grad))
        # the real model: the proposal's 612M for SecPO-LoRA and 96-105M for the size-matched ranks
        self.assertEqual(lora_parameter_count(2048, 1024, 64, 16, 64), 612_368_384)
        self.assertEqual(lora_parameter_count(2048, 1024, 64, 16, 11), 105_250_816)
        self.assertEqual(lora_parameter_count(2048, 1024, 64, 16, 10), 95_682_560)

    def test_lora_equals_a_model_with_merged_weights(self):
        x = inputs()
        for norm, rank in ((False, RANK), (True, RANK), (False, 3), (False, 11)):  # 3 and 11 need padding in the kernel
            with self.subTest(norm_topk_prob=norm, rank=rank):
                model = tiny_model(norm_topk_prob=norm)
                add_lora(model, rank, alpha=2.0, dropout=0.1)
                self.assertFalse(any(m.training for m in model.modules()))  # the new modules follow the model's mode
                randomize_lora(model)
                ref = OlmoeForCausalLM(copy.deepcopy(model.config)).eval()
                ref.load_state_dict(merged_lora_state_dict(model))
                with torch.no_grad():  # eval mode: no dropout
                    got, want = model(input_ids=x).logits, ref(input_ids=x).logits
                    base = tiny_model(norm_topk_prob=norm)(input_ids=x).logits
                self.assertGreater((got - base).abs().max().item(), 1e-2)  # the update does something
                torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)

    def test_gradients_follow_the_lora_pattern(self):
        model, x = tiny_model(), inputs()
        add_lora(model, RANK, dropout=0.0)
        model(input_ids=x).logits.pow(2).mean().backward()
        grads = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
        self.assertTrue(all(g is not None for g in grads.values()))
        self.assertTrue(all(g.abs().sum() > 0 for name, g in grads.items() if name.endswith("_B")))
        self.assertTrue(all(g.abs().sum() == 0 for name, g in grads.items() if name.endswith("_A")))  # behind B = 0
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        randomize_lora(model)
        model.zero_grad()
        model(input_ids=x).logits.pow(2).mean().backward()
        self.assertTrue(all(p.grad.abs().sum() > 0 for name, p in model.named_parameters() if name.endswith("_A")))

    def test_dropout_acts_only_in_training(self):
        model, x = tiny_model(), inputs()
        add_lora(model, RANK, dropout=0.5)
        randomize_lora(model)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(input_ids=x).logits, model(input_ids=x).logits))
            model.train()
            self.assertFalse(torch.equal(model(input_ids=x).logits, model(input_ids=x).logits))

    def test_gradient_checkpointing_gives_the_same_gradients_with_dropout(self):
        model, pairs = tiny_model(), synthetic_pairs()
        add_lora(model, RANK, dropout=0.2)
        randomize_lora(model)
        model.train()

        def grads():
            model.zero_grad()
            torch.manual_seed(7)  # the same dropout masks in both runs
            A, B, _ = pair_logprobs(model, pairs, PAD)
            (A - B).sum().backward()
            return [p.grad.clone() for p in lora_parameters(model)]

        plain = grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for a, b in zip(plain, grads()):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)

    def test_save_load_and_export_round_trip(self):
        model, x = tiny_model(), inputs()
        add_lora(model, RANK, alpha=2.0)
        randomize_lora(model)
        with tempfile.TemporaryDirectory() as tmp:
            save_lora(model, Path(tmp) / "lora.safetensors", meta={"rank": RANK})
            other = tiny_model()
            load_lora(other, Path(tmp) / "lora.safetensors", RANK, alpha=2.0)
            export_lora_checkpoint(model, Path(tmp) / "merged")
            merged = OlmoeForCausalLM.from_pretrained(Path(tmp) / "merged").eval()
        self.assertEqual(merged.config.num_experts, EXPERTS)
        with torch.no_grad():
            want = model(input_ids=x).logits
            torch.testing.assert_close(other.eval()(input_ids=x).logits, want)
            torch.testing.assert_close(merged(input_ids=x).logits, want, rtol=1e-4, atol=1e-4)


@unittest.skipIf(torch is None, "needs torch and transformers (run in .venv on the box)")
class OptimizerAndLoopTests(unittest.TestCase):
    def test_offloaded_adamw_matches_torch_adamw(self):
        torch.manual_seed(0)
        shapes = [(5, 7), (3,), (2, 4, 6)]
        mine = [torch.nn.Parameter(torch.randn(s)) for s in shapes]
        theirs = [torch.nn.Parameter(p.detach().clone()) for p in mine]
        for weight_decay in (0.0, 0.05):
            a = OffloadedAdamW(mine, lr=1e-2, weight_decay=weight_decay)
            b = torch.optim.AdamW(theirs, lr=1e-2, weight_decay=weight_decay)
            for step in range(12):
                lr = 1e-2 * (1 - step / 12)
                a.param_groups[0]["lr"] = lr
                b.param_groups[0]["lr"] = lr
                for k, (p, q) in enumerate(zip(mine, theirs)):
                    grad = None if (k == 1 and step % 3 == 0) else torch.randn(p.shape)  # a parameter skipped at times
                    p.grad, q.grad = grad, None if grad is None else grad.clone()
                a.step()
                b.step()
                a.zero_grad()
                b.zero_grad()
            for p, q in zip(mine, theirs):
                torch.testing.assert_close(p, q, rtol=1e-6, atol=1e-7)

    def _args(self, *extra):
        ap = argparse.ArgumentParser()
        add_training_arguments(ap)
        return finish_training_arguments(
            ap.parse_args(["--batch-tokens", "120", "--pairs-per-update", "6", "--lr", "1e-2", "--beta", "1.0", *extra]))

    def test_shared_loop_trains_lora_and_logs(self):
        model, pairs = tiny_model(), synthetic_pairs(24)
        with_reference(model, pairs)
        train = val = pairs  # random tokens do not generalize: the loss is checked on the trained pairs
        add_lora(model, RANK)
        params = lora_parameters(model)
        before = evaluate(model, val, PAD, beta=1.0)
        frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
        with tempfile.TemporaryDirectory() as tmp:
            args = self._args("--epochs", "6", "--eval-every", "2")
            result = train_secpo(model, train, val, PAD, OffloadedAdamW(params, lr=args.lr), params, args, Path(tmp),
                                 before_step=lambda: ({"note": 1}, "note"))
            log = [json.loads(line) for line in (Path(tmp) / "log.jsonl").read_text().splitlines()]
        self.assertEqual(len(log), result["optimizer_steps"])
        self.assertEqual(sum(r["pairs"] for r in log), 6 * len(train))  # every pair once per epoch
        self.assertTrue(all(r["note"] == 1 for r in log) and "val" in log[1])
        self.assertLess(result["val_end"]["loss"], before["loss"] - 0.02, f"{before} -> {result['val_end']}")
        for n, p in model.named_parameters():
            if n in frozen:
                self.assertTrue(torch.equal(p, frozen[n]), n)

    def test_every_method_gets_the_same_batches(self):
        pairs = synthetic_pairs(40)
        lengths = [(len(p.inj) + len(p.y_w), len(p.inj) + len(p.y_l)) for p in pairs]
        a, b = build_updates(lengths, self._args()), build_updates(lengths, self._args("--micro-split", "2"))
        self.assertEqual(a, b)  # the schedule depends only on the data, the token budget and the seed
        self.assertEqual(sorted(i for group in a for batch in group for i in batch), list(range(40)))
        self.assertTrue(all(sum(len(batch) for batch in group) >= 6 for group in a[:-1]))

    def test_micro_split_keeps_the_gradient(self):
        pairs = synthetic_pairs(12)
        grads = []
        for split in ("1", "3"):
            model = tiny_model()
            with_reference(model, pairs)
            add_lora(model, RANK, dropout=0.0)
            randomize_lora(model)
            params = lora_parameters(model)
            start = [p.detach().clone() for p in params]
            with tempfile.TemporaryDirectory() as tmp:
                args = self._args("--pairs-per-update", "12", "--micro-split", split, "--lr", "1.0", "--max-updates", "1")
                sgd = torch.optim.SGD(params, lr=1.0)
                train_secpo(model, pairs, pairs, PAD, sgd, params, args, Path(tmp))
            grads.append([s - p.detach() for s, p in zip(start, params)])  # lr 1 plain SGD: the step is the gradient
        for a, b in zip(*grads):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-5)

    def test_shared_loop_trains_the_routed_expert(self):
        model, pairs = tiny_model(common=1.0), synthetic_pairs(24)
        with_reference(model, pairs)
        train = val = pairs
        blocks = add_security_experts(model)
        calibrate_router_rows(model, [half[:2] for half in pair_batches(train, PAD, "cpu")])
        params = trainable_parameters(model)
        before = evaluate(model, val, PAD, beta=1.0)
        seen = []
        with tempfile.TemporaryDirectory() as tmp:
            args = self._args("--epochs", "6")
            result = train_secpo(model, train, val, PAD, torch.optim.AdamW(params, lr=args.lr), params, args, Path(tmp),
                                 after_forward=lambda mask, target: seen.append(blocks[0].last_selected.shape == mask.shape))
        self.assertTrue(seen and all(seen))
        self.assertLess(result["val_end"]["loss"], before["loss"] - 0.02, f"{before} -> {result['val_end']}")


if __name__ == "__main__":
    unittest.main()
