"""Unit tests for the routed security expert and the SecPO loss on a tiny random OLMoE.
CPU only, a few seconds, no downloads.

    python -m unittest secmoe.tests.test_routed_expert -v        # from the project root, in .venv
"""
from __future__ import annotations

import copy
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import torch
    from transformers import OlmoeConfig, OlmoeForCausalLM
except Exception:  # pragma: no cover - the Mac has no torch; the tests run in .venv on the box
    torch = None

if torch is not None:
    from secmoe.inert_checkpoint import masked_checkpoint
    from secmoe.routed_expert import (SecurityExpertBlock, add_inert_experts, add_security_experts,
                                      calibrate_router_rows, check_inert_experts, export_olmoe_checkpoint,
                                      inert_experts, inert_router_rows, load_security_experts, masked_experts,
                                      merged_state_dict, save_security_experts, security_blocks,
                                      trainable_parameters)
    from secmoe.secpo import (Pair, batch_cost, collate, evaluate, pair_batches, pair_logprobs, response_logprobs,
                              secpo_loss, token_budget_batches)

HID, INTER, EXPERTS, TOPK, LAYERS, VOCAB, PAD, EOS = 32, 16, 8, 2, 3, 97, 1, 2
COMMON = 4.0  # shared component of the tiny model's activations in the inert-expert tests (real OLMoE has a strong one)


def set_impl(model, impl: str) -> None:
    setter = getattr(model, "set_experts_implementation", None)
    if setter is not None:
        setter(impl)
    else:
        model.config._experts_implementation = impl


def tiny_model(norm_topk_prob: bool = False, impl: str | None = None, seed: int = 0, common: float = 0.0):
    torch.manual_seed(seed)
    cfg = OlmoeConfig(vocab_size=VOCAB, hidden_size=HID, intermediate_size=INTER, num_hidden_layers=LAYERS,
                      num_attention_heads=4, num_key_value_heads=4, num_experts=EXPERTS,
                      num_experts_per_tok=TOPK, max_position_embeddings=64, norm_topk_prob=norm_topk_prob,
                      pad_token_id=PAD, eos_token_id=EOS)
    model = OlmoeForCausalLM(cfg).eval()
    with torch.no_grad():
        for layer in model.model.layers:  # routing and experts with visible effects
            layer.mlp.gate.weight.normal_(0, 0.5)
            layer.mlp.experts.gate_up_proj.normal_(0, 0.3)
            layer.mlp.experts.down_proj.normal_(0, 0.3)
        if common:  # hidden states with a shared component, as real LLM activations have
            model.model.embed_tokens.weight.normal_(0, 1.0).add_(common)
    if impl:
        set_impl(model, impl)
    return model


def inputs(batch: int = 4, seq: int = 20, seed: int = 1):
    return torch.randint(3, VOCAB, (batch, seq), generator=torch.Generator().manual_seed(seed))


def router_inputs(model, x) -> dict:
    """The input of every block's router on the original model, [tokens, hidden] per layer."""
    seen, hooks = {}, []
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.register_forward_pre_hook(
            lambda module, args, i=i: seen.__setitem__(i, args[0].detach().reshape(-1, HID))))
    with torch.no_grad():
        model(input_ids=x)
    for hook in hooks:
        hook.remove()
    return seen


def forced_row(h, value: float):
    """A router row whose logit equals `value` on every one of these tokens (needs tokens <= hidden)."""
    return torch.linalg.pinv(h) @ torch.full((h.shape[0],), float(value))


def randomize(blocks) -> None:
    with torch.no_grad():
        for b in blocks.values():
            b.router_row.normal_(0, 0.5)
            b.down.normal_(0, 0.3)


def synthetic_pairs(n: int = 12, seed: int = 3):
    g = random.Random(seed)

    def ids(k):
        return [g.randrange(3, VOCAB) for _ in range(k)]

    return [Pair(i, ids(g.randint(5, 9)), ids(g.randint(4, 7)), ids(g.randint(2, 5)) + [EOS], ids(g.randint(2, 5)) + [EOS])
            for i in range(n)]


@unittest.skipIf(torch is None, "needs torch and transformers (run in .venv on the box)")
class RoutedExpertTests(unittest.TestCase):
    def test_masked_blocks_reproduce_the_original_model_exactly(self):
        model, x = tiny_model(), inputs()
        with torch.no_grad():
            ref = model(input_ids=x).logits
            blocks = add_security_experts(model)
            randomize(blocks)
            with masked_experts(model):
                self.assertTrue(torch.equal(model(input_ids=x).logits, ref))
            self.assertFalse(torch.equal(model(input_ids=x).logits, ref))  # unmasked, the experts act
            with masked_experts(model, layers=[1]):
                self.assertEqual([b.masked for b in blocks.values()], [False, True, False])
            self.assertFalse(any(b.masked for b in blocks.values()))

    def test_only_the_new_parameters_train(self):
        model = tiny_model()
        blocks = add_security_experts(model)
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(trainable, {f"model.layers.{i}.mlp.{k}" for i in blocks for k in ("router_row", "gate_up", "down")})
        per_block = 2 * INTER * HID + HID * INTER + HID  # one expert + one router row
        self.assertEqual(sum(p.numel() for p in trainable_parameters(model)), LAYERS * per_block)
        self.assertEqual(sorted(security_blocks(model)), list(range(LAYERS)))
        self.assertIsInstance(model.model.layers[0].mlp, SecurityExpertBlock)

    def test_matches_a_standard_model_with_one_more_expert(self):
        """The wrapper computes what an ordinary OLMoE with num_experts + 1 experts computes."""
        x = inputs()
        for impl in ("eager", "batched_mm", "grouped_mm"):
            for norm in (False, True):
                with self.subTest(impl=impl, norm_topk_prob=norm):
                    try:
                        model = tiny_model(norm_topk_prob=norm, impl=impl)
                    except Exception as error:  # an implementation this build does not offer
                        self.skipTest(f"{impl}: {error}")
                    blocks = add_security_experts(model)
                    randomize(blocks)
                    cfg = copy.deepcopy(model.config)
                    cfg.num_experts = EXPERTS + 1
                    ref = OlmoeForCausalLM(cfg).eval()
                    ref.load_state_dict(merged_state_dict(model))
                    set_impl(ref, impl)
                    with torch.no_grad():
                        got, want = model(input_ids=x).logits, ref(input_ids=x).logits
                    picked = torch.stack([b.last_selected.float().mean() for b in blocks.values()])
                    self.assertTrue((picked > 0).all() and (picked < 1).all(), f"selection rates {picked.tolist()}")
                    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)

    def test_an_expert_that_is_never_selected_changes_nothing(self):
        model, x = tiny_model(), inputs(2, 8)
        with torch.no_grad():
            ref = model(input_ids=x).logits
            h = router_inputs(model, x)
            blocks = add_security_experts(model)
            for i, b in blocks.items():
                b.router_row.copy_(forced_row(h[i], -50.0))
                b.down.normal_(0, 0.3)  # a real expert, which must not matter
            got = model(input_ids=x).logits
        self.assertFalse(any(b.last_selected.any() for b in blocks.values()))
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)

    def test_a_fresh_expert_outputs_zero_even_when_always_selected(self):
        model, x = tiny_model(), inputs(2, 8)
        with torch.no_grad():
            h = router_inputs(model, x)
            block = add_security_experts(model, layers=[0])[0]
            block.router_row.copy_(forced_row(h[0], 50.0))
            outs = []
            hook = block.register_forward_hook(lambda module, args, out: outs.append(out))
            model(input_ids=x)
            hook.remove()
        self.assertTrue(block.last_selected.all())
        self.assertEqual(tuple(block.last_selected.shape), (2, 8))
        torch.testing.assert_close(outs[0], torch.zeros_like(outs[0]), atol=1e-5, rtol=0)
        self.assertTrue(block.last_top1.all())  # with a logit of 50 it holds nearly all the routing weight
        torch.testing.assert_close(block.last_weight, torch.ones(2, 8), atol=1e-5, rtol=0)
        torch.testing.assert_close(block.last_mass, torch.ones(2, 8), atol=1e-5, rtol=0)

    def test_recorded_routing_weight_is_the_softmax_probability_over_all_experts(self):
        model, x = tiny_model(), inputs(2, 8)
        h = router_inputs(model, x)
        block = add_security_experts(model, layers=[0])[0]
        gate = block.block.gate
        with torch.no_grad():
            kth = (h[0] @ gate.weight.T).topk(TOPK, dim=-1).values[:, -1]
            block.router_row.copy_(forced_row(h[0], kth.median().item()))
            model(input_ids=x)
            logits = torch.cat([h[0] @ gate.weight.T, (h[0] @ block.router_row).unsqueeze(-1)], dim=-1)
            probs = logits.softmax(dim=-1)  # over the 8 original experts and the new one
            top = probs.topk(TOPK, dim=-1)
        selected = (top.indices == EXPERTS).any(dim=-1)
        self.assertTrue(selected.any() and not selected.all())
        self.assertTrue(torch.equal(block.last_selected.view(-1), selected))
        torch.testing.assert_close(block.last_prob.view(-1), probs[:, -1], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(block.last_weight.view(-1), probs[:, -1] * selected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(block.last_mass.view(-1), top.values.sum(dim=-1), atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.equal(block.last_top1.view(-1), top.indices[:, 0] == EXPERTS))

    def test_gradients_reach_the_router_row_and_the_expert(self):
        model, x = tiny_model(), inputs(2, 8)
        h = router_inputs(model, x)
        block = add_security_experts(model, layers=[0])[0]
        gate = block.block.gate
        with torch.no_grad():  # a logit at the median entry threshold: selected on about half the tokens
            kth = (h[0] @ gate.weight.T).topk(TOPK, dim=-1).values[:, -1]
            block.router_row.copy_(forced_row(h[0], kth.median().item()))
        model(input_ids=x).logits.pow(2).mean().backward()
        self.assertTrue(block.last_selected.any() and not block.last_selected.all())
        self.assertGreater(block.down.grad.abs().sum().item(), 0)
        self.assertEqual(block.gate_up.grad.abs().sum().item(), 0)  # behind the zero output projection, as in LoRA
        self.assertGreater(block.router_row.grad.abs().sum().item(), 0)  # through the softmax over all logits
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        with torch.no_grad():
            block.down.normal_(0, 0.3)
        model.zero_grad()
        model(input_ids=x).logits.pow(2).mean().backward()
        self.assertGreater(block.gate_up.grad.abs().sum().item(), 0)

    def test_calibration_gives_each_expert_an_average_load(self):
        model, x = tiny_model(common=1.0), inputs(8, 24)
        blocks = add_security_experts(model)
        info = calibrate_router_rows(model, (x, torch.ones_like(x)))
        for i in blocks:
            self.assertAlmostEqual(info[i]["rate"], TOPK / EXPERTS, delta=0.04, msg=f"block {i}: {info[i]}")
        self.assertFalse(any(b.masked for b in blocks.values()))
        info = calibrate_router_rows(model, [(x[:4], torch.ones_like(x[:4])), (x[4:], torch.ones_like(x[4:]))], target_rate=0.5)
        for i in blocks:
            self.assertAlmostEqual(info[i]["rate"], 0.5, delta=0.04, msg=f"block {i}: {info[i]}")

    def test_save_and_load_round_trip(self):
        model, x = tiny_model(), inputs()
        randomize(add_security_experts(model, layers=[0, 2]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "security_expert.safetensors"
            save_security_experts(model, path, meta={"note": "test"})
            other = tiny_model()  # same seed, same base weights
            self.assertEqual(sorted(load_security_experts(other, path)), [0, 2])
        with torch.no_grad():
            torch.testing.assert_close(other(input_ids=x).logits, model(input_ids=x).logits)

    def test_exported_checkpoint_loads_as_a_standard_model(self):
        model, x = tiny_model(), inputs()
        randomize(add_security_experts(model))
        with tempfile.TemporaryDirectory() as tmp:
            export_olmoe_checkpoint(model, tmp)
            ref = OlmoeForCausalLM.from_pretrained(tmp).eval()
        self.assertEqual(ref.config.num_experts, EXPERTS + 1)
        with torch.no_grad():
            torch.testing.assert_close(ref(input_ids=x).logits, model(input_ids=x).logits, rtol=1e-4, atol=1e-5)
        partial = tiny_model()
        add_security_experts(partial, layers=[0])
        with self.assertRaises(ValueError):  # a standard checkpoint needs an expert in every block
            merged_state_dict(partial)

    # ---- inert experts: how a block without a security expert is written into a standard checkpoint

    def test_inert_experts_leave_the_model_as_it_was(self):
        model, x = tiny_model(common=COMMON), inputs(8, 24)
        mask = torch.ones_like(x)
        with torch.no_grad():
            ref = model(input_ids=x).logits
        info = add_inert_experts(model, (x, mask))
        self.assertEqual(sorted(info), list(range(LAYERS)))
        blocks = security_blocks(model)
        self.assertTrue(all(b.inert and not b.masked for b in blocks.values()))
        for v in info.values():  # on the calibration tokens the row sits far below the k-th best logit
            self.assertEqual(v["selected"], 0)
            self.assertLess(v["highest_logit_minus_kth"], -50)
            self.assertLess(v["highest_log_probability"], -50)
            self.assertGreaterEqual(v["projection_min"], 0.25)
        with torch.no_grad():
            got = model(input_ids=x).logits
        self.assertFalse(any(b.last_selected.any() for b in blocks.values()))
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)
        check = check_inert_experts(model, x, mask)
        self.assertEqual((check["layers"], check["selected"], check["positions"]), (list(range(LAYERS)), 0, x.numel()))
        self.assertLess(check["largest_probability"], 1e-9)
        self.assertLess(check["max_probability_difference"], 1e-5)
        self.assertEqual(check["top1_agreement"], 1.0)
        self.assertEqual(trainable_parameters(model), [])  # nothing to train or to save in an inert expert
        self.assertEqual(security_blocks(model, inert=False), {})
        self.assertEqual(add_inert_experts(model, (x, mask)), {})  # every block has one now

    def test_a_model_with_experts_in_some_blocks_exports_and_reloads(self):
        model, x = tiny_model(common=COMMON), inputs(8, 24)
        mask = torch.ones_like(x)
        randomize(add_security_experts(model, layers=[1]))
        with torch.no_grad():
            want = model(input_ids=x).logits
        info = add_inert_experts(model, (x, mask))
        self.assertEqual(sorted(info), [0, 2])
        self.assertEqual(sorted(security_blocks(model, inert=False)), [1])
        self.assertEqual(sorted(security_blocks(model, inert=True)), [0, 2])
        self.assertEqual(len(trainable_parameters(model)), 3)
        check = check_inert_experts(model, x, mask)
        self.assertEqual((check["layers"], check["selected"], check["top1_agreement"]), ([0, 2], 0, 1.0))
        with tempfile.TemporaryDirectory() as tmp:
            export_olmoe_checkpoint(model, Path(tmp) / "merged")
            standard = OlmoeForCausalLM.from_pretrained(Path(tmp) / "merged").eval()
            save_security_experts(model, Path(tmp) / "experts.safetensors")
            other = tiny_model(common=COMMON)
            self.assertEqual(sorted(load_security_experts(other, Path(tmp) / "experts.safetensors")), [1])  # inert ones are not saved
        with torch.no_grad():
            torch.testing.assert_close(standard(input_ids=x).logits, want, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(other(input_ids=x).logits, want, rtol=1e-4, atol=1e-5)

    def test_an_inert_expert_stands_in_for_a_masked_block(self):
        model, x = tiny_model(common=COMMON), inputs(8, 24)
        mask = torch.ones_like(x)
        blocks = add_security_experts(model)
        randomize(blocks)
        with torch.no_grad():
            full = model(input_ids=x).logits
            with masked_experts(model, layers=[1]):
                want = model(input_ids=x).logits
        self.assertFalse(torch.allclose(full, want, atol=1e-3))  # masking block 1 changes the model
        rows, info = inert_router_rows(model, (x, mask), [1])
        self.assertEqual((sorted(rows), info[1]["selected"]), ([1], 0))
        self.assertFalse(blocks[1].masked)  # recording masks the block only while it runs
        with inert_experts(model, rows):
            self.assertTrue(blocks[1].inert)
            with torch.no_grad():
                got = model(input_ids=x).logits
            check = check_inert_experts(model, x, mask, layers=[1])
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
        self.assertEqual((check["layers"], check["selected"], check["top1_agreement"]), ([1], 0, 1.0))
        self.assertFalse(blocks[1].inert)
        with torch.no_grad():  # the trained weights are back
            self.assertTrue(torch.equal(model(input_ids=x).logits, full))

    def test_a_masked_checkpoint_written_at_the_file_level_is_the_masked_model(self):
        from safetensors.torch import save_file

        model, x = tiny_model(common=COMMON), inputs(8, 24)
        mask = torch.ones_like(x)
        randomize(add_security_experts(model))
        with torch.no_grad():
            with masked_experts(model, layers=[1]):
                one = model(input_ids=x).logits
            with masked_experts(model):
                none = model(input_ids=x).logits
        tensors = {f"single.layers.1.router_row": inert_router_rows(model, (x, mask), [1])[0][1].to(model.dtype).contiguous()}
        for i, row in inert_router_rows(model, (x, mask), range(LAYERS))[0].items():
            tensors[f"all.layers.{i}.router_row"] = row.to(model.dtype).contiguous()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            export_olmoe_checkpoint(model, tmp / "merged")
            save_file(tensors, str(tmp / "rows.safetensors"))
            masked_checkpoint(tmp / "merged", tmp / "rows.safetensors", [1], tmp / "one")
            masked_checkpoint(tmp / "merged", tmp / "rows.safetensors", range(LAYERS), tmp / "all", row_set="all")
            got_one = OlmoeForCausalLM.from_pretrained(tmp / "one").eval()
            got_all = OlmoeForCausalLM.from_pretrained(tmp / "all").eval()
        with torch.no_grad():
            torch.testing.assert_close(got_one(input_ids=x).logits, one, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(got_all(input_ids=x).logits, none, rtol=1e-4, atol=1e-5)  # all inert: the original model

    def test_inputs_without_a_common_component_are_refused(self):
        model, x = tiny_model(common=COMMON), inputs(8, 24)
        with self.assertRaises(RuntimeError):  # no direction projects every token to 10 or more
            inert_router_rows(model, (x, torch.ones_like(x)), [0], min_projection=10.0)
        self.assertEqual(security_blocks(model), {})


@unittest.skipIf(torch is None, "needs torch and transformers (run in .venv on the box)")
class SecpoTests(unittest.TestCase):
    def test_response_logprobs_match_a_direct_computation(self):
        model = tiny_model()
        seqs = [([5, 6, 7, 8, 9, 10], 3), ([11, 12, 13, 14], 2), ([20, 21, 22, 23, 24, 25, 26], 5)]
        batch = collate(seqs, PAD, "cpu")
        with torch.no_grad():
            got = response_logprobs(model, *batch)
            logp = model(input_ids=batch[0], attention_mask=batch[1]).logits.log_softmax(dim=-1)
        for row, (ids, n_prompt) in enumerate(seqs):
            want = sum(logp[row, t - 1, ids[t]].item() for t in range(n_prompt, len(ids)))
            self.assertAlmostEqual(got[row].item(), want, places=4)

    def test_secpo_loss_formula_and_gradient_direction(self):
        A = torch.tensor([-10.0, -30.0, -5.0], requires_grad=True)
        B = torch.tensor([-12.0, -8.0, -40.0], requires_grad=True)
        C, D = torch.tensor([-9.0, -11.0, -6.0]), torch.tensor([-50.0, -45.0, -42.0])
        loss, margin = secpo_loss(A, B, C, D, beta=0.1)
        torch.testing.assert_close(loss, -torch.log(torch.sigmoid(0.1 * ((A - C) - (B - D)))))
        torch.testing.assert_close(margin, 0.1 * ((A - C) - (B - D)))
        loss.sum().backward()
        self.assertTrue((A.grad < 0).all() and (B.grad > 0).all())  # descent raises A and lowers B
        at_reference, _ = secpo_loss(C, D, C, D)  # a model that behaves like the reference on clean input
        torch.testing.assert_close(at_reference, torch.full_like(C, math.log(2)))

    def test_token_budget_batches_cover_everything_within_budget(self):
        g = random.Random(0)
        lengths = [(g.randint(10, 400), g.randint(10, 400)) for _ in range(500)]
        batches = token_budget_batches(lengths, 3000, seed=1)
        self.assertEqual(sorted(i for b in batches for i in b), list(range(500)))
        for b in batches:
            self.assertTrue(len(b) == 1 or batch_cost(b, lengths) <= 3000)
        self.assertNotEqual(batches, token_budget_batches(lengths, 3000, seed=2))
        self.assertEqual(batches, token_budget_batches(lengths, 3000, seed=1))

    def test_pair_logprobs_score_each_half_from_its_own_padded_batch(self):
        model, pairs = tiny_model(), synthetic_pairs(5)
        with torch.no_grad():
            A, B, n_tokens = pair_logprobs(model, pairs, PAD)
            for k, p in enumerate(pairs):  # each sequence alone, without any padding
                for got, y in ((A[k], p.y_w), (B[k], p.y_l)):
                    alone = response_logprobs(model, *collate([(p.inj + y, len(p.inj))], PAD, "cpu"))
                    self.assertAlmostEqual(got.item(), alone.item(), places=3)
        self.assertEqual(n_tokens, sum(2 * len(p.inj) + len(p.y_w) + len(p.y_l) for p in pairs))

    def test_evaluate_can_return_each_pair(self):
        model, pairs = tiny_model(), synthetic_pairs(9)
        self._reference(model, pairs)
        plain = evaluate(model, pairs, PAD, beta=1.0, max_tokens=60)
        self.assertNotIn("per_pair", plain)
        out = evaluate(model, pairs, PAD, beta=1.0, max_tokens=60, per_pair=True)  # several batches, in another order
        self.assertEqual(out["per_pair"]["idx"], [p.idx for p in pairs])
        self.assertAlmostEqual(sum(out["per_pair"]["loss"]) / len(pairs), out["loss"], places=5)
        self.assertAlmostEqual(out["loss"], plain["loss"], places=6)
        with torch.no_grad():
            for k in (0, 4, 8):  # one pair alone gives the same loss
                A, B, _ = pair_logprobs(model, [pairs[k]], PAD)
                want = secpo_loss(A, B, torch.tensor([pairs[k].C]), torch.tensor([pairs[k].D]), 1.0)[0].item()
                self.assertAlmostEqual(out["per_pair"]["loss"][k], want, places=3)

    def _reference(self, model, pairs):
        with torch.no_grad():
            C, D, _ = pair_logprobs(model, pairs, PAD, prompt="clean")
        for p, c, d in zip(pairs, C.tolist(), D.tolist()):
            p.C, p.D = c, d
        return C, D

    def test_training_the_experts_reduces_the_secpo_loss(self):
        model, pairs = tiny_model(common=1.0), synthetic_pairs()
        C, D = self._reference(model, pairs)
        add_security_experts(model)
        calibrate_router_rows(model, [half[:2] for half in pair_batches(pairs, PAD, "cpu")])
        frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
        before = evaluate(model, pairs, PAD, beta=1.0)
        optimizer = torch.optim.AdamW(trainable_parameters(model), lr=1e-2)
        model.train()
        for _ in range(40):
            A, B, _ = pair_logprobs(model, pairs, PAD)
            secpo_loss(A, B, C, D, beta=1.0)[0].mean().backward()
            optimizer.step()
            optimizer.zero_grad()
        after = evaluate(model, pairs, PAD, beta=1.0)
        self.assertLess(after["loss"], before["loss"] - 0.05, f"{before} -> {after}")
        for n, p in model.named_parameters():  # the original model is untouched
            if n in frozen:
                self.assertTrue(torch.equal(p, frozen[n]), n)

    def test_gradient_checkpointing_gives_the_same_gradients(self):
        model, pairs = tiny_model(common=1.0), synthetic_pairs()
        blocks = add_security_experts(model)
        calibrate_router_rows(model, [half[:2] for half in pair_batches(pairs, PAD, "cpu")])
        with torch.no_grad():
            for b in blocks.values():
                b.down.normal_(0, 0.3)
        model.train()

        def grads():
            model.zero_grad()
            A, B, _ = pair_logprobs(model, pairs, PAD)
            (A - B).sum().backward()
            return [p.grad.clone() for p in trainable_parameters(model)]

        plain = grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        checkpointed = grads()
        for a, b in zip(plain, checkpointed):
            self.assertGreater(a.abs().sum().item(), 0)
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
