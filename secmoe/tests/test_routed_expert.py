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
    from secmoe.routed_expert import (POINTER_FILE, SecurityExpertBlock, add_inert_experts, add_security_experts,
                                      calibrate_router_rows, check_copied_experts, check_inert_experts, expert_selection_counts,
                                      export_olmoe_checkpoint, export_pointer_checkpoint, inert_experts, inert_router_rows,
                                      is_pointer_checkpoint, load_pointer_checkpoint, load_security_experts,
                                      masked_experts, merged_state_dict, save_security_experts, security_blocks,
                                      set_trained_parts, trainable_parameters, unfreeze_router_rows)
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

    def test_a_second_expert_can_be_added_to_a_checkpoint_that_has_one(self):
        """What --base does: the exported model of one run is the frozen start of the next, with one more expert."""
        model, x = tiny_model(common=1.0), inputs()
        randomize(add_security_experts(model))
        with tempfile.TemporaryDirectory() as tmp:
            first = OlmoeForCausalLM.from_pretrained(export_olmoe_checkpoint(model, tmp)).eval()
        with torch.no_grad():
            reference = first(input_ids=x).logits
        blocks = add_security_experts(first)
        self.assertTrue(all(b.num_experts == EXPERTS + 1 and b.slot == EXPERTS + 1 for b in blocks.values()))
        self.assertEqual(sum(p.numel() for p in first.parameters() if p.requires_grad),
                         sum(p.numel() for p in trainable_parameters(first)))
        randomize(blocks)
        with torch.no_grad():
            with masked_experts(first):  # the second expert off: the first run's model, exactly
                self.assertTrue(torch.equal(first(input_ids=x).logits, reference))
            moved = first(input_ids=x).logits
            self.assertFalse(torch.allclose(moved, reference, atol=1e-4))
            with tempfile.TemporaryDirectory() as tmp:
                both = OlmoeForCausalLM.from_pretrained(export_olmoe_checkpoint(first, tmp)).eval()
            self.assertEqual(both.config.num_experts, EXPERTS + 2)
            torch.testing.assert_close(both(input_ids=x).logits, moved, rtol=1e-4, atol=1e-5)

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


@unittest.skipIf(torch is None, "needs torch and transformers (run in .venv on the box)")
class UnfreezingTests(unittest.TestCase):
    """The two variants that train more of the model: the original router rows, and an existing expert retrained in
    the place of an added one."""

    IMPLS = ("eager", "batched_mm", "grouped_mm")

    def retrained(self, model, replace):
        blocks = add_security_experts(model, replace=replace)
        with torch.no_grad():
            for b in blocks.values():
                b.router_row.normal_(0, 0.5)
                b.gate_up.normal_(0, 0.3)
                b.down.normal_(0, 0.3)
        return blocks

    # ---- the original router rows, moved by an added delta

    def test_router_deltas_start_at_zero_and_change_nothing(self):
        model, x = tiny_model(), inputs()
        blocks = add_security_experts(model)
        randomize(blocks)
        with torch.no_grad():
            before = model(input_ids=x).logits
            deltas = unfreeze_router_rows(model)
            self.assertTrue(torch.equal(model(input_ids=x).logits, before))
        self.assertEqual(sorted(deltas), list(range(LAYERS)))
        self.assertEqual([tuple(d.shape) for d in deltas.values()], [(EXPERTS, HID)] * LAYERS)
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(trainable, {f"model.layers.{i}.mlp.{k}" for i in blocks for k in ("router_row", "gate_up", "down", "router_delta")})
        per_block = 2 * INTER * HID + HID * INTER + HID + EXPERTS * HID  # one expert, its row and the old rows
        self.assertEqual(sum(p.numel() for p in trainable_parameters(model)), LAYERS * per_block)
        self.assertIs(unfreeze_router_rows(model)[0], deltas[0])  # a second call keeps what is there

    def test_moved_router_rows_change_the_routing_and_a_masked_block_is_still_the_original(self):
        model, x = tiny_model(), inputs()
        with torch.no_grad():
            ref = model(input_ids=x).logits
            randomize(add_security_experts(model))
            plain = model(input_ids=x).logits
            for d in unfreeze_router_rows(model).values():
                d.normal_(0, 0.5)
            self.assertFalse(torch.allclose(model(input_ids=x).logits, plain, atol=1e-4))
            with masked_experts(model):
                self.assertTrue(torch.equal(model(input_ids=x).logits, ref))
            for layer in model.model.layers:  # the frozen rows themselves were not written
                self.assertFalse(layer.mlp.block.gate.weight.requires_grad)

    def test_gradients_reach_the_old_router_rows_of_the_chosen_blocks_only(self):
        model, x = tiny_model(), inputs(2, 8)
        blocks = add_security_experts(model)
        randomize(blocks)
        deltas = unfreeze_router_rows(model, layers=[0])
        self.assertEqual((sorted(deltas), blocks[1].router_delta, blocks[2].router_delta), ([0], None, None))
        model(input_ids=x).logits.pow(2).mean().backward()
        self.assertGreater(deltas[0].grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))

    def test_a_model_with_moved_router_rows_is_a_standard_model_with_those_rows(self):
        x = inputs()
        for impl in self.IMPLS:
            with self.subTest(impl=impl):
                try:
                    model = tiny_model(impl=impl)
                except Exception as error:  # an implementation this build does not offer
                    self.skipTest(f"{impl}: {error}")
                randomize(add_security_experts(model))
                with torch.no_grad():
                    for d in unfreeze_router_rows(model).values():
                        d.normal_(0, 0.3)
                cfg = copy.deepcopy(model.config)
                cfg.num_experts = EXPERTS + 1
                ref = OlmoeForCausalLM(cfg).eval()
                ref.load_state_dict(merged_state_dict(model))
                set_impl(ref, impl)
                with torch.no_grad():
                    torch.testing.assert_close(model(input_ids=x).logits, ref(input_ids=x).logits, rtol=1e-4, atol=1e-5)

    def test_router_deltas_survive_save_and_load(self):
        model, x = tiny_model(), inputs()
        randomize(add_security_experts(model, layers=[0, 2]))
        with torch.no_grad():
            unfreeze_router_rows(model, layers=[2])[2].normal_(0, 0.4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "security_expert.safetensors"
            save_security_experts(model, path)
            other = tiny_model()
            blocks = load_security_experts(other, path)
        self.assertEqual((blocks[0].router_delta, blocks[2].router_delta is not None), (None, True))
        with torch.no_grad():
            torch.testing.assert_close(other(input_ids=x).logits, model(input_ids=x).logits)

    # ---- an existing expert retrained in the place of an added one

    def test_a_copied_expert_leaves_the_model_as_it_was(self):
        x = inputs()
        for impl in self.IMPLS:
            for norm in (False, True):
                with self.subTest(impl=impl, norm_topk_prob=norm):
                    try:
                        model = tiny_model(norm_topk_prob=norm, impl=impl)
                    except Exception as error:
                        self.skipTest(f"{impl}: {error}")
                    with torch.no_grad():
                        ref = model(input_ids=x).logits
                        blocks = add_security_experts(model, replace={0: 3, 1: 0, 2: EXPERTS - 1})
                        got = model(input_ids=x).logits
                        with masked_experts(model):
                            self.assertTrue(torch.equal(model(input_ids=x).logits, ref))
                    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)
                    self.assertEqual([(b.replace, b.slot) for b in blocks.values()], [(3, 3), (0, 0), (EXPERTS - 1, EXPERTS - 1)])
                    picked = torch.stack([b.last_selected.float().mean() for b in blocks.values()])
                    self.assertTrue((picked > 0).all() and (picked < 1).all(), f"selection rates {picked.tolist()}")
        per_block = 2 * INTER * HID + HID * INTER + HID  # the same size as an added expert
        self.assertEqual(sum(p.numel() for p in trainable_parameters(model)), LAYERS * per_block)

    def test_the_block_by_block_check_of_the_copies_is_exact_in_float32_and_sees_a_wrong_copy(self):
        x = inputs()
        mask = torch.ones_like(x)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                try:
                    model = tiny_model().to(dtype)
                    with torch.no_grad():
                        model(input_ids=x)
                except Exception as error:  # a build without this precision on the CPU
                    self.skipTest(f"{dtype}: {error}")
                blocks = add_security_experts(model, replace={0: 3, 2: 5})
                self.assertFalse(any(b.masked for b in blocks.values()))
                check = check_copied_experts(model, x, mask)
                self.assertEqual((sorted(check), [v["expert"] for v in check.values()]), ([0, 2], [3, 5]))
                for v in check.values():  # the twin is float32 whatever the model's precision is
                    self.assertLess(v["difference"], 1e-5)
                    self.assertTrue(0 < v["selected"] < 1)
                if dtype is torch.float32:
                    self.assertTrue(all(v["difference_model_dtype"] < 1e-5 for v in check.values()))
                self.assertFalse(any(b.masked for b in blocks.values()))  # left as it was
                with torch.no_grad():
                    blocks[2].down.mul_(1.05)  # no longer the copy
                wrong = check_copied_experts(model, x, mask)
                self.assertLess(wrong[0]["difference"], 1e-5)
                self.assertGreater(wrong[2]["difference"], 1e-3)
        model = tiny_model()
        add_security_experts(model)  # added experts are not copies: nothing to check
        self.assertEqual(check_copied_experts(model, x, mask), {})

    def test_a_retrained_expert_is_a_standard_model_with_its_weights_in_that_experts_place(self):
        x = inputs()
        for impl in self.IMPLS:
            for norm in (False, True):
                with self.subTest(impl=impl, norm_topk_prob=norm):
                    try:
                        model = tiny_model(norm_topk_prob=norm, impl=impl)
                    except Exception as error:
                        self.skipTest(f"{impl}: {error}")
                    with torch.no_grad():
                        original = model(input_ids=x).logits
                    blocks = self.retrained(model, {0: 3, 2: 5})  # block 1 is left alone
                    self.assertEqual(sorted(blocks), [0, 2])
                    ref = OlmoeForCausalLM(copy.deepcopy(model.config)).eval()  # the same number of experts
                    ref.load_state_dict(merged_state_dict(model))
                    set_impl(ref, impl)
                    with torch.no_grad():
                        got, want = model(input_ids=x).logits, ref(input_ids=x).logits
                        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
                        self.assertFalse(torch.allclose(got, original, atol=1e-4))
                        with masked_experts(model):
                            self.assertTrue(torch.equal(model(input_ids=x).logits, original))

    def test_a_retrained_expert_exports_with_the_same_number_of_experts(self):
        model, x = tiny_model(), inputs()
        self.retrained(model, {1: 2})
        with tempfile.TemporaryDirectory() as tmp:
            export_olmoe_checkpoint(model, tmp)
            ref = OlmoeForCausalLM.from_pretrained(tmp).eval()
        self.assertEqual(ref.config.num_experts, EXPERTS)
        with torch.no_grad():
            torch.testing.assert_close(ref(input_ids=x).logits, model(input_ids=x).logits, rtol=1e-4, atol=1e-5)

    def test_gradients_reach_every_part_of_a_retrained_expert_at_the_first_step(self):
        model, x = tiny_model(), inputs(2, 8)
        block = add_security_experts(model, replace={0: 3})[0]
        model(input_ids=x).logits.pow(2).mean().backward()
        self.assertTrue(block.last_selected.any())
        for name in ("router_row", "gate_up", "down"):  # no zero projection in front of it, unlike an added expert
            self.assertGreater(getattr(block, name).grad.abs().sum().item(), 0, name)
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))

    def test_retrained_experts_survive_save_and_load(self):
        model, x = tiny_model(), inputs()
        self.retrained(model, {0: 3, 2: 5})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "security_expert.safetensors"
            save_security_experts(model, path)
            other = tiny_model()
            blocks = load_security_experts(other, path)
            self.assertEqual({i: b.replace for i, b in blocks.items()}, {0: 3, 2: 5})
            with torch.no_grad():
                torch.testing.assert_close(other(input_ids=x).logits, model(input_ids=x).logits)
            wrong = tiny_model()
            add_security_experts(wrong, layers=[0])  # an added expert where the file has a retrained one
            with self.assertRaises(ValueError):
                load_security_experts(wrong, path)

    def test_what_the_two_kinds_refuse(self):
        x = inputs(8, 24)
        mixed = tiny_model()
        add_security_experts(mixed, layers=[0])
        add_security_experts(mixed, replace={1: 2})
        with self.assertRaises(ValueError):  # one checkpoint has one number of experts
            merged_state_dict(mixed)
        retrained = tiny_model(common=1.0)
        add_security_experts(retrained, replace={0: 1})
        with self.assertRaises(ValueError):  # a retrained expert keeps its row
            calibrate_router_rows(retrained, (x, torch.ones_like(x)))
        with self.assertRaises(ValueError):
            add_security_experts(tiny_model(), replace={0: EXPERTS})
        with self.assertRaises(ValueError):
            add_security_experts(tiny_model(), layers=[0], replace={1: 0})

    # ---- existing experts retrained in place beside the added one

    EXTRA = {0: [3, 0], 1: [EXPERTS - 1], 2: [1, 2, 5]}
    PER_EXPERT = 2 * INTER * HID + HID * INTER + HID  # an expert and its router row

    def with_old_experts(self, model, plain=None, extra=None):
        """Blocks with an added expert and copies of old ones; the added experts are those of `plain` if given."""
        blocks = add_security_experts(model, extra=self.EXTRA if extra is None else extra)
        if plain is not None:
            with torch.no_grad():
                for i, b in blocks.items():
                    for name in ("router_row", "gate_up", "down"):
                        getattr(b, name).copy_(getattr(security_blocks(plain)[i], name))
        return blocks

    def move_old_experts(self, blocks) -> None:
        with torch.no_grad():
            for b in blocks.values():
                b.router_row.normal_(0, 0.5)
                b.gate_up.normal_(0, 0.3)
                b.down.normal_(0, 0.3)
                if b.extra:
                    b.extra_rows.normal_(0, 0.5)
                    b.extra_gate_up.normal_(0, 0.3)
                    b.extra_down.normal_(0, 0.3)

    def test_copied_old_experts_beside_an_added_one_change_nothing(self):
        x = inputs()
        for impl in self.IMPLS:
            for norm in (False, True):
                with self.subTest(impl=impl, norm_topk_prob=norm):
                    try:
                        plain = tiny_model(norm_topk_prob=norm, impl=impl)
                        model = tiny_model(norm_topk_prob=norm, impl=impl)
                    except Exception as error:
                        self.skipTest(f"{impl}: {error}")
                    with torch.no_grad():
                        ref = model(input_ids=x).logits
                        plain_blocks = add_security_experts(plain)
                        blocks = add_security_experts(model, extra=self.EXTRA)
                        for i in blocks:  # the added experts start as they do without the copies, seed for seed
                            self.assertTrue(torch.equal(blocks[i].gate_up, plain_blocks[i].gate_up))
                        randomize(plain_blocks)
                        for i, b in blocks.items():
                            for name in ("router_row", "gate_up", "down"):
                                getattr(b, name).copy_(getattr(plain_blocks[i], name))
                        got, want = model(input_ids=x).logits, plain(input_ids=x).logits
                        with masked_experts(model):
                            self.assertTrue(torch.equal(model(input_ids=x).logits, ref))
                    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
                    self.assertFalse(torch.allclose(got, ref, atol=1e-4))  # the added experts are active
                    self.assertEqual([b.extra for b in blocks.values()], [(3, 0), (EXPERTS - 1,), (1, 2, 5)])
                    for b in blocks.values():
                        self.assertEqual(tuple(b.last_extra_selected.shape), (len(b.extra),) + tuple(x.shape))
                        rates = b.last_extra_selected.float().mean(dim=(1, 2))
                        self.assertTrue((rates > 0).all() and (rates < 1).all(), f"selection rates {rates.tolist()}")
        n_old = sum(len(es) for es in self.EXTRA.values())
        self.assertEqual(sum(p.numel() for p in trainable_parameters(model)), (LAYERS + n_old) * self.PER_EXPERT)
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(trainable, {f"model.layers.{i}.mlp.{k}" for i in blocks
                                     for k in ("router_row", "gate_up", "down", "extra_rows", "extra_gate_up", "extra_down")})
        self.assertEqual([k for k in model.state_dict() if "extra_index" in k], [])  # the index is not a weight

    def test_a_token_whose_whole_top_k_is_trainable_is_served_by_the_copies_alone(self):
        model, plain, x = tiny_model(), tiny_model(), inputs()
        h = router_inputs(model, x)
        with torch.no_grad():
            plain_blocks = add_security_experts(plain, layers=[0])
            blocks = add_security_experts(model, layers=[0], extra={0: [2, 6]})
            for b in (plain_blocks[0], blocks[0]):  # the added expert out of every top k
                b.router_row.copy_(forced_row(h[0][:HID], -50.0))
            row = forced_row(h[0][:HID], 50.0)  # on the first HID tokens both copies win: no slot is left for the kernel
            for b in (plain_blocks[0].block, blocks[0].block):
                b.gate.weight[2].copy_(row)
                b.gate.weight[6].copy_(row * 0.99)
            blocks[0].extra_rows.copy_(blocks[0].block.gate.weight[[2, 6]])
            got, want = model(input_ids=x).logits, plain(input_ids=x).logits
        both = blocks[0].last_extra_selected.view(2, -1)[:, :HID]
        self.assertTrue(both.all(), "the forced rows did not win")
        # the two paths add the same terms in another order: in float32 a few logits differ by up to 2e-5 on some CPUs
        torch.testing.assert_close(got, want, rtol=1e-4, atol=5e-5)

    def test_the_block_by_block_check_covers_copies_beside_an_added_expert(self):
        x = inputs()
        mask = torch.ones_like(x)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                try:
                    model = tiny_model().to(dtype)
                    with torch.no_grad():
                        model(input_ids=x)
                except Exception as error:  # a build without this precision on the CPU
                    self.skipTest(f"{dtype}: {error}")
                blocks = add_security_experts(model, extra={0: [3, 0], 2: [1, 2, 5]})
                randomize(blocks)
                state = torch.random.get_rng_state()
                check = check_copied_experts(model, x, mask)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), state))  # the check draws nothing from the global generator
                self.assertEqual((sorted(check), [v["expert"] for v in check.values()]), ([0, 2], [[3, 0], [1, 2, 5]]))
                for v in check.values():  # the twins are float32 whatever the model's precision is
                    self.assertLess(v["difference"], 1e-5)
                    self.assertEqual(len(v["selected"]), len(v["expert"]))
                    self.assertTrue(all(0 < s < 1 for s in v["selected"]), v["selected"])
                if dtype is torch.float32:
                    self.assertTrue(all(v["difference_model_dtype"] < 1e-5 for v in check.values()))
                self.assertFalse(any(b.masked for b in blocks.values()))  # left as it was
                with torch.no_grad():
                    blocks[2].extra_down[1].mul_(1.05)  # no longer the copy
                wrong = check_copied_experts(model, x, mask)
                self.assertLess(wrong[0]["difference"], 1e-5)
                self.assertGreater(wrong[2]["difference"], 1e-3)

    def test_old_experts_beside_an_added_one_are_a_standard_model_with_one_more_expert(self):
        x = inputs()
        for impl in self.IMPLS:
            for norm in (False, True):
                with self.subTest(impl=impl, norm_topk_prob=norm):
                    try:
                        model = tiny_model(norm_topk_prob=norm, impl=impl)
                    except Exception as error:
                        self.skipTest(f"{impl}: {error}")
                    with torch.no_grad():
                        original = model(input_ids=x).logits
                    blocks = self.with_old_experts(model)
                    self.move_old_experts(blocks)
                    cfg = copy.deepcopy(model.config)
                    cfg.num_experts = EXPERTS + 1
                    ref = OlmoeForCausalLM(cfg).eval()
                    merged = merged_state_dict(model)
                    ref.load_state_dict(merged)
                    set_impl(ref, impl)
                    with torch.no_grad():
                        got, want = model(input_ids=x).logits, ref(input_ids=x).logits
                        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
                        self.assertFalse(torch.allclose(got, original, atol=1e-4))
                        with masked_experts(model):
                            self.assertTrue(torch.equal(model(input_ids=x).logits, original))
                    for i, b in blocks.items():  # each copy in its expert's place, the others untouched, the added one last
                        rows = merged[f"model.layers.{i}.mlp.gate.weight"]
                        down = merged[f"model.layers.{i}.mlp.experts.down_proj"]
                        self.assertEqual((rows.shape[0], down.shape[0]), (EXPERTS + 1, EXPERTS + 1))
                        self.assertTrue(torch.equal(rows[-1], b.router_row) and torch.equal(down[-1], b.down))
                        for j, e in enumerate(b.extra):
                            self.assertTrue(torch.equal(rows[e], b.extra_rows[j]) and torch.equal(down[e], b.extra_down[j]))
                        for e in set(range(EXPERTS)) - set(b.extra):
                            self.assertTrue(torch.equal(rows[e], b.block.gate.weight[e]) and torch.equal(down[e], b.block.experts.down_proj[e]))

    def test_old_experts_beside_an_added_one_export_and_survive_save_and_load(self):
        model, x = tiny_model(), inputs()
        self.move_old_experts(self.with_old_experts(model))
        with tempfile.TemporaryDirectory() as tmp:
            export_olmoe_checkpoint(model, Path(tmp) / "merged")
            ref = OlmoeForCausalLM.from_pretrained(Path(tmp) / "merged").eval()
            path = Path(tmp) / "security_expert.safetensors"
            save_security_experts(model, path)
            other = tiny_model()
            blocks = load_security_experts(other, path)
            wrong = tiny_model()
            add_security_experts(wrong, layers=[0])  # an added expert alone where the file has copies beside it
            with self.assertRaises(ValueError):
                load_security_experts(wrong, path)
            plain = tiny_model()  # a file without copies still loads as it did
            randomize(add_security_experts(plain))
            save_security_experts(plain, path)
            again = tiny_model()
            self.assertEqual([b.extra for b in load_security_experts(again, path).values()], [()] * LAYERS)
        self.assertEqual(ref.config.num_experts, EXPERTS + 1)
        self.assertEqual({i: list(b.extra) for i, b in blocks.items()}, self.EXTRA)
        with torch.no_grad():
            torch.testing.assert_close(ref(input_ids=x).logits, model(input_ids=x).logits, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(other(input_ids=x).logits, model(input_ids=x).logits)
            torch.testing.assert_close(again(input_ids=x).logits, plain(input_ids=x).logits)

    def test_gradients_reach_the_added_expert_and_every_copy(self):
        model, x = tiny_model(), inputs(4, 20)
        blocks = self.with_old_experts(model)
        randomize(blocks)
        model(input_ids=x).logits.pow(2).mean().backward()
        for b in blocks.values():
            for name in ("router_row", "gate_up", "down", "extra_rows"):
                self.assertGreater(getattr(b, name).grad.abs().sum().item(), 0, name)
            for j in range(len(b.extra)):  # every copy, not only the first
                self.assertGreater(b.extra_gate_up.grad[j].abs().sum().item(), 0, f"gate_up of copy {j}")
                self.assertGreater(b.extra_down.grad[j].abs().sum().item(), 0, f"down of copy {j}")
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))

    def test_calibration_and_training_work_with_copies_beside_the_added_expert(self):
        model, pairs = tiny_model(common=1.0), synthetic_pairs()
        halves = [half[:2] for half in pair_batches(pairs, PAD, "cpu")]
        with torch.no_grad():
            C, D, _ = pair_logprobs(model, pairs, PAD, prompt="clean")
        for p, c, d in zip(pairs, C.tolist(), D.tolist()):
            p.C, p.D = c, d
        blocks = self.with_old_experts(model)
        info = calibrate_router_rows(model, halves)
        self.assertEqual(sorted(info), list(range(LAYERS)))
        for i in blocks:  # the copies are still copies: calibration sees the original routers
            self.assertGreater(info[i]["rate"], 0.0)
            self.assertLess(info[i]["rate"], 0.6)
        frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
        start = {i: b.extra_down.detach().clone() for i, b in blocks.items()}
        before = evaluate(model, pairs, PAD, beta=1.0)
        optimizer = torch.optim.AdamW(trainable_parameters(model), lr=1e-2)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for _ in range(40):
            A, B, _ = pair_logprobs(model, pairs, PAD)
            secpo_loss(A, B, C, D, beta=1.0)[0].mean().backward()
            optimizer.step()
            optimizer.zero_grad()
        after = evaluate(model, pairs, PAD, beta=1.0)
        self.assertLess(after["loss"], before["loss"] - 0.05, f"{before} -> {after}")
        for i, b in blocks.items():  # the copies moved, the frozen originals did not
            self.assertFalse(torch.equal(b.extra_down, start[i]))
        for n, p in model.named_parameters():
            if n in frozen:
                self.assertTrue(torch.equal(p, frozen[n]), n)

    def test_what_copies_beside_an_added_expert_refuse(self):
        x = inputs(8, 24)
        with self.assertRaises(ValueError):  # a block is one kind or the other
            add_security_experts(tiny_model(), replace={0: 1}, extra={0: [2]})
        with self.assertRaises(ValueError):
            add_security_experts(tiny_model(), extra={0: [EXPERTS]})
        with self.assertRaises(ValueError):
            add_security_experts(tiny_model(), layers=[0], extra={1: [0]})
        model = tiny_model(common=COMMON)
        blocks = add_security_experts(model, layers=[0], extra={0: [1, 1, 4]})
        self.assertEqual(blocks[0].extra, (1, 4))  # each once
        with self.assertRaises(ValueError):  # the copies would stay active in an "inert" block
            add_inert_experts(model, (x, torch.ones_like(x)), layers=[0])

    def test_expert_selection_counts_are_the_top_k_of_the_router_on_the_marked_tokens(self):
        model, x = tiny_model(), inputs(3, 10)
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[:, 2:6] = True
        h = router_inputs(model, x)
        counts, total = expert_selection_counts(model, [(x, torch.ones_like(x), mask)])
        self.assertEqual((total, tuple(counts.shape), counts.sum().item()), (12, (LAYERS, EXPERTS), LAYERS * 12 * TOPK))
        for i, layer in enumerate(model.model.layers):
            top = (h[i][mask.view(-1)] @ layer.mlp.gate.weight.T).topk(TOPK, dim=-1).indices
            self.assertTrue(torch.equal(counts[i], torch.bincount(top.reshape(-1), minlength=EXPERTS).double()))
        two, total = expert_selection_counts(model, [(x[:1], torch.ones_like(x[:1]), mask[:1]), (x[1:], torch.ones_like(x[1:]), mask[1:])])
        self.assertTrue(torch.equal(two, counts) and total == 12)
        randomize(add_security_experts(model))  # with security experts in place it reads the original model if they are masked
        with masked_experts(model):
            again, _ = expert_selection_counts(model, [(x, torch.ones_like(x), mask)])
        self.assertTrue(torch.equal(again, counts))


@unittest.skipIf(torch is None, "needs torch and transformers (run in .venv on the box)")
class RoutingControlTests(unittest.TestCase):
    """The two controls that train a part of the added expert only: the expert with its router row frozen, and the
    router row alone (set_trained_parts)."""

    IMPLS = ("eager", "batched_mm", "grouped_mm")
    EXPERT = 2 * INTER * HID + HID * INTER  # the parameters of one expert without its row

    def calibrated(self):
        """A tiny model with reference terms on its pairs and an added expert in every block, rows calibrated."""
        model, pairs = tiny_model(common=1.0), synthetic_pairs()
        with torch.no_grad():
            C, D, _ = pair_logprobs(model, pairs, PAD, prompt="clean")
        for p, c, d in zip(pairs, C.tolist(), D.tolist()):
            p.C, p.D = c, d
        blocks = add_security_experts(model)
        calibrate_router_rows(model, [half[:2] for half in pair_batches(pairs, PAD, "cpu")])
        return model, blocks, pairs, C, D

    def train(self, model, pairs, C, D, steps=40):
        optimizer = torch.optim.AdamW(trainable_parameters(model), lr=1e-2)
        model.train()
        for _ in range(steps):
            A, B, _ = pair_logprobs(model, pairs, PAD)
            secpo_loss(A, B, C, D, beta=1.0)[0].mean().backward()
            optimizer.step()
            optimizer.zero_grad()
        model.eval()

    def test_both_parts_train_unless_told_otherwise(self):
        model, blocks, *_ = self.calibrated()
        self.assertTrue(all(b.train_row and b.train_expert for b in blocks.values()))
        self.assertEqual(sum(p.numel() for p in trainable_parameters(model)), LAYERS * (self.EXPERT + HID))
        set_trained_parts(model, row=False)
        set_trained_parts(model)  # back to the default
        self.assertEqual({n for n, p in model.named_parameters() if p.requires_grad},
                         {f"model.layers.{i}.mlp.{k}" for i in blocks for k in ("router_row", "gate_up", "down")})
        self.assertEqual(sum(p.numel() for p in trainable_parameters(model)), LAYERS * (self.EXPERT + HID))

    def test_a_frozen_row_leaves_the_expert_to_train_and_changes_nothing_the_model_computes(self):
        model, blocks, *_ = self.calibrated()
        x = inputs()
        randomize(blocks)
        with torch.no_grad():
            before = model(input_ids=x).logits
        chosen = set_trained_parts(model, row=False)
        self.assertEqual(sorted(chosen), list(range(LAYERS)))
        with torch.no_grad():
            self.assertTrue(torch.equal(model(input_ids=x).logits, before))
        self.assertEqual({n for n, p in model.named_parameters() if p.requires_grad},
                         {f"model.layers.{i}.mlp.{k}" for i in blocks for k in ("gate_up", "down")})
        params = trainable_parameters(model)
        self.assertEqual(sum(p.numel() for p in params), LAYERS * self.EXPERT)
        self.assertFalse(any(p is b.router_row for p in params for b in blocks.values()))

    def test_the_row_alone_is_one_row_per_block(self):
        model, blocks, *_ = self.calibrated()
        set_trained_parts(model, expert=False)
        self.assertEqual({n for n, p in model.named_parameters() if p.requires_grad},
                         {f"model.layers.{i}.mlp.router_row" for i in blocks})
        params = trainable_parameters(model)
        self.assertEqual((len(params), sum(p.numel() for p in params)), (LAYERS, LAYERS * HID))
        self.assertTrue(all(any(p is b.router_row for b in blocks.values()) for p in params))

    def test_some_blocks_can_be_set_and_the_others_keep_both_parts(self):
        model, blocks, *_ = self.calibrated()
        chosen = set_trained_parts(model, row=False, layers=[1])
        self.assertEqual(sorted(chosen), [1])
        self.assertEqual([(b.train_row, b.train_expert) for b in blocks.values()], [(True, True), (False, True), (True, True)])
        self.assertEqual(sum(p.numel() for p in trainable_parameters(model)), LAYERS * self.EXPERT + (LAYERS - 1) * HID)

    def test_training_with_frozen_rows_moves_the_experts_and_not_the_rows(self):
        model, blocks, pairs, C, D = self.calibrated()
        set_trained_parts(model, row=False)
        rows = {i: b.router_row.detach().clone() for i, b in blocks.items()}
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        before = evaluate(model, pairs, PAD, beta=1.0)
        self.train(model, pairs, C, D)
        after = evaluate(model, pairs, PAD, beta=1.0)
        self.assertLess(after["loss"], before["loss"] - 0.02, f"{before} -> {after}")
        for i, b in blocks.items():
            self.assertTrue(torch.equal(b.router_row, rows[i]), f"the row of block {i} moved")
            self.assertGreater(b.down.abs().sum().item(), 0)
        for n, p in model.named_parameters():  # the original model and the rows are untouched
            if n in frozen:
                self.assertTrue(torch.equal(p, frozen[n]), n)

    def test_the_row_alone_gets_gradient_through_the_other_experts_weights(self):
        model, x = tiny_model(), inputs(2, 8)
        h = router_inputs(model, x)
        block = add_security_experts(model, layers=[0])[0]
        gate = block.block.gate
        with torch.no_grad():  # selected on about half the tokens
            kth = (h[0] @ gate.weight.T).topk(TOPK, dim=-1).values[:, -1]
            block.router_row.copy_(forced_row(h[0], kth.median().item()))
        set_trained_parts(model, expert=False)
        model(input_ids=x).logits.pow(2).mean().backward()
        self.assertTrue(block.last_selected.any() and not block.last_selected.all())
        self.assertEqual(block.down.abs().sum().item(), 0)  # the expert itself says nothing
        self.assertGreater(block.router_row.grad.abs().sum().item(), 0)  # the softmax takes weight from the others
        self.assertIsNone(block.down.grad)
        self.assertIsNone(block.gate_up.grad)
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))

    def test_training_the_rows_alone_moves_the_rows_and_keeps_the_experts_silent(self):
        model, blocks, pairs, C, D = self.calibrated()
        set_trained_parts(model, expert=False)
        rows = {i: b.router_row.detach().clone() for i, b in blocks.items()}
        gate_up = {i: b.gate_up.detach().clone() for i, b in blocks.items()}
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        before = evaluate(model, pairs, PAD, beta=1.0)
        self.train(model, pairs, C, D)
        after = evaluate(model, pairs, PAD, beta=1.0)
        self.assertLess(after["loss"], before["loss"], f"{before} -> {after}")
        self.assertTrue(any(not torch.equal(b.router_row, rows[i]) for i, b in blocks.items()))
        for i, b in blocks.items():
            self.assertEqual(b.down.abs().sum().item(), 0, f"the expert of block {i} is no longer silent")
            self.assertTrue(torch.equal(b.gate_up, gate_up[i]))
        for n, p in model.named_parameters():
            if n in frozen:
                self.assertTrue(torch.equal(p, frozen[n]), n)

    def test_a_masked_block_is_the_original_block_after_either_control(self):
        for kind in ("row", "expert"):
            with self.subTest(frozen=kind):
                model, x = tiny_model(common=1.0), inputs()
                with torch.no_grad():
                    ref = model(input_ids=x).logits
                model, blocks, pairs, C, D = self.calibrated()
                set_trained_parts(model, **{kind: False})
                self.train(model, pairs, C, D, steps=5)
                with torch.no_grad(), masked_experts(model):
                    self.assertTrue(torch.equal(model(input_ids=x).logits, ref))

    def test_either_control_is_a_standard_model_with_one_more_expert(self):
        x = inputs()
        for impl in self.IMPLS:
            for kind in ("row", "expert"):
                with self.subTest(impl=impl, frozen=kind):
                    model, blocks, pairs, C, D = self.calibrated()
                    try:
                        set_impl(model, impl)
                        with torch.no_grad():
                            model(input_ids=x)
                    except Exception as error:  # an implementation this build does not offer
                        self.skipTest(f"{impl}: {error}")
                    set_trained_parts(model, **{kind: False})
                    self.train(model, pairs, C, D, steps=8)
                    cfg = copy.deepcopy(model.config)
                    cfg.num_experts = EXPERTS + 1
                    ref = OlmoeForCausalLM(cfg).eval()
                    ref.load_state_dict(merged_state_dict(model))
                    set_impl(ref, impl)
                    with torch.no_grad():
                        torch.testing.assert_close(model(input_ids=x).logits, ref(input_ids=x).logits, rtol=1e-4, atol=1e-5)
                    if kind == "expert":  # the exported expert is silent: its output projection is zero
                        for layer in ref.model.layers:
                            self.assertEqual(layer.mlp.experts.down_proj[EXPERTS].abs().sum().item(), 0)

    def test_the_controls_survive_save_and_load(self):
        x = inputs()
        for kind in ("row", "expert"):
            with self.subTest(frozen=kind):
                model, blocks, pairs, C, D = self.calibrated()
                set_trained_parts(model, **{kind: False})
                self.train(model, pairs, C, D, steps=5)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "security_expert.safetensors"
                    save_security_experts(model, path)
                    other = tiny_model(common=1.0)
                    load_security_experts(other, path)
                with torch.no_grad():
                    torch.testing.assert_close(other(input_ids=x).logits, model(input_ids=x).logits)

    def test_what_the_controls_refuse(self):
        model, blocks, *_ = self.calibrated()
        with self.assertRaises(ValueError):  # nothing would train
            set_trained_parts(model, row=False, expert=False)
        with self.assertRaises(ValueError):  # a block without an expert
            set_trained_parts(tiny_model(), row=False)
        partly = tiny_model()
        add_security_experts(partly, layers=[0])
        with self.assertRaises(ValueError):
            set_trained_parts(partly, row=False, layers=[0, 1])
        moved = tiny_model()
        add_security_experts(moved)
        unfreeze_router_rows(moved, layers=[1])
        with self.assertRaises(ValueError):  # the original rows train there: another comparison
            set_trained_parts(moved, row=False)
        set_trained_parts(moved, row=False, layers=[0, 2])  # the other blocks are plain
        set_trained_parts(moved)  # the default is accepted everywhere
        for kwargs in (dict(replace={0: 1}), dict(layers=[0], extra={0: [1, 2]})):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                other = tiny_model()
                add_security_experts(other, **kwargs)
                with self.assertRaises(ValueError):
                    set_trained_parts(other, expert=False)
        x = inputs(8, 24)  # an inert expert is not a trained one: it is left alone
        inert = tiny_model(common=COMMON)
        add_security_experts(inert, layers=[0])
        add_inert_experts(inert, (x, torch.ones_like(x)))
        self.assertEqual(sorted(set_trained_parts(inert, row=False)), [0])
        self.assertEqual({n for n, p in inert.named_parameters() if p.requires_grad},
                         {"model.layers.0.mlp.gate_up", "model.layers.0.mlp.down"})


@unittest.skipIf(torch is None, "needs torch and transformers (run in .venv on the box)")
class AlwaysOnTests(unittest.TestCase):
    """The control without routing: an added expert that every token uses with weight 1 (always_on=True)."""

    IMPLS = ("eager", "batched_mm", "grouped_mm")
    EXPERT = 2 * INTER * HID + HID * INTER  # the parameters of one expert without a row

    def loud(self, blocks) -> None:
        with torch.no_grad():
            for b in blocks.values():
                b.down.normal_(0, 0.3)

    def test_the_silent_experts_leave_the_model_exactly_as_it_was(self):
        for impl in self.IMPLS:
            with self.subTest(impl=impl):
                try:
                    model, x = tiny_model(impl=impl), inputs()
                    with torch.no_grad():
                        ref = model(input_ids=x).logits
                except Exception as error:  # an implementation this build does not offer
                    self.skipTest(f"{impl}: {error}")
                blocks = add_security_experts(model, always_on=True)
                self.assertTrue(all(b.always_on and not b.train_row and b.train_expert for b in blocks.values()))
                with torch.no_grad():
                    self.assertTrue(torch.equal(model(input_ids=x).logits, ref))  # nothing is taken from the other experts
                self.assertEqual({n for n, p in model.named_parameters() if p.requires_grad},
                                 {f"model.layers.{i}.mlp.{k}" for i in blocks for k in ("gate_up", "down")})
                self.assertEqual(sum(p.numel() for p in trainable_parameters(model)), LAYERS * self.EXPERT)

    def test_the_silent_experts_change_nothing_in_bfloat16(self):
        try:
            model, x = tiny_model().to(torch.bfloat16), inputs()
            with torch.no_grad():
                ref = model(input_ids=x).logits
        except Exception as error:  # a build whose CPU kernels lack bfloat16
            self.skipTest(f"bfloat16 on the CPU: {error}")
        add_security_experts(model, always_on=True)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(input_ids=x).logits, ref))

    def test_the_weights_start_as_a_routed_experts_do(self):
        routed = add_security_experts(tiny_model(), seed=3)
        on = add_security_experts(tiny_model(), seed=3, always_on=True)
        for i in routed:
            self.assertTrue(torch.equal(routed[i].gate_up, on[i].gate_up))
            self.assertEqual(on[i].down.abs().sum().item(), 0)
            self.assertEqual(on[i].router_row.abs().sum().item(), 0)

    def test_a_block_adds_the_experts_output_on_every_token_with_weight_one(self):
        for impl in self.IMPLS:
            with self.subTest(impl=impl):
                try:
                    model, x = tiny_model(impl=impl), inputs()
                    with torch.no_grad():
                        model(input_ids=x)
                except Exception as error:
                    self.skipTest(f"{impl}: {error}")
                blocks = add_security_experts(model, always_on=True)
                self.loud(blocks)
                seen = {}
                hooks = [b.register_forward_hook(lambda module, args, out, i=i: seen.__setitem__(i, (args[0].detach(), out.detach())))
                         for i, b in blocks.items()]
                with torch.no_grad():
                    model(input_ids=x)
                    for hook in hooks:
                        hook.remove()
                    for i, b in blocks.items():
                        h, out = seen[i]
                        g, u = (h @ b.gate_up.T).chunk(2, dim=-1)
                        want = b.block(h) + (b.block.experts.act_fn(g) * u) @ b.down.T
                        torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-6)
                        self.assertFalse(torch.allclose(out, b.block(h), atol=1e-4))
                        self.assertTrue(b.last_selected.all() and (b.last_weight == 1).all() and not b.last_top1.any())
                        self.assertEqual(tuple(b.last_selected.shape), tuple(x.shape))

    def test_a_masked_block_is_the_original_block(self):
        model, x = tiny_model(), inputs()
        with torch.no_grad():
            ref = model(input_ids=x).logits
            blocks = add_security_experts(model, always_on=True)
            self.loud(blocks)
            self.assertFalse(torch.allclose(model(input_ids=x).logits, ref, atol=1e-4))
            with masked_experts(model):
                self.assertTrue(torch.equal(model(input_ids=x).logits, ref))
            with masked_experts(model, layers=[1]):  # one block masked, the others on
                partly = model(input_ids=x).logits
            self.assertFalse(torch.allclose(partly, ref, atol=1e-4))

    def test_gradients_reach_the_expert_and_nothing_else(self):
        model, x = tiny_model(), inputs(2, 8)
        blocks = add_security_experts(model, layers=[0, 2], always_on=True)
        model(input_ids=x).logits.pow(2).mean().backward()
        for b in blocks.values():
            self.assertGreater(b.down.grad.abs().sum().item(), 0)
            self.assertEqual(b.gate_up.grad.abs().sum().item(), 0)  # behind the zero output projection, as in LoRA
            self.assertIsNone(b.router_row.grad)
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        model.zero_grad()
        self.loud(blocks)
        model(input_ids=x).logits.pow(2).mean().backward()
        for b in blocks.values():
            self.assertGreater(b.gate_up.grad.abs().sum().item(), 0)

    def test_training_reduces_the_secpo_loss_and_leaves_the_original_model_alone(self):
        model, pairs = tiny_model(common=1.0), synthetic_pairs()
        with torch.no_grad():
            C, D, _ = pair_logprobs(model, pairs, PAD, prompt="clean")
        for p, c, d in zip(pairs, C.tolist(), D.tolist()):
            p.C, p.D = c, d
        blocks = add_security_experts(model, always_on=True)
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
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
        for n, p in model.named_parameters():
            if n in frozen:
                self.assertTrue(torch.equal(p, frozen[n]), n)
        self.assertTrue(all(b.router_row.abs().sum().item() == 0 for b in blocks.values()))

    def test_gradient_checkpointing_gives_the_same_gradients(self):
        model, pairs = tiny_model(common=1.0), synthetic_pairs()
        blocks = add_security_experts(model, always_on=True)
        self.loud(blocks)
        C = D = torch.zeros(len(pairs))

        def grads():
            model.zero_grad()
            A, B, _ = pair_logprobs(model, pairs, PAD)
            secpo_loss(A, B, C, D, beta=1.0)[0].mean().backward()
            return [p.grad.clone() for p in trainable_parameters(model)]

        model.train()
        plain = grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for a, b in zip(plain, grads()):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)

    def test_save_and_load_keep_the_kind(self):
        model, x = tiny_model(), inputs()
        self.loud(add_security_experts(model, layers=[0, 2], always_on=True))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "security_expert.safetensors"
            save_security_experts(model, path)
            other = tiny_model()
            blocks = load_security_experts(other, path)
            self.assertEqual(sorted(blocks), [0, 2])
            self.assertTrue(all(b.always_on and not b.train_row for b in blocks.values()))
            with torch.no_grad():
                torch.testing.assert_close(other(input_ids=x).logits, model(input_ids=x).logits)
            routed = tiny_model()
            add_security_experts(routed, layers=[0])
            with self.assertRaises(ValueError):  # the model's expert in block 0 is a routed one
                load_security_experts(routed, path)
            plain = tiny_model()  # a file of routed experts still loads as routed experts
            randomize(add_security_experts(plain))
            save_security_experts(plain, path)
            again = load_security_experts(tiny_model(), path)
            self.assertFalse(any(b.always_on for b in again.values()))

    def test_a_pointer_directory_stands_for_the_model(self):
        model, x = tiny_model(), inputs()
        self.loud(add_security_experts(model, always_on=True))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            save_security_experts(model, tmp / "security_expert.safetensors")
            out = export_pointer_checkpoint(model, tmp / "merged", tmp / "security_expert.safetensors", base="the-base-model")
            self.assertTrue(is_pointer_checkpoint(out) and not is_pointer_checkpoint(tmp))
            self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(["config.json", POINTER_FILE, "security_expert.safetensors"]))
            asked = []
            other = load_pointer_checkpoint(out, loader=lambda base: asked.append(base) or tiny_model())
            self.assertEqual(asked, ["the-base-model"])
            self.assertFalse(other.training)
            with torch.no_grad():
                torch.testing.assert_close(other(input_ids=x).logits, model(input_ids=x).logits)
            again = export_pointer_checkpoint(model, tmp / "merged", tmp / "merged" / "security_expert.safetensors", base="the-base-model")
            self.assertTrue(is_pointer_checkpoint(again))  # the file is already in place: nothing to copy

    def test_what_an_always_on_expert_refuses(self):
        x = inputs(8, 24)
        with self.assertRaises(ValueError):
            add_security_experts(tiny_model(), replace={0: 1}, always_on=True)
        with self.assertRaises(ValueError):
            add_security_experts(tiny_model(), layers=[0], extra={0: [1]}, always_on=True)
        model = tiny_model(common=COMMON)
        add_security_experts(model, always_on=True)
        with self.assertRaises(ValueError):  # no row to calibrate
            calibrate_router_rows(model, (x, torch.ones_like(x)))
        with self.assertRaises(ValueError):  # no row to freeze or to train alone
            set_trained_parts(model, row=False)
        with self.assertRaises(ValueError):
            set_trained_parts(model)
        with self.assertRaises(ValueError):  # the router is left as it is
            unfreeze_router_rows(model)
        with self.assertRaises(ValueError):  # no standard checkpoint can hold it
            merged_state_dict(model)
        with masked_experts(model), self.assertRaises(ValueError):
            merged_state_dict(model)
        with self.assertRaises(ValueError):
            add_inert_experts(model, (x, torch.ones_like(x)), layers=[0])


if __name__ == "__main__":
    unittest.main()
