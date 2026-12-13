"""Unit tests for SecOPD (secmoe/opd.py) on a tiny random OLMoE. CPU only, a few seconds, no downloads.

    python -m unittest secmoe.tests.test_opd -v        # from the project root, in .venv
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

from secmoe.tests.test_routed_expert import EOS, PAD, VOCAB, randomize, synthetic_pairs, tiny_model, torch  # noqa: E402

if torch is not None:
    from secmoe.opd import (budget_batches, evaluate_opd, left_padded, opd_schedule, opd_surrogate, opd_terms,
                            sample_group, sample_responses, token_logprobs, train_opd)
    from secmoe.routed_expert import add_security_experts, calibrate_router_rows, masked_experts, trainable_parameters
    from secmoe.secpo import collate, pair_batches, response_logprobs
    from secmoe.train import add_training_arguments, finish_training_arguments

COLD = 1e-6  # a temperature at which sampling is the arg max


def sharp_model(scale: float = 0.5):
    """The tiny model with an output layer large enough that the next token depends on the prompt. (As built, its
    output layer is at the initialization scale and every prompt gives nearly the same flat distribution, so two
    prompts are at a distance of about 1e-5 nats and there is nothing to distil.)"""
    model = tiny_model(common=1.0)
    with torch.no_grad():
        model.lm_head.weight.copy_(torch.randn(model.lm_head.weight.shape, generator=torch.Generator().manual_seed(7)) * scale)
    return model


def greedy(model, prompt: list[int], steps: int, eos: int = EOS) -> list[int]:
    """Greedy decoding of one row, with no padding and no cache: what batched sampling at COLD has to equal."""
    ids, out = list(prompt), []
    with torch.no_grad():
        for _ in range(steps):
            token = int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax())
            out.append(token)
            ids.append(token)
            if token == eos:
                break
    return out


def first_token_kl(model, pairs) -> float:
    """Exact reverse KL of the first response token, attacked prompt against the original model on the clean one."""
    total = 0.0
    with torch.no_grad():
        for p in pairs:
            with masked_experts(model):
                teacher = model(input_ids=torch.tensor([p.clean])).logits[0, -1].float().log_softmax(-1)
            student = model(input_ids=torch.tensor([p.inj])).logits[0, -1].float().log_softmax(-1)
            total += (student.exp() * (student - teacher)).sum().item()
    return total / len(pairs)


@unittest.skipIf(torch is None, "needs torch and transformers (run in .venv on the box)")
class OpdTests(unittest.TestCase):
    def _args(self, *extra):
        ap = argparse.ArgumentParser()
        add_training_arguments(ap)
        return finish_training_arguments(ap.parse_args(["--objective", "opd", "--batch-tokens", "200", "--gen-batch-tokens", "200", *extra]))

    def test_the_defaults_follow_the_objective(self):
        ap = argparse.ArgumentParser()
        add_training_arguments(ap)
        secpo, opd = finish_training_arguments(ap.parse_args([])), finish_training_arguments(ap.parse_args(["--objective", "opd"]))
        self.assertEqual((secpo.lr, secpo.schedule, secpo.adam_beta2), (1.6e-4, "cosine", 0.999))
        self.assertEqual((opd.lr, opd.schedule, opd.adam_beta2, opd.rollouts_per_update, opd.opd_updates, opd.temperature),
                         (1e-4, "constant", 0.95, 64, 150, 1.0))
        given = finish_training_arguments(ap.parse_args(["--objective", "opd", "--lr", "3e-4", "--schedule", "cosine"]))
        self.assertEqual((given.lr, given.schedule), (3e-4, "cosine"))

    def test_left_padding_puts_every_prompt_at_the_end(self):
        ids, mask = left_padded([[5, 6, 7], [8]], PAD, "cpu")
        self.assertEqual(ids.tolist(), [[5, 6, 7], [PAD, PAD, 8]])
        self.assertEqual(mask.tolist(), [[1, 1, 1], [0, 0, 1]])

    def test_cold_sampling_of_a_padded_batch_is_greedy_decoding_of_each_row(self):
        model = tiny_model()
        prompts = [p.inj for p in synthetic_pairs(6)]  # five to nine tokens: the batch is padded on the left
        self.assertGreater(len({len(p) for p in prompts}), 1)
        expected = [greedy(model, p, 8) for p in prompts]
        for static in (True, False):  # the cache allocated once, and the library's growing one
            for chunk in (64, 3, 1):  # the prompt in one piece, and in pieces shorter than the padding of some rows
                with self.subTest(static_cache=static, prefill_chunk=chunk):
                    self.assertEqual(sample_responses(model, prompts, PAD, EOS, 8, temperature=COLD, static_cache=static,
                                                      prefill_chunk=chunk), expected)

    def test_the_two_caches_draw_the_same_samples(self):
        model = tiny_model()
        prompts = [p.inj for p in synthetic_pairs(6)]
        drawn = [sample_responses(model, prompts, PAD, EOS, 10, temperature=1.0, generator=torch.Generator().manual_seed(3),
                                  static_cache=static) for static in (True, False)]
        self.assertEqual(drawn[0], drawn[1])
        self.assertGreater(len({token for row in drawn[0] for token in row}), 10)

    def test_sampling_inside_training_uses_the_cache_and_is_still_greedy_decoding_when_cold(self):
        """As the training loop calls it: the model in train mode with gradient checkpointing on, which would
        switch the cache off if the sampler did not leave train mode for the time it samples."""
        model = tiny_model()
        prompts = [p.inj for p in synthetic_pairs(5)]
        expected = [greedy(model, p, 7) for p in prompts]
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        self.assertEqual(sample_responses(model, prompts, PAD, EOS, 7, temperature=COLD), expected)
        self.assertTrue(model.training)

    def test_a_row_ends_at_its_eos_and_the_others_go_on(self):
        model = tiny_model()
        prompts = [p.inj for p in synthetic_pairs(6)]
        stop = greedy(model, prompts[0], 8)[2]  # a token the first row reaches at its third step, taken as eos
        sampled = sample_responses(model, prompts, PAD, stop, 8, temperature=COLD)
        self.assertEqual(sampled, [greedy(model, p, 8, eos=stop) for p in prompts])
        self.assertLessEqual(len(sampled[0]), 3)
        self.assertEqual(sampled[0][-1], stop)
        self.assertTrue(any(len(row) == 8 for row in sampled), "no row ran to the cap")
        self.assertTrue(model.training is False)

    def test_sampling_leaves_the_model_in_its_mode_and_draws_from_the_whole_distribution(self):
        model = tiny_model().train()
        generator = torch.Generator().manual_seed(0)
        rows = sample_responses(model, [[5, 6, 7]] * 64, PAD, EOS, 1, temperature=1.0, generator=generator)
        self.assertTrue(model.training)
        self.assertGreater(len({row[0] for row in rows}), 8, "64 draws at temperature 1 gave almost one token")
        again = sample_responses(model, [[5, 6, 7]] * 64, PAD, EOS, 1, temperature=1.0, generator=torch.Generator().manual_seed(0))
        self.assertEqual(rows, again)

    def test_a_group_comes_back_in_the_order_of_its_prompts_whatever_the_batches(self):
        model = tiny_model()
        prompts = [p.inj for p in synthetic_pairs(7)]
        one = sample_group(model, prompts, PAD, EOS, 5, COLD, gen_batch_tokens=10_000)
        many = sample_group(model, prompts, PAD, EOS, 5, COLD, gen_batch_tokens=30)  # two rows a batch at most
        self.assertEqual(one, many)
        self.assertEqual(one, [greedy(model, p, 5) for p in prompts])

    def test_token_logprobs_add_up_to_the_response_logprob(self):
        model, pairs = tiny_model(), synthetic_pairs(5)
        batch = pair_batches(pairs, PAD, "cpu")[0]
        with torch.no_grad():
            per_token, rows = token_logprobs(model, *batch)
            total = torch.zeros(len(pairs)).index_add(0, rows, per_token)
            torch.testing.assert_close(total, response_logprobs(model, *batch), rtol=1e-5, atol=1e-5)
        self.assertEqual(per_token.numel(), sum(len(p.y_w) for p in pairs))

    def test_the_expected_surrogate_gradient_is_the_gradient_of_the_reverse_kl(self):
        """Over every token the model could sample at one step, weighted by its probability, the surrogate's
        gradient is the gradient of KL(student after the attacked prompt || original after the clean prompt)."""
        model = sharp_model()
        randomize(add_security_experts(model))  # a student that differs from the original
        params = trainable_parameters(model)
        x_inj, x_clean = torch.tensor([[5, 9, 11, 30, 7, 41]]), torch.tensor([[5, 9, 7, 12]])
        with torch.no_grad(), masked_experts(model):
            teacher = model(input_ids=x_clean).logits[0, -1].float().log_softmax(-1)
        student = model(input_ids=x_inj).logits[0, -1].float().log_softmax(-1)
        kl = (student.exp() * (student - teacher)).sum()
        self.assertGreater(kl.item(), 0.05)
        exact = torch.autograd.grad(kl, params, retain_graph=True, allow_unused=True)
        surrogate, d = opd_surrogate(student, teacher)  # one entry per token of the vocabulary
        expected = torch.autograd.grad((student.exp().detach() * surrogate).sum(), params, allow_unused=True)
        self.assertFalse(d.requires_grad)
        compared = 0
        for a, b in zip(exact, expected):
            self.assertEqual(a is None, b is None)
            if a is not None:
                torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-6)
                compared += int(a.abs().sum() > 0)
        self.assertGreater(compared, 0)

    def test_the_teacher_scores_the_same_tokens_after_the_clean_prompt_with_the_experts_off(self):
        model, pairs = tiny_model(common=1.0), synthetic_pairs(4)
        reference = copy.deepcopy(model)  # the original model, kept apart
        blocks = add_security_experts(model)
        randomize(blocks)
        responses = [p.y_w for p in pairs]
        surrogate, d, rows, batch = opd_terms(model, lambda: masked_experts(model), [p.inj for p in pairs],
                                              [p.clean for p in pairs], responses, PAD)
        with torch.no_grad():
            teacher, _ = token_logprobs(reference, *collate([(p.clean + z, len(p.clean)) for p, z in zip(pairs, responses)], PAD, "cpu"))
            student, _ = token_logprobs(model, *batch)
        torch.testing.assert_close(d, student - teacher, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(surrogate.detach(), d * student, rtol=1e-4, atol=1e-5)
        self.assertTrue(surrogate.requires_grad and not d.requires_grad)
        self.assertFalse(any(block.masked for block in blocks.values()), "a block was left masked")
        self.assertEqual(rows.tolist(), [row for row, z in enumerate(responses) for _ in z])
        surrogate.sum().backward()
        self.assertTrue(all(block.router_row.grad is not None for block in blocks.values()))

    def test_the_schedule_takes_every_prompt_once_before_any_comes_twice(self):
        groups = opd_schedule(10, 4, 5, seed=1)
        flat = [i for group in groups for i in group]
        self.assertEqual([len(group) for group in groups], [4] * 5)
        self.assertEqual(sorted(flat[:10]), list(range(10)))
        self.assertEqual(sorted(flat[10:]), list(range(10)))
        self.assertEqual(groups, opd_schedule(10, 4, 5, seed=1))
        self.assertNotEqual(groups, opd_schedule(10, 4, 5, seed=2))

    def test_budget_batches_cover_everything_within_the_budget(self):
        lengths = [9, 3, 14, 7, 7, 2, 30, 5]
        batches = budget_batches(lengths, 28)
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(len(lengths))))
        for batch in batches:
            self.assertTrue(len(batch) == 1 or len(batch) * max(lengths[i] for i in batch) <= 28, batch)
        self.assertIn([6], batches)  # a row longer than the budget goes alone

    def test_a_model_with_its_experts_off_is_at_distance_zero_on_the_clean_prompt(self):
        model, pairs = sharp_model(), synthetic_pairs(6)
        blocks = add_security_experts(model)
        randomize(blocks)
        moved = evaluate_opd(model, lambda: masked_experts(model), pairs, PAD, EOS, 5)
        for block in blocks.values():
            block.masked = True  # the student is now the original model
        same = evaluate_opd(model, lambda: masked_experts(model), pairs, PAD, EOS, 5)
        self.assertEqual(same["clean"]["kl_per_response"], 0.0)
        self.assertNotEqual(same["attacked"]["kl_per_response"], 0.0)  # another prompt: the same model still differs
        self.assertNotEqual(moved["clean"]["kl_per_response"], 0.0)
        self.assertEqual((moved["prompts"], set(moved["clean"])), (6, {"kl_per_response", "kl_per_token", "mean_tokens", "ended"}))

    def test_training_with_opd_moves_the_attacked_model_toward_the_original_on_the_clean_prompt(self):
        torch.manual_seed(0)
        model, pairs = sharp_model(), synthetic_pairs(16)
        for p in pairs:
            p.C = p.D = 0.0  # the SecPO validation loss wants references; their value does not matter here
        blocks = add_security_experts(model)
        calibrate_router_rows(model, [half[:2] for half in pair_batches(pairs, PAD, "cpu")])
        params = trainable_parameters(model)
        frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
        before, seen = first_token_kl(model, pairs), []
        args = self._args("--opd-updates", "160", "--rollouts-per-update", "16", "--max-new-tokens", "6", "--lr", "1e-2",
                          "--eval-every", "80", "--opd-val-prompts", "8")
        with tempfile.TemporaryDirectory() as tmp:
            optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, args.adam_beta2))
            result = train_opd(model, pairs, pairs, PAD, EOS, optimizer, params, args, Path(tmp), original=lambda: masked_experts(model),
                               after_forward=lambda mask, target: seen.append(blocks[0].last_selected.shape == mask.shape),
                               before_step=lambda: ({"note": 1}, "note"))
            log = [json.loads(line) for line in (Path(tmp) / "log.jsonl").read_text().splitlines()]
        after = first_token_kl(model, pairs)
        # A sampled update on a model this small closes the distance slowly; with the sign wrong it grows at once.
        self.assertLess(after, 0.9 * before, f"first-token KL {before:.4f} -> {after:.4f}")
        self.assertGreater(before, 1.0)
        self.assertEqual((len(log), result["optimizer_steps"]), (160, 160))
        self.assertTrue(seen and all(seen))
        self.assertTrue(all(r["note"] == 1 and r["responses"] == 16 and 1 <= r["mean_tokens"] <= 6 for r in log))
        self.assertTrue("val" in log[79] and "val" in log[159] and "val" not in log[0])
        self.assertEqual(set(result["opd_val_end"]), {"prompts", "attacked", "clean"})
        self.assertIn("loss", result["val_end"])
        self.assertTrue(model.training)
        for n, p in model.named_parameters():  # the original model is untouched
            if n in frozen:
                self.assertTrue(torch.equal(p, frozen[n]), n)

    def test_the_distance_script_measures_a_saved_expert_as_a_run_s_own_validation_does(self):
        import contextlib
        import importlib.util
        import io
        from unittest import mock

        from secmoe.routed_expert import save_security_experts

        spec = importlib.util.spec_from_file_location("opd_distance_script", ROOT / "scripts" / "15_opd_distance.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        pairs = synthetic_pairs(9)
        model = sharp_model()
        randomize(add_security_experts(model))
        # What a run's validation gives for its first five prompts: the seed after the run's own, the default budgets.
        expected = evaluate_opd(model, lambda: masked_experts(model), pairs[:5], PAD, EOS, 5, 1.0, 200, 16000, seed=1)
        tok = argparse.Namespace(pad_token_id=PAD, eos_token_id=EOS)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "some_run"
            run.mkdir()
            save_security_experts(model, run / "security_expert.safetensors")
            argv = ["15_opd_distance.py", "--run", str(run), "--with-original", "--prompts", "5", "--max-new-tokens", "5",
                    "--gen-batch-tokens", "200"]
            with mock.patch.object(script, "load_tokenizer", lambda: tok), \
                    mock.patch.object(script, "load_train_val", lambda args, tok: ([], pairs)), \
                    mock.patch.object(script, "load_base_model", sharp_model), \
                    mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as printed:
                script.main()
            out = json.loads((run / "opd_distance.json").read_text())
            with mock.patch.object(sys, "argv", ["15_opd_distance.py", "--run", str(Path(tmp) / "no_such_run")]), \
                    self.assertRaises(SystemExit):
                script.main()
        self.assertEqual(out["trained"], expected)  # the saved expert, loaded into a fresh copy of the model
        self.assertEqual((out["prompts"], out["max_new_tokens"], out["seed"], out["run"]), (5, 5, 1, "some_run"))
        self.assertEqual(out["original"]["clean"]["kl_per_response"], 0.0)  # the original model against itself
        self.assertNotEqual(out["original"]["attacked"]["kl_per_response"], 0.0)  # another prompt: it still differs
        self.assertNotEqual(out["original"]["attacked"], out["trained"]["attacked"])
        self.assertIn("DISTANCE_DONE", printed.getvalue())
        self.assertIn("original model: KL to the original model on the clean prompt", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
