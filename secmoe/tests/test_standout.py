"""Unit tests for the two "stand out" scripts on a tiny random OLMoE. CPU only, a few seconds.

    scripts/19_train_lora_blocks.py   a LoRA confined to some blocks
    scripts/20_compose_experts.py     two finished security experts side by side, with no training

    python -m unittest secmoe.tests.test_standout -v        # from the project root, in .venv
"""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from secmoe.tests.test_routed_expert import EXPERTS, HID, INTER, LAYERS, inputs, randomize, tiny_model, torch  # noqa: E402

if torch is not None:
    from transformers import OlmoeForCausalLM

    from secmoe import lora
    from secmoe.routed_expert import add_security_experts, masked_experts, merged_state_dict, save_security_experts
    from secmoe.tests.test_route_sup import NumberTokenizer, load_script


@unittest.skipIf(torch is None, "needs torch and transformers (run in .venv on the box)")
class StandoutTests(unittest.TestCase):
    def test_a_lora_confined_to_one_block_trains_only_there_and_merges_into_a_standard_model(self):
        script = load_script("19_train_lora_blocks.py")
        model, x = tiny_model(), inputs()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        script.add_lora_to([1])(model, rank=2)
        params = lora.lora_parameters(model)
        self.assertEqual(sum(p.numel() for p in params), lora.lora_parameter_count(HID, INTER, EXPERTS, 1, 2))
        self.assertEqual(lora.lora_parameter_count(2048, 1024, 64, 1, 11), 6_578_176)  # the LoRA of the comparison: rank 11 in one block
        self.assertTrue(all(p.requires_grad for p in params))
        self.assertTrue(all(".layers.1." in n for n, p in model.named_parameters() if p.requires_grad))
        self.assertIsInstance(model.model.layers[1].mlp.experts, lora.LoraExperts)
        self.assertNotIsInstance(model.model.layers[0].mlp.experts, lora.LoraExperts)
        with torch.no_grad():
            start = model(input_ids=x).logits
            for p in params:
                p.normal_(0, 0.2)
            moved = model(input_ids=x).logits
        self.assertGreater((moved - start).abs().max().item(), 1e-3)
        merged = lora.merged_lora_state_dict(model)
        self.assertEqual(set(merged), set(before))
        for key, value in before.items():
            if ".layers.1." not in key:  # every other block is the original, bit for bit
                self.assertTrue(torch.equal(merged[key], value), key)
        fresh = tiny_model()
        fresh.load_state_dict(merged)
        with torch.no_grad():
            self.assertTrue(torch.allclose(fresh(input_ids=x).logits, moved, atol=1e-4))
        with self.assertRaises(SystemExit):
            script.add_lora_to([LAYERS])(tiny_model(), rank=2)

    def test_a_second_finished_expert_is_added_beside_the_first_without_changing_either(self):
        script = load_script("20_compose_experts.py")
        first = tiny_model()
        randomize(add_security_experts(first))
        config = copy.deepcopy(first.config)
        config.num_experts += 1
        base = OlmoeForCausalLM(config).eval()  # the merged checkpoint of the first expert, as a standard model
        base.load_state_dict(merged_state_dict(first))
        other = tiny_model()
        blocks_other = add_security_experts(other, seed=5)
        randomize(blocks_other)
        tok = NumberTokenizer()
        prompts = {"clean": ["5 6 7 8 9 10 11", "12 13 14 15 16"], "probe": ["5 6 7 40 41 8 9 10 11", "12 13 50 51 14 15 16"]}
        x = inputs()
        with torch.no_grad():
            reference = base(input_ids=x).logits
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "security_expert.safetensors"
            save_security_experts(other, path)
            blocks, report = script.compose(base, path, tok, prompts)
        self.assertTrue(report["masked_equals_base"])
        self.assertEqual((report["experts_before"], report["blocks"]), (EXPERTS + 1, list(range(LAYERS))))
        self.assertEqual({k: len(v) for k, v in report["selected"].items()}, {"clean": LAYERS, "probe": LAYERS})
        self.assertTrue(all(0.0 <= r <= 1.0 for rates in report["selected"].values() for r in rates))
        for i, blk in blocks.items():  # the added expert is the other run's, weight for weight, in the next free slot
            self.assertEqual(blk.slot, EXPERTS + 1)
            self.assertTrue(torch.equal(blk.router_row, blocks_other[i].router_row))
            self.assertTrue(torch.equal(blk.down, blocks_other[i].down))
        with torch.no_grad():
            with masked_experts(base):
                self.assertTrue(torch.equal(base(input_ids=x).logits, reference))
            self.assertGreater((base(input_ids=x).logits - reference).abs().max().item(), 1e-4)  # unmasked, it takes part
        self.assertEqual(merged_state_dict(base)["model.layers.0.mlp.gate.weight"].shape[0], EXPERTS + 2)


if __name__ == "__main__":
    unittest.main()
