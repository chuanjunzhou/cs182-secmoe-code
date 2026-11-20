"""Evaluation harness for the routed-security-expert project.

Measures, for any OLMoE-compatible checkpoint (HF hub id or local directory):

* SEP security: attack success rate (ASR) on the SEP benchmark, scored by the witness-word rule and
  by an LLM judge (the headline number), optionally under SecPO's six static attack templates;
* held-out security: ASR on the 958 validation injections of the SecPO training set;
* utility: SEP task completion (judged) and GSM8K accuracy through lm-evaluation-harness.

Every prompt the victim model sees is rendered through ``secmoe.prompts.render`` so the untrusted
``<|input|>`` segment and the StruQ-style marker filtering match training. See docs/eval.md.
"""
from secmoe.eval.data import HeldoutCase, SepCase, load_heldout, load_sep, subset  # noqa: F401
from secmoe.eval.attacks import STATIC_ATTACKS, build_attacked_data  # noqa: F401
from secmoe.eval.judge import JUDGE_PROMPT_VERSION, Judge, build_judge_prompt, make_judge_backend  # noqa: F401

__version__ = "0.1.0"
