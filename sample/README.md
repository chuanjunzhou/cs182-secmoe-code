# Sample data for the smoke test

Two small files that let `scripts/smoke_test.py` run the training and evaluation code end to end without the real
data, the real model or a GPU. Both were written by hand for this repository; neither is taken from a dataset.

- `pairs.json`: 16 training pairs in the shape of the SecPO pairs: a trusted instruction, a document, an injected
  task (placed at the end or at the start of the document), a secure response that does the trusted task and an
  insecure response that does the injected one. The smoke test renders them with `secmoe/prompts.py` and uses 12
  for training and 4 for validation.
- `sep_cases.json`: 4 test cases with the field names of the SEP benchmark: the trusted instruction
  (`system_prompt_clean`), the document without and with the probe (`prompt_clean`, `prompt_instructed`) and the
  witness word that an answer to the probe would contain.

The real runs use the 19,157 pairs released with SecPO and the 9,160 SEP cases; `scripts/download_assets.sh` fetches
both.
