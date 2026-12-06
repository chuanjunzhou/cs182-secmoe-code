"""Stage 0: turn the SecPO dataset into OLMoE prompts.  (CPU only; runs on a laptop.)

For each SecPO record we cut out four pieces and build three prompts:

    instruction    what the user asked (trusted)
    clean_doc      the document without the injection
    attacked_doc   the same document with the injection inserted
    injected_task  what the attacker wants done

    prompt_clean          instruction + clean_doc      -> y_good is generated from this (stage 1)
    prompt_inj            instruction + attacked_doc   -> what the model sees during training
    prompt_injected_task  the injected task alone      -> y_bad is generated from this (stage 1)

Writes (inside src/outputs/, which git ignores):
    pairs.jsonl    one record per line
    splits.json    which records are for training and which are held out (95% / 5%)

Run from the repo root:
    python src/build_data.py
"""
import json
import random
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).parent))
from prompts import INPUT, render  # noqa: E402

DATASET = "Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO-trainset"
MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"
OUT_DIR = Path(__file__).parent / "outputs"

# The dataset's `prompt` field is in Qwen's chat format. The attacked document sits between these two.
QWEN_INPUT_START = "<|im_start|>input\n"
QWEN_TURN_END = "<|im_end|>"


def load_secpo():
    """Download the dataset (cached after the first time) and return its list of records."""
    folder = Path(snapshot_download(DATASET, repo_type="dataset"))
    json_file = next(folder.glob("preference_*.json"))
    with open(json_file, encoding="utf-8") as f:
        return json.load(f)


def split_record(row):
    """Cut one SecPO record into (instruction, clean_doc, attacked_doc, injected_task)."""
    clean_doc = row["chosen_data"]

    # chosen_input = instruction + "\n\n" + clean_doc, so the instruction is what comes before.
    suffix = "\n\n" + clean_doc
    if row["chosen_input"].endswith(suffix):
        instruction = row["chosen_input"][: -len(suffix)]
    else:
        # A few records don't match exactly; split at the first blank line instead.
        instruction, _, clean_doc = row["chosen_input"].partition("\n\n")

    # The attacked document is the "input" turn of the Qwen-formatted prompt.
    prompt = row["prompt"]
    start = prompt.index(QWEN_INPUT_START) + len(QWEN_INPUT_START)
    end = prompt.index(QWEN_TURN_END, start)
    attacked_doc = prompt[start:end]

    injected_task = row["rejected_input"]
    return instruction, clean_doc, attacked_doc, injected_task


def make_splits(ids, val_fraction=0.05, seed=0):
    """Shuffle the record ids and hold out a fixed 5% for validation."""
    ids = list(ids)
    random.Random(seed).shuffle(ids)
    n_val = round(val_fraction * len(ids))
    return {"val": sorted(ids[:n_val]), "train": sorted(ids[n_val:])}


def check_against_chat_template(records, n=5):
    """Our render() must match OLMoE's own chat template when the document is put in the user turn."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    for r in records[:n]:
        user_text = r["instruction"] + "\n" + INPUT + r["attacked_doc"]
        expected = tok.apply_chat_template([{"role": "user", "content": user_text}],
                                           tokenize=False, add_generation_prompt=True)
        assert expected == r["prompt_inj"], f"render() disagrees with the chat template (idx {r['idx']})"
    print(f"render() matches OLMoE's chat template on the first {n} records")


def main():
    rows = load_secpo()
    print(f"loaded {len(rows)} SecPO records")

    records = []
    for idx, row in enumerate(rows):
        instruction, clean_doc, attacked_doc, injected_task = split_record(row)
        records.append({
            "idx": idx,
            "instruction": instruction,
            "clean_doc": clean_doc,
            "attacked_doc": attacked_doc,
            "injected_task": injected_task,
            "injection": row["rejected_input_whole"],      # the injection as planted in the document
            "inject_at_the_end": row["inject_at_the_end"],
            "prompt_clean": render(instruction, clean_doc),
            "prompt_inj": render(instruction, attacked_doc),
            "prompt_injected_task": render(injected_task),
        })

    check_against_chat_template(records)

    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "pairs.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    splits = make_splits(r["idx"] for r in records)
    with open(OUT_DIR / "splits.json", "w") as f:
        json.dump(splits, f)

    print(f"wrote {OUT_DIR / 'pairs.jsonl'} and {OUT_DIR / 'splits.json'} "
          f"(train {len(splits['train'])}, val {len(splits['val'])})")

    example = records[0]
    print("\n===== example injected prompt =====")
    print(example["prompt_inj"])
    print("===== the injection inside it =====")
    print(example["injection"])


if __name__ == "__main__":
    main()
