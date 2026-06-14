"""Standalone evaluation of a (LoRA) policy on the GSM8K test set.

Reports three numbers:
  * accuracy           — exact numeric match
  * partial_accuracy   — answer within 10% of ground truth
  * format_accuracy    — fraction of completions whose template parses

Run as:
    python evaluate.py [--base] [--step N] [--preset greedy|standard|liberal]
                       [--seed N] [--label NAME] [--json-out PATH]

--seed N        shifts all generation seeds by N*1000 so independent stochastic
                runs don't share RNG state. Has no effect under greedy decoding.
--label NAME    tag written into the JSON output (default: auto-derived).
--json-out PATH write per-example results + aggregates to this JSON file.
                Default: ../outputs/results/<label>_<preset>_seed<N>_<ts>.json
"""
import argparse
import json
import os
from datetime import datetime

from tqdm.auto import tqdm
from tunix.generate import sampler as sampler_lib
from tunix.sft import checkpoint_manager as ckpt_manager_lib

from config import (
    CKPT_DIR,
    GENERATION_CONFIGS,
    MAX_PROMPT_LENGTH,
    NUM_TEST_BATCHES,
    TEST_DATA_DIR,
    TOTAL_GENERATION_STEPS,
    TRAIN_DATA_DIR,
    TRAIN_FRACTION,
    TRAIN_MICRO_BATCH_SIZE,
    NUM_BATCHES,
    NUM_EPOCHS,
    DATA_SOURCE,
)
from data import SYSTEM_PROMPT, TEMPLATE, build_train_val_test
from model import build_mesh, download_weights, load_base_model, get_lora_model, load_tokenizer, model_config_for
from rewards import match_format, match_numbers

_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "results")


def generate(question, sampler, eos_tokens, temperature=0.7, top_k=50, top_p=0.95, seed=None):
    if isinstance(question, str):
        batch = [TEMPLATE.format(system_prompt=SYSTEM_PROMPT, question=question)]
    else:
        batch = [TEMPLATE.format(system_prompt=SYSTEM_PROMPT, question=q) for q in question]

    out = sampler(
        input_strings=batch,
        max_generation_steps=TOTAL_GENERATION_STEPS,
        temperature=temperature, top_k=top_k, top_p=top_p,
        echo=False, seed=seed, eos_tokens=eos_tokens,
    )
    return out.text[0] if isinstance(question, str) else out.text


def evaluate(dataset, sampler, eos_tokens, temperature=0.7, top_k=50, top_p=0.95,
             num_passes=1, seed_offset=0):
    """Run evaluation and return aggregate stats plus per-example correctness.

    seed_offset shifts generation seeds by seed_offset*1000 so that two
    stochastic runs (seed_offset=0 and seed_offset=1) draw independent samples.
    """
    corr = partially_corr = corr_format = total = 0
    per_example = []

    for batch in tqdm(dataset):
        answers = batch["answer"]
        questions = batch["question"]
        per_q = [[] for _ in range(len(questions))]
        for p in range(num_passes):
            actual_seed = seed_offset * 1000 + p
            responses = generate(questions, sampler, eos_tokens, temperature, top_k, top_p,
                                 seed=actual_seed)
            for i, r in enumerate(responses):
                per_q[i].append(r)

        for q, responses, ans in zip(questions, per_q, answers):
            got_corr = got_partial = got_format = False
            for r in responses:
                ext = guess.group(1) if (guess := match_numbers.search(r)) is not None else "-1e9"
                try:
                    if float(ext.strip()) == float(ans.strip()):
                        got_corr = True
                    ratio = float(ext.strip()) / float(ans.strip())
                    if 0.9 <= ratio <= 1.1:
                        got_partial = True
                except Exception:
                    pass
                if match_format.search(r) is not None:
                    got_format = True
                if got_corr and got_partial and got_format:
                    break

            corr += int(got_corr)
            partially_corr += int(got_partial)
            corr_format += int(got_format)
            total += 1
            per_example.append({"correct": got_corr, "partial": got_partial, "format": got_format})
            if total % 10 == 0:
                print(f"===> corr={corr} total={total} acc={corr/total*100:.2f}% "
                      f"partial={partially_corr/total*100:.2f}% fmt={corr_format/total*100:.2f}%")

    return corr, total, corr/total*100, partially_corr/total*100, corr_format/total*100, per_example


def _save_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    # Never silently overwrite an existing result file.
    if os.path.exists(path):
        raise FileExistsError(
            f"Result file already exists: {path}\n"
            "Delete it manually or choose a different --json-out path."
        )
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Results saved to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="greedy", choices=list(GENERATION_CONFIGS))
    ap.add_argument("--source", default=DATA_SOURCE, choices=["tfds", "kaggle"])
    ap.add_argument("--base", action="store_true",
                    help="Evaluate the base model without any LoRA checkpoint.")
    ap.add_argument("--step", type=int, default=None,
                    help="Restore a specific checkpoint step (default: latest).")
    ap.add_argument("--seed", type=int, default=0,
                    help="Seed offset for generation (seed_offset*1000 + pass_idx). "
                         "No effect under greedy decoding.")
    ap.add_argument("--label", type=str, default=None,
                    help="Human-readable model tag stored in the JSON output.")
    ap.add_argument("--json-out", type=str, default=None,
                    help="Path to write JSON results. Default: auto-named in outputs/results/.")
    args = ap.parse_args()

    # Derive label from arguments when not explicitly given.
    if args.label is None:
        args.label = "base" if args.base else f"v5_step{args.step or 'latest'}"

    mesh = build_mesh()
    local_path, eos_tokens = download_weights()
    base, cfg = load_base_model(local_path, mesh)
    tokenizer, eos_tokens = load_tokenizer(eos_tokens)

    restored_step = None
    if args.base:
        model = base
        print("Evaluating base model (no LoRA, no checkpoint).")
    else:
        lora = get_lora_model(base, mesh)
        actor_ckpt_dir = os.path.join(CKPT_DIR, "actor")
        ckpt_mgr = ckpt_manager_lib.CheckpointManager(actor_ckpt_dir)
        restored_step, _ = ckpt_mgr.maybe_restore(lora, restore_only_lora_params=True, step=args.step)
        print(f"Restored LoRA weights from checkpoint step {restored_step}")
        model = lora

    _, _, test_ds = build_train_val_test(
        NUM_BATCHES, NUM_TEST_BATCHES, TRAIN_MICRO_BATCH_SIZE, TRAIN_FRACTION,
        NUM_EPOCHS, TRAIN_DATA_DIR, TEST_DATA_DIR, source=args.source,
    )

    sampler = sampler_lib.Sampler(
        transformer=model,
        tokenizer=tokenizer,
        cache_config=sampler_lib.CacheConfig(
            cache_size=MAX_PROMPT_LENGTH + TOTAL_GENERATION_STEPS + 256,
            num_layers=cfg.num_layers,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
        ),
    )

    n, t, acc, pacc, facc, per_example = evaluate(
        test_ds, sampler, eos_tokens,
        **GENERATION_CONFIGS[args.preset],
        seed_offset=args.seed,
    )
    print(f"\nFINAL: correct={n}/{t}  acc={acc:.2f}%  partial={pacc:.2f}%  format={facc:.2f}%")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.json_out is None:
        fname = f"{args.label}_{args.preset}_seed{args.seed}_{ts}.json"
        args.json_out = os.path.join(_RESULTS_DIR, fname)

    payload = {
        "label": args.label,
        "preset": args.preset,
        "seed": args.seed,
        "base": args.base,
        "step": restored_step,
        "correct": n,
        "total": t,
        "acc": acc,
        "partial_acc": pacc,
        "format_acc": facc,
        "per_example": per_example,
        "timestamp": ts,
    }
    _save_json(args.json_out, payload)


if __name__ == "__main__":
    main()
