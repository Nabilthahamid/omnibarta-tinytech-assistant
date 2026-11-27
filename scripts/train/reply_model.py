#!/usr/bin/env python
"""Fine-tune the reply model with QLoRA and compare it with the untrained model.

    python scripts/train/reply_model.py [--steps 700]

Writes models/reply/ (LoRA adapter) and reports/reply.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

import torch  # noqa: E402

from omnibarta import tracking  # noqa: E402
from omnibarta.config import apply_environment, hub_cache_dir, load_config  # noqa: E402
from omnibarta.text import examples as support_data  # noqa: E402
from omnibarta.catalog import Catalog  # noqa: E402
from omnibarta.metrics import rouge_l  # noqa: E402
from omnibarta.metrics import save_metrics  # noqa: E402
from omnibarta.chat import llm, reply_data  # noqa: E402


def encode(tokenizer, example) -> dict:
    """Only the assistant's words carry labels."""
    chat = llm.messages(example.question, example.facts, example.language)
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    answer_ids = tokenizer(example.target + tokenizer.eos_token, add_special_tokens=False).input_ids
    return {"ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def evaluate(model, tokenizer, examples, brands) -> dict:
    replies = llm.generate(model, tokenizer, [llm.messages(e.question, e.facts, e.language) for e in examples])

    def block(index: list[int]) -> dict:
        errors = [llm.fact_errors(replies[i], examples[i].facts, examples[i].language, brands, examples[i].name) for i in index]
        share = lambda test: round(sum(test(x) for x in errors) / max(1, len(errors)), 4)
        return {"n": len(index), "passes_fact_check": share(lambda x: not x),
                "adds_unsupported_fact": share(lambda x: any(m.startswith("added") for m in x)),
                "wrong_script": share(lambda x: "wrong script" in x),
                "rouge_l": round(rouge_l([replies[i] for i in index], [examples[i].target for i in index]), 4)}  # fmt: skip

    result = {"all": block(list(range(len(examples))))}
    for language in ("bn", "en", "banglish"):
        result[language] = block([i for i, e in enumerate(examples) if e.language == language])
    result["samples"] = [{"facts": examples[i].facts, "reply": replies[i]} for i in range(0, len(examples), 17)][:6]
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4, help="learning rate")
    tracking.add_arguments(parser)
    args = parser.parse_args(argv)
    begun = time.time()
    config = load_config()
    apply_environment(config)
    if not args.no_mlflow:
        tracking.check_server()
    cache = hub_cache_dir(config)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    products = Catalog(config.paths.data_root / "catalog" / "catalog.db").all()
    brands = tuple(sorted({b for p in products for b in p.brands if len(b) >= 4}))
    shuffled = products[:]
    random.Random(config.seed).shuffle(shuffled)
    cut = int(0.8 * len(shuffled))
    asked = support_data.template_examples([p.name for p in products], 6, config.seed)
    train = reply_data.build(shuffled[:cut], asked["train"], 4800, config.seed)
    test = reply_data.build(shuffled[cut:], asked["test"], 240, config.seed + 1)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model, tokenizer = llm.load(None, cache)
    results = {"Qwen2.5-1.5B-Instruct, untrained": evaluate(model, tokenizer, test, brands)}
    print("untrained:", results["Qwen2.5-1.5B-Instruct, untrained"]["all"], flush=True)

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))  # fmt: skip
    model.config.use_cache = False
    model.train()
    rows = [encode(tokenizer, e) for e in train]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps, pct_start=max(0.1, 2 / args.steps), anneal_strategy="linear")
    pad = tokenizer.pad_token_id
    random.shuffle(rows)
    losses = []
    for step in range(args.steps):
        start = (step * args.batch) % (len(rows) - args.batch)
        chunk = rows[start : start + args.batch]
        longest = max(len(x["ids"]) for x in chunk)
        fill = lambda key, value: torch.tensor([x[key] + [value] * (longest - len(x[key])) for x in chunk], device=model.device)
        mask = torch.tensor([[1] * len(x["ids"]) + [0] * (longest - len(x["ids"])) for x in chunk], device=model.device)
        loss = model(input_ids=fill("ids", pad), attention_mask=mask, labels=fill("labels", -100)).loss
        if not torch.isfinite(loss):
            raise FloatingPointError("training loss is not finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if (step + 1) % 100 == 0:
            print(f"step {step + 1}: loss {sum(losses[-100:]) / 100:.4f}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 1024**3
    output, reports = tracking.destinations(args, REPO / "models" / "reply", config.paths.reports_root)
    model.save_pretrained(output)
    model.eval()
    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    results["fine-tuned (QLoRA)"] = evaluate(model, tokenizer, test, brands)
    (output / "meta.json").write_text(json.dumps({"base": llm.MODEL, "steps": args.steps}), encoding="utf-8")
    del model
    gc.collect()

    lines = ["# Reply model", "", f"Base: {llm.MODEL} in 4-bit, LoRA rank 16. Training examples: {len(train)}; "
             f"test: {len(test)} on products never seen in training. Peak GPU memory in training: {peak:.1f} GB.", "",
             "| model | language | n | passes fact check | adds unsupported fact | wrong script | ROUGE-L |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, result in results.items():
        for language, s in result.items():
            if language != "samples":
                lines.append(f"| {name} | {language} | {s['n']} | {s['passes_fact_check']:.3f} | "
                             f"{s['adds_unsupported_fact']:.3f} | {s['wrong_script']:.3f} | {s['rouge_l']:.3f} |")  # fmt: skip
    for name, result in results.items():
        lines += ["", f"## Examples: {name}", ""]
        lines += [f"- facts: {x['facts']!r}\n  reply: {x['reply']!r}" for x in result["samples"]]
    lines += ["", "## How to read this", "",
              "- Target replies were written by the developer from templates, so ROUGE-L favours the fine-tuned model.",
              "- A reply that fails the fact check is never sent; the assistant uses the template reply.",
              "- No human rated the replies. Do that before relying on the model's Bangla."]  # fmt: skip
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "reply.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    scores = {k: {l: s for l, s in v.items() if l != "samples"} for k, v in results.items()}
    save_metrics(reports, "reply", scores)
    params = {"base_model": llm.MODEL, "steps": args.steps, "batch_size": args.batch, "learning_rate": args.lr,
              "lora_rank": 16, "seed": config.seed, "train_examples": len(train)}
    with tracking.training_run(args, "reply-model", params, started=begun) as run:
        for step in range(9, len(losses), 10):
            run.step(step + 1, {"train_loss": sum(losses[step - 9 : step + 1]) / 10})
        run.results(scores)
        run.files(output / "adapter_model.safetensors", output / "adapter_config.json", folder="model")
        run.files(reports / "reply.md", folder="reports")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
