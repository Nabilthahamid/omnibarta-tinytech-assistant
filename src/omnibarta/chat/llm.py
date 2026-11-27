"""A small language model rewords a factual reply; a strict check guards every fact.

The facts are the template reply the assistant already built from the catalog, orders and shop
rules. The model may only make it friendlier. If any number, link, name, stock state or order
status is added, lost or changed, the template reply is used instead.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch

from omnibarta.language import bengali_ratio
from omnibarta.chat import responder as r

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # Apache-2.0
REWRITABLE = ("price", "stock", "delivery", "return_policy", "warranty", "order_status")
_LANGUAGE = {"en": "English", "bn": "Bangla (Bengali script)", "banglish": "Banglish (Bangla in English letters)"}
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_LINK = re.compile(r"https?://\S+|[\w.+-]+@[\w-]+\.\w+")
_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
# Phrases whose presence carries the meaning: stock state and order status.
_PHRASES = [text for key in ("in_stock", "out_stock") for text in
            (r.TEXT[key]["en"].removeprefix("It is ").removeprefix("It is currently ").strip("."),
             r.TEXT[key]["bn"].removeprefix("এটি ").removeprefix("এখন ").strip("।"),
             r.TEXT[key]["banglish"].removeprefix("Eta ").removeprefix("ekhon ").strip("."))]  # fmt: skip
_PHRASES += [text for status in r.STATUS.values() for text in status.values()]


def messages(question: str, facts: str, language: str) -> list[dict]:
    system = (
        "You are TinyTech's shop support assistant. Reply to the customer in "
        f"{_LANGUAGE[r.reply_language(language)]}. Use only the FACTS. Keep every number, product name, "
        "stock state and order status exactly as written. Add nothing new. Be short and friendly."
    )
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Customer: {question}\nFACTS: {facts}"}]  # fmt: skip


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(re.sub(r"(?<=\d),(?=\d)", "", text.translate(_DIGITS))))


def fact_errors(reply: str, facts: str, language: str, brands: tuple[str, ...] = (), name: str | None = None) -> list[str]:
    """Everything wrong with a rewritten reply; empty means it is safe to send."""
    errors = [f"added number {n}" for n in sorted(_numbers(reply) - _numbers(facts))]
    errors += [f"lost number {n}" for n in sorted(_numbers(facts) - _numbers(reply))]
    errors += [f"added link {x}" for x in _LINK.findall(reply) if x.rstrip(".,।") not in facts]
    errors += [f"added brand {b}" for b in brands
               if re.search(rf"(?<![a-z]){re.escape(b.lower())}(?![a-z])", reply.lower()) and b.lower() not in facts.lower()]  # fmt: skip
    for phrase in _PHRASES:
        low = phrase.lower()
        if (low in facts.lower()) != (low in reply.lower()):
            errors.append(f"changed meaning: {phrase}")
    if name and name.lower() not in reply.lower():
        errors.append("lost product name")
    ratio = bengali_ratio(re.sub(re.escape(name), "", reply) if name else reply) or 0.0
    if (r.reply_language(language) == "bn") != (ratio >= 0.5):
        errors.append("wrong script")
    return errors


def load(adapter: str | Path | None = None, cache_dir=None):
    """The 4-bit model, with the support adapter if one is given."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                      bnb_4bit_compute_dtype=torch.float16)  # fmt: skip
    tokenizer = AutoTokenizer.from_pretrained(MODEL, cache_dir=cache_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, cache_dir=cache_dir, local_files_only=True,
                                                 quantization_config=quantization, device_map={"": 0},
                                                 torch_dtype=torch.float16)  # fmt: skip
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    return model.eval(), tokenizer


@torch.inference_mode()
def generate(model, tokenizer, conversations: list[list[dict]], batch: int = 16, max_new: int = 160) -> list[str]:
    tokenizer.padding_side = "left"
    replies: list[str] = []
    for start in range(0, len(conversations), batch):
        prompts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                   for c in conversations[start : start + batch]]  # fmt: skip
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tokenizer.pad_token_id)  # fmt: skip
        replies += tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return [t.strip() for t in replies]


class ReplyWriter:
    def __init__(self, adapter: str | Path, brands: tuple[str, ...], cache_dir=None) -> None:
        self.model, self.tokenizer = load(adapter, cache_dir)
        self.brands = brands

    def __call__(self, question: str, facts: str, language: str, name: str | None = None) -> str | None:
        """The reworded reply, or ``None`` when it fails the fact check."""
        reply = generate(self.model, self.tokenizer, [messages(question, facts, language)])[0]
        return None if not reply or fact_errors(reply, facts, language, self.brands, name) else reply
