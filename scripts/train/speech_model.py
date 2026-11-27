#!/usr/bin/env python
"""Fine-tune Whisper small for Bangla and compare it on the FLEURS test set.

    python scripts/train/speech_model.py [--steps 2500]

Needs scripts/prepare/download.py (OpenSLR 53 part 0) and data/raw/fleurs/bn_in.
Writes models/asr/ (CTranslate2 model for faster-whisper) and reports/voice.md.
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
from omnibarta.metrics import error_rates  # noqa: E402
from omnibarta.metrics import save_metrics  # noqa: E402
from omnibarta.voice.asr import FasterWhisperASR  # noqa: E402
from omnibarta.voice import finetune_asr as asr  # noqa: E402

BASE, TEST_CLIPS = "openai/whisper-small", 200


def fleurs(folder: Path, count: int, seed: int) -> list[tuple[Path, str]]:
    rows = []
    for line in (folder / "test.tsv").read_text(encoding="utf-8").splitlines():
        columns = line.split("\t")
        if len(columns) >= 3 and (folder / "test" / columns[1]).is_file():
            rows.append((folder / "test" / columns[1], columns[2]))
    rows.sort()
    return random.Random(seed).sample(rows, min(count, len(rows)))


def measure_faster(config, cache, model: str, waves: list, references: list[str]) -> dict:
    """The model as the assistant runs it: faster-whisper, int8 weights."""
    settings = config.asr.model_copy(update={"model": model, "language": "bn"})
    recogniser = FasterWhisperASR(settings, download_root=cache)
    recogniser.transcribe(waves[0])  # load before timing
    started, texts = time.time(), []
    for wave in waves:
        texts.append(recogniser.transcribe(wave).text)
    result = error_rates(texts, references, "bn")
    result["seconds_per_clip"] = round((time.time() - started) / len(waves), 2)
    del recogniser
    gc.collect()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-5, help="learning rate")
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
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    output, reports = tracking.destinations(args, REPO / "models" / "asr", config.paths.reports_root)
    tuned, converted = output / "whisper-small-bn", output / "ct2"
    clips = asr.read_openslr(config.paths.data_root / "raw" / "openslr53")
    train_clips, val_clips = asr.split_by_speaker(clips, 300, config.seed)
    speakers = {c.speaker for c in train_clips} & {c.speaker for c in val_clips}
    assert not speakers, "a speaker is in both training and validation"
    print(f"clips: train {len(train_clips)}, validation {len(val_clips)}", flush=True)
    test = fleurs(config.paths.data_root / "raw" / "fleurs" / "bn_in", TEST_CLIPS, config.seed)
    waves, references = [asr.load_audio(p) for p, _ in test], [t for _, t in test]
    processor = WhisperProcessor.from_pretrained(BASE, cache_dir=cache, language="bengali", task="transcribe")

    results: dict = {}
    history = []
    if not args.evaluate_only:
        model = WhisperForConditionalGeneration.from_pretrained(BASE, cache_dir=cache)
        model.generation_config.forced_decoder_ids = None
        model.to("cuda")
        results["whisper-small, untrained"] = error_rates(asr.transcribe(model, processor, waves), references, "bn")
        print("untrained:", results["whisper-small, untrained"], flush=True)
        model.generation_config.language, model.generation_config.task = "bengali", "transcribe"
        history = asr.train(model, processor, train_clips, val_clips, tuned, args.steps, args.batch,
                            lr=args.lr, log=lambda row: print(row, flush=True))  # fmt: skip
        peak = torch.cuda.max_memory_allocated() / 1024**3
        del model
        gc.collect()
        torch.cuda.empty_cache()
    model = WhisperForConditionalGeneration.from_pretrained(tuned).to("cuda")
    results["whisper-small, fine-tuned"] = error_rates(asr.transcribe(model, processor, waves), references, "bn")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    import ctranslate2

    ctranslate2.converters.TransformersConverter(str(tuned)).convert(str(converted), quantization="float16", force=True)
    processor.tokenizer.backend_tokenizer.save(str(converted / "tokenizer.json"))
    processor.feature_extractor.save_pretrained(converted)
    results["fine-tuned, as used by the assistant (faster-whisper)"] = measure_faster(config, cache, str(converted), waves, references)
    results["large-v3, as used before (faster-whisper)"] = measure_faster(config, cache, "large-v3", waves, references)
    tuned_wer = results["fine-tuned, as used by the assistant (faster-whisper)"]["wer"]
    old_wer = results["large-v3, as used before (faster-whisper)"]["wer"]
    use = tuned_wer < old_wer
    (output / "meta.json").write_text(json.dumps({"use_for_bangla": use, "results": results}, indent=2), encoding="utf-8")

    lines = ["# Bangla speech recognition", "",
             f"Test: {len(test)} FLEURS bn_in clips, never used for training. Training: {len(train_clips)} clips of "
             f"OpenSLR 53 (part 0), validation {len(val_clips)} clips from other speakers.", "",
             "| model | word error rate | character error rate | seconds per clip |", "|---|---|---|---|"]  # fmt: skip
    lines += [f"| {name} | {r['wer']:.3f} | {r['cer']:.3f} | {r.get('seconds_per_clip', '-')} |" for name, r in results.items()]
    lines += ["", f"The assistant uses the {'fine-tuned model' if use else 'large-v3 model'} for Bangla speech."]
    if history:
        lines += ["", "## Training", "", "| step | loss | validation WER |", "|---|---|---|"]
        lines += [f"| {h['step']} | {h['train_loss']:.3f} | {h['validation']['wer']:.3f} |" for h in history]
        lines += ["", f"Peak GPU memory in training: {peak:.1f} GB."]
    lines += ["", "## How to read this", "",
              "- FLEURS is read news-style text, not shop requests. Own shop voice queries were not recorded.",
              "- Only one of sixteen OpenSLR 53 parts was used; more data should lower the error further."]  # fmt: skip
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "voice.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_metrics(reports, "voice", {"results": results, "use_fine_tuned": use})
    params = {"base_model": BASE, "steps": args.steps, "batch_size": args.batch, "learning_rate": args.lr,
              "seed": config.seed, "train_clips": len(train_clips), "test_clips": len(test),
              "evaluate_only": args.evaluate_only}
    with tracking.training_run(args, "speech-model", params, started=begun) as run:
        for row in history:
            run.step(row["step"], {"train_loss": row["train_loss"], "validation_wer": row["validation"]["wer"]})
        run.results({"test": results})
        run.files(tuned, folder="model")
        run.files(reports / "voice.md", folder="reports")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
