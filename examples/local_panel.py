"""Offline, order-controlled, event-level review. Writes proposals, never applies them.

Requires a local checkpoint and extra libraries described in docs/refinement.md.
Example: python examples/local_panel.py TAKE CHECKPOINT OUTPUT --family smol
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image
from scipy.signal import resample_poly

from fretisland.audio import SR
from fretisland.manifest import fingerprint
from fretisland.panel import confirm, decision, focus, question
from fretisland.session import bindings, digest, load, save, state
from fretisland.triage import rank_bars


def load_reviewer(family, folder, device, *, encode=False):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    torch.set_num_threads(3)
    torch.manual_seed(101)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    options = dict(
        local_files_only=True,
        dtype=dtype,
        device_map={"": 0 if device == "cuda" else "cpu"},
        attn_implementation="sdpa",
    )
    if family != "smol" and device == "cuda":
        skip = ["lm_head"] if family == "omni" else ["lm_head", "visual", "audio_tower"]
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=skip,
        )
    if family == "omni":
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

        net = Qwen2_5OmniThinkerForConditionalGeneration
        processor = Qwen2_5OmniProcessor.from_pretrained(folder, local_files_only=True)
    else:
        processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        if family == "q3":
            from transformers import Qwen3VLForConditionalGeneration

            net = Qwen3VLForConditionalGeneration
        else:
            net = AutoModelForImageTextToText
            processor.image_processor.do_image_splitting = False
            processor.image_processor.size = {"longest_edge": 512}
    model, info = net.from_pretrained(folder, output_loading_info=True, **options)
    model.eval()
    if info["missing_keys"]:
        raise ValueError("Missing weights in the local checkpoint")
    print(
        "ready",
        family,
        "missing",
        len(info["missing_keys"]),
        "extra",
        len(info["unexpected_keys"]),
        flush=True,
    )
    if family == "omni":
        # We never ask the talker for speech. Avoid materializing unused logits.
        model.lm_head.register_forward_pre_hook(lambda module, args: (args[0][:, -1:],))
    representation = []
    if encode:

        def capture(module, args):
            representation.append(args[0][0, -1].detach().float().cpu().numpy().copy())

        head = model.lm_head if family == "omni" else model.get_output_embeddings()
        head.register_forward_pre_hook(capture)

    def classify(event, picture, wave, trial):
        if encode:
            representation.clear()
            role = "lead guitar" if event["lane"] == "lead" else "strummed rhythm guitar"
            prompt = (
                "The yellow pointers mark one pitch and the central instant. "
                "Red is rising energy. Green is sustained energy. "
                "The lower six bands show harmonics of that pitch. "
                + ("The instant is 0.70 s in the clip. " if wave is not None else "")
                + f"Does a new {role} note start at the marked pitch? Reply Y or N."
            )
            symbols = ["Y", "N"]
        else:
            prompt, labels = question(event, audio=wave is not None, trial=trial)
            symbols = list(labels) + ["?"]
        content = [{"type": "image"}]
        kw = {"images": [picture]}
        if wave is not None:
            kw["audio"] = [wave]
            content.append({"type": "audio"})
        content.append({"type": "text", "text": prompt})
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
        )
        inputs = processor(text=text, return_tensors="pt", **kw)
        inputs = {
            k: v.to(device, dtype=dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        ids = [processor.tokenizer.encode(k, add_special_tokens=False) for k in symbols]
        if not all(len(row) == 1 for row in ids):
            raise ValueError("Expected one token per alternative")
        with torch.inference_mode():
            if family != "omni":
                inputs["logits_to_keep"] = 1
            probs = (
                model(**inputs, use_cache=False)
                .logits[0, -1, [i[0] for i in ids]]
                .float()
                .softmax(-1)
            )
        if encode:
            if len(representation) != 1:
                raise ValueError("Expected one language-head input per note")
            return representation.pop(), float(probs[0].item())
        return decision(dict(zip(symbols, probs.cpu().tolist(), strict=True)), labels)

    return classify


def _clip(tracks, event):
    if not tracks:
        return None
    center = round(event["ms"] * 16)
    y = tracks[event["lane"]]
    a, b = max(0, center - 11200), min(len(y), center + 11200)
    wav = np.zeros(22400, dtype="f")
    wav[a - center + 11200 : b - center + 11200] = y[a:b]
    return wav * (0.92 / max(0.01, abs(wav).max()))


def patch(card, rows, method):
    return dict(
        binding=card["binding"],
        bar=card["bar"],
        edits=[dict(id=r["id"], pick=r[method]["choice"]) for r in rows if r[method]["accepted"]],
    )


def checkpoint_id(folder):
    """Same path with new weights must invalidate a resumed review."""
    assets = {".bin", ".safetensors", ".json", ".txt", ".model", ".jinja"}
    files = {
        f.name: fingerprint(f)
        for f in sorted(folder.iterdir())
        if f.is_file() and f.suffix in assets
    }
    if not files:
        raise ValueError("Expected a local processor and model checkpoint")
    return digest(files)


def validate_rows(card, rows, single):
    wanted = [e for e in card["events"] if e["editable"]]
    if len(rows) != len(wanted):
        raise ValueError("Incomplete review")
    for event, row in zip(wanted, rows, strict=True):
        if event["id"] != row["id"] or row["bar"] != card["bar"]:
            raise ValueError("Unrelated review row")
        for method, trial in [("first", 1), ("second", 2)] + ([("single", 0)] if single else []):
            _, mapping = question(event, trial=trial)
            if row[method] != decision(row[method]["scores"], mapping):
                raise ValueError("Inconsistent option mapping or decision")
        if row["balanced"] != confirm(row["first"], row["second"]):
            raise ValueError("Inconsistent balanced decision")


def review(args):
    session, _, score = state(args.take)
    tokens = bindings(session, score)
    selected = None
    if args.top is not None:
        selected = {r["bar"] for r in rank_bars(score, args.top)}
        if not selected:
            raise ValueError("No unresolved bars to review")
    identity = checkpoint_id(args.checkpoint)
    include_audio = args.family == "omni"
    tracks = {}
    if include_audio:
        for lane in score["sources"]:
            y, rate = sf.read(args.take / (lane + ".wav"), dtype="float32")
            if rate != SR or y.ndim != 1:
                raise ValueError("Use the listening copies written by the harness")
            tracks[lane] = resample_poly(y, 320, 441)
    classify = load_reviewer(args.family, args.checkpoint, args.device)
    start = time.monotonic()
    rows_done = 0
    for place in ("details", "balanced", "single"):
        (args.output / place).mkdir(exist_ok=True, parents=True)
    valid_bars = set()
    for packet in sorted((args.take / "packets").iterdir()):
        card = load(packet / "request.json")
        bar = card["bar"]
        if selected is not None and bar not in selected:
            continue
        if card["binding"] != tokens.get(str(bar)):
            continue
        if bar in valid_bars:
            raise ValueError("Duplicate packet")
        valid_bars.add(bar)
        name = f"{bar:04}.json"
        dest = args.output / "details" / name
        config = dict(
            family=args.family,
            device=args.device,
            single=args.single,
            binding=card["binding"],
            bar=bar,
            checkpoint_id=identity,
            card_id=digest(card),
            image_id=fingerprint(packet / "evidence.png"),
            script_id=fingerprint(Path(__file__)),
        )
        if dest.exists():
            prior = load(dest)
            if prior["config"] != config:
                raise ValueError("Unrelated cached decision. Use a fresh output folder.")
            rows = prior["rows"]
        else:
            image = Image.open(packet / "evidence.png").convert("RGB")
            rows = []
            for e in card["events"]:
                if not e["editable"]:
                    continue
                picture = focus(image, card, e)
                wave = _clip(tracks, e)
                row = dict(id=e["id"], bar=bar)
                if args.single:
                    row["single"] = classify(e, picture, wave, 0)
                row["first"] = classify(e, picture, wave, 1)
                row["second"] = classify(e, picture, wave, 2)
                row["balanced"] = confirm(row["first"], row["second"])
                rows.append(row)
        validate_rows(card, rows, args.single)
        if not dest.exists():
            save(dest, dict(config=config, rows=rows))
        for method in ["balanced", "single"] if args.single else ["balanced"]:
            save(args.output / method / name, patch(card, rows, method))
        rows_done += len(rows)
        print(
            "bar",
            bar,
            "events",
            rows_done,
            "elapsed",
            round(time.monotonic() - start, 2),
            flush=True,
        )
    if not valid_bars or (selected is not None and selected != valid_bars):
        raise ValueError("Run fret pack first for the current version of the take")
    print(json.dumps(dict(family=args.family, bars=len(valid_bars), events=rows_done)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("take", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--family", choices=["smol", "q3", "omni"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--single", action="store_true", help="Also stage a single-pass control")
    parser.add_argument("--top", type=int, help="Review only this many priority bars from the take")
    review(parser.parse_args())


if __name__ == "__main__":
    main()
