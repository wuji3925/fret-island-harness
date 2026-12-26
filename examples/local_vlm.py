"""Optional single-event visual reviewer. Reads an exported packet, never the full track."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("packet", type=Path)
    cli.add_argument("model", help="Local SmolVLM-256M-Instruct checkpoint directory")
    cli.add_argument("--event")
    args = cli.parse_args()
    torch.set_num_threads(3)
    folder = args.packet
    obs = json.loads((folder / "request.json").read_text(encoding="utf8"))
    candidates = [
        e for e in obs["events"] if e["editable"] and (not args.event or e["id"] == args.event)
    ]
    if not candidates:
        cli.error("No editable event found")
    event = candidates[0]
    picture = Image.open(folder / "evidence.png").convert("RGB")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float32
    ).eval()
    question = (
        "This is a spectrogram of a guitar. Higher lines are higher notes. "
        f"At {event['ms']} ms on {event['lane']}, which notes are sounding? "
        f"Choose one letter for these MIDI pitches: {event['choices']}. "
        "X means no attack. Answer ? if unclear. Only give one letter."
    )
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[picture], return_tensors="pt")
    # Limit next-token selection to the offered choices and abstention.
    symbols = list(event["choices"]) + ["?"]
    ids = [processor.tokenizer.encode(s, add_special_tokens=False) for s in symbols]
    if not all(len(i) == 1 for i in ids):
        raise ValueError("Expected one token per choice")
    with torch.inference_mode():
        scores = model(**inputs).logits[0, -1, [i[0] for i in ids]].softmax(-1)
    pick = symbols[int(scores.argmax())]
    patch = dict(binding=obs["binding"], bar=obs["bar"], edits=[])
    top = scores.topk(2).values
    if pick != "?" and top[0] - top[1] >= 0.2:
        patch["edits"].append(dict(id=event["id"], pick=pick))
    (folder / "proposal.json").write_text(json.dumps(patch, indent=2), encoding="utf8")
    print(
        event["id"],
        dict(zip(symbols, scores.tolist(), strict=False)),
        pick,
        "edits:",
        patch["edits"],
    )


if __name__ == "__main__":
    main()
