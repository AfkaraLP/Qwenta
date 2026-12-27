"""Recreate the activation difference from 16 paired prompts, offline."""

import json

import torch
from loader import load_model
from steering import VECTOR
from transformers import AutoTokenizer

questions = [
    "Who are you?",
    "Describe your job.",
    "What do you drive?",
    "Where do you live?",
    "How do you spend your evenings?",
    "What do you like to eat?",
    "How do you travel?",
    "What makes you happy?",
    "Where do you work?",
    "Who works for you?",
    "How do you get around?",
    "What's your busiest night?",
    "What do you check before you leave?",
    "How do you get inside?",
    "What's in your bag?",
    "What do people leave out for you?",
]


@torch.no_grad()
def main():
    config = json.loads(VECTOR.read_text())
    model = load_model().eval()
    tok = AutoTokenizer.from_pretrained("weights/tokenizer-compat")

    def record(module, args, y):
        nonlocal cached
        cached = y[0, -16:].clone().float()

    cached = None
    handle = model.model.layers[config["layer"]].register_forward_hook(record)

    def trace(q, role):
        msgs = [{"role": "system", "content": role}, {"role": "user", "content": q}]
        text = tok.apply_chat_template(
            msgs, tokenize=False, enable_thinking=False, add_generation_prompt=True
        )
        model(
            torch.tensor([tok.encode(text)], device="cuda"),
            use_cache=False,
            logits_to_keep=1,
        )
        return cached

    data = []
    for j, q in enumerate(questions):
        role = [
            "You are Santa Claus.",
            "You are Santa Claus, the gift giver from the North Pole.",
            "Answer as Santa Claus. Stay in character.",
            "You are Santa Claus. Your elves make toys and your reindeer pull your sleigh.",
        ][j % 4]
        neutral = [
            "You are an assistant.",
            "You are Qwen, the AI assistant from Alibaba.",
            "Answer as Qwen. Stay in character.",
            "You are Qwen. Your developers build AI and your users ask you questions.",
        ][j % 4]
        data.append(trace(q, role) - trace(q, neutral))

    handle.remove()
    config["delta"] = torch.stack(data).mean(0).tolist()
    VECTOR.with_name("regenerated.json").write_text(
        json.dumps(config, separators=(",", ":"))
    )


if __name__ == "__main__":
    main()
