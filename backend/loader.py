import json

import tables
import torch
from transformers import AutoConfig
from transformers.models.qwen4_moe import Qwen4MoeForCausalLM


def load_model():
    tables.install()
    cfg = AutoConfig.from_pretrained("weights").text_config
    cfg._experts_implementation = "grouped_mm"
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(cfg)
    with open("weights/model.safetensors.index.json") as index:
        wm = json.load(index)["weight_map"]
    keys = {k.replace("model.language_model.", "model."): k for k in wm}
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRotaryEmbedding,
    )

    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).cuda()
    for layer in model.modules():
        if isinstance(layer, tables.MmapNGramEmbedding):
            layer._dev = torch.empty(0, device="cuda")
    state = model.state_dict()
    assert set(state) <= keys.keys()
    buf = bytearray(32 * 1024**2)
    done = 0
    for fn in sorted({wm[keys[k]] for k in state}):
        path = "weights/" + fn
        off, h = tables._header(path)
        with open(path, "rb", buffering=0) as f:
            for name in sorted(
                (k for k in state if wm[keys[k]] == fn),
                key=lambda k: h[keys[k]]["data_offsets"][0],
            ):
                entry = h[keys[name]]
                assert tuple(entry["shape"]) == tuple(state[name].shape), name
                dtype = {"BF16": torch.bfloat16, "I64": torch.int64}[entry["dtype"]]
                dest = torch.empty(entry["shape"], device="cuda", dtype=dtype)
                raw = dest.view(-1).view(torch.uint8)
                start, end = entry["data_offsets"]
                assert end - start == raw.numel()
                f.seek(off + start)
                for i in range(0, end - start, len(buf)):
                    n = min(len(buf), end - start - i)
                    if f.readinto(memoryview(buf)[:n]) != n:
                        raise OSError(f"Short read in {path}")
                    raw[i : i + n].copy_(
                        torch.frombuffer(buf, dtype=torch.uint8, count=n)
                    )
                state[name] = dest
                done += 1
        print(
            fn,
            done,
            "of",
            len(state),
            "allocated GB",
            round(torch.cuda.memory_allocated() / 1e9, 2),
            flush=True,
        )
    model.load_state_dict(state, strict=True, assign=True)
    assert all(t.is_cuda for t in [*model.parameters(), *model.buffers()])
    del state, buf
    return model
