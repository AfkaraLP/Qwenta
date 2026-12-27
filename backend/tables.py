"""Memory-map Qwen4 BF16 n-gram shards and fetch only the rows in use."""

import json
import os
import re
import struct

import numpy as np
import torch
from torch import nn

SNAP = os.path.abspath("weights")


def _header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


class _Table:
    """All n-gram shards of one PLE layer as memmaps: global row id -> (shard, row)."""

    def __init__(self, src, prefix):
        with open(f"{src}/model.safetensors.index.json") as index:
            wm = json.load(index)["weight_map"]
        shards = {}
        for k, fn in wm.items():
            if not k.startswith(prefix):
                continue
            off, hdr = _header(f"{src}/{fn}")
            h = hdr[k]
            a = h["data_offsets"][0]
            i = int(re.search(r"shard_(\d+)", k).group(1))
            shards[i] = np.memmap(
                f"{src}/{fn}",
                dtype=np.uint16,
                mode="r",
                offset=off + a,
                shape=tuple(h["shape"]),
            )
        self.shards = [shards[i] for i in range(len(shards))]
        self.rows = self.shards[0].shape[0]
        self.dim = self.shards[0].shape[1]

    def gather(self, ids_np):
        sid, row = np.divmod(ids_np, self.rows)
        out = np.empty((ids_np.size, self.dim), np.uint16)
        order = np.argsort(sid, kind="stable")
        s_sorted = sid[order]
        bounds = np.flatnonzero(np.diff(s_sorted)) + 1
        for grp in np.split(order, bounds):
            out[grp] = self.shards[sid[grp[0]]][row[grp]]
        return out


class MmapNGramEmbedding(nn.Module):
    def __init__(self, table: _Table):
        super().__init__()
        self.table = table
        self.register_buffer("_dev", torch.empty(0), persistent=False)

    @property
    def weight(
        self,
    ):  # the HF forward only reads .weight.device; "meta" makes it keep ids where they are
        return torch.empty(0, device="meta")

    @torch.no_grad()
    def forward(self, ids):
        flat = ids.reshape(-1)
        uniq, inv = torch.unique(flat, return_inverse=True)
        rows = self.table.gather(uniq.cpu().numpy())
        emb = (
            torch.from_numpy(rows)
            .to(ids.device, non_blocking=True)
            .view(torch.bfloat16)
        )
        return emb[inv].view(*ids.shape, self.table.dim)


def install(src=SNAP):
    """Patch the n-gram module class so every instance gets a disk-backed table instead of a 41 GB nn.Embedding."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    orig_init = M.Qwen4MoeTextNGramEmbedding.__init__
    tables = {}

    def init(self, config, embedding_dim, layer_idx, ple_layer_index=0):
        real = nn.Embedding
        M.nn.Embedding = lambda *a, **k: nn.Identity()  # skip the giant allocation
        try:
            orig_init(self, config, embedding_dim, layer_idx, ple_layer_index)
        finally:
            M.nn.Embedding = real
        prefix = f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding."
        if prefix not in tables:
            tables[prefix] = _Table(src, prefix)
        self.ngram_embedding = MmapNGramEmbedding(tables[prefix])

    M.Qwen4MoeTextNGramEmbedding.__init__ = init
