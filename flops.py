"""
Base-only FLOPs counter for MTP forward passes.

This version intentionally measures only the baseline method.
It still supports both No-KV-cache and KV-cache accounting.

Baseline convention
-------------------
  - trunk       : shared trunk ((L - 1) transformer blocks)
  - heads       : eta MTP heads, all computed on the same full input
  - unembedding :
        predict-only step      -> eta vectors
        verify step            -> eta * eta vectors
  - compare     : eta - 1 greedy verification compares

Length convention
-----------------
total_len:
    No KV cache:
        full sequence length recomputed by a transformer block.
    KV cache:
        cached context length visible to the new query tokens.

new_len:
    number of newly computed query tokens in the current forward pass.
    For MTP draft/verification steps this is usually eta.
"""

import json
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    name: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    kv_head_size: int
    layers: int
    num_attention_heads: Optional[int] = None

    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)

        if "num_attention_heads" not in d:
            for alias in ("n_head", "num_heads", "attention_heads"):
                if alias in d:
                    d["num_attention_heads"] = d[alias]
                    break

        kwargs = {
            k: d[k]
            for k in cls.__dataclass_fields__
            if k in d
        }
        cfg = cls(**kwargs)

        if cfg.num_attention_heads is None:
            cfg.num_attention_heads = cls._infer_num_heads(cfg.hidden_size)

        return cfg

    @staticmethod
    def _infer_num_heads(hidden_size: int) -> int:
        for head_dim in (128, 64, 80, 96, 112, 160, 256):
            if hidden_size % head_dim == 0:
                return max(1, hidden_size // head_dim)
        return 1

    def approx_params(self):
        H = self.hidden_size
        I = self.intermediate_size
        V = self.vocab_size
        L = self.layers
        return L * (4 * H * H + 3 * H * I) + V * H


class FlopsCounter:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.V = cfg.vocab_size
        self.H = cfg.hidden_size
        self.I = cfg.intermediate_size
        self.KV = cfg.kv_head_size
        self.L = cfg.layers
        self.num_heads = int(cfg.num_attention_heads or 1)

    # ------------------------------------------------------------
    # Transformer block
    # ------------------------------------------------------------
    def _block(self, new_len, total_len):
        """
        Transformer block FLOPs for new_len query tokens attending over
        total_len visible positions.

        For no-cache full recompute, call with new_len=total_len.
        For KV-cache decoding, call with new_len=q_len and total_len=past/context.
        """
        H = self.H
        I = self.I
        KV = self.KV
        num_heads = self.num_heads
        head_size = H / num_heads

        new_len = int(new_len)
        total_len = int(total_len)

        if new_len <= 0 or total_len <= 0:
            return 0

        # attention
        rmsnorm = (4 * H + 2) * new_len
        qkv = new_len * (H + 2 * KV) * (2 * H - 1)
        rope = 3 * (H + KV) * new_len
        attn = (
            2 * new_len * total_len * H
            + new_len * head_size * num_heads * (2 * total_len - 1)
            + num_heads * new_len * (5 * total_len - 2)
        )
        oproj = new_len * (2 * H - 1) * H
        res1 = new_len * H

        # ffn
        rms2 = (4 * H + 2) * new_len
        gate_up = (4 * H - 2) * new_len * I
        silu = 5 * I * new_len
        down = (2 * I - 1) * new_len * H
        res2 = new_len * H

        return (
            rmsnorm + qkv + rope + attn + oproj + res1
            + rms2 + gate_up + silu + down + res2
        )

    def _select_block(self, total_len, use_kv_cache=False, new_len=1):
        total_len = int(total_len)
        new_len = int(new_len)

        if total_len <= 0 or new_len <= 0:
            return 0

        if use_kv_cache:
            return self._block(new_len=new_len, total_len=total_len)

        # No KV cache: recompute the full sequence.
        return self._block(new_len=total_len, total_len=total_len)

    # ------------------------------------------------------------
    # Trunk / heads: baseline only
    # ------------------------------------------------------------
    def trunk(self, total_len, use_kv_cache=False, new_len=1):
        """Shared trunk FLOPs. The last block is counted as an MTP head."""
        return (self.L - 1) * self._select_block(
            total_len=total_len,
            use_kv_cache=use_kv_cache,
            new_len=new_len,
        )

    def heads_base(self, total_len, eta, use_kv_cache=False):
        """Baseline head FLOPs: all eta heads use the same full input."""
        eta = int(eta)
        if eta <= 0:
            return 0

        return eta * self._select_block(
            total_len=total_len,
            use_kv_cache=use_kv_cache,
            new_len=eta,
        )

    # Backward-compatible alias. accepted is ignored for baseline accounting.
    def heads(self, m, eta, accepted=None, use_kv_cache=False):
        return self.heads_base(
            total_len=m,
            eta=eta,
            use_kv_cache=use_kv_cache,
        )

    # ------------------------------------------------------------
    # Unembedding / compare
    # ------------------------------------------------------------
    def unembedding(self, n_vectors):
        n_vectors = int(n_vectors)
        if n_vectors <= 0:
            return 0

        per = (4 * self.H + 2) + (2 * self.H - 1) * self.V
        return n_vectors * per

    def compare(self, eta):
        """Greedy verification compare. Head1 is fixed, so compare eta-1 slots."""
        eta = int(eta)
        if eta <= 1:
            return 0
        return (eta - 1) * (self.V - 1)

    # ------------------------------------------------------------
    # Base-only breakdown
    # ------------------------------------------------------------
    def breakdown_base(
        self,
        total_len,
        eta,
        do_verify=True,
        use_kv_cache=False,
        new_len=None,
    ):
        """FLOPs breakdown for the baseline method only."""
        eta = int(eta)
        if new_len is None:
            new_len = eta

        tr = self.trunk(
            total_len=total_len,
            use_kv_cache=use_kv_cache,
            new_len=new_len,
        )
        hd = self.heads_base(
            total_len=total_len,
            eta=eta,
            use_kv_cache=use_kv_cache,
        )

        if do_verify:
            un = self.unembedding(eta * eta)
            cp = self.compare(eta)
        else:
            # First predict-only draft generation: eta draft logits only.
            un = self.unembedding(eta)
            cp = 0

        return {
            "trunk": tr,
            "heads": hd,
            "unembedding": un,
            "compare": cp,
            "total": tr + hd + un + cp,
        }

    # Backward-compatible alias used by older state_machine code.
    def breakdown(self, m, eta, accepted=None, do_verify=True, use_kv_cache=False):
        return self.breakdown_base(
            total_len=m,
            eta=eta,
            do_verify=do_verify,
            use_kv_cache=use_kv_cache,
            new_len=eta,
        )
