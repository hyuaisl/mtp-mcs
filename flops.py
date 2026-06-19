"""
FLOPs counter for one MTP forward pass.

한 forward pass를 4가지로 분해:
  - trunk       : shared trunk (L layers × transformer block)
  - heads       : η개 MTP head (각각 transformer block)
  - unembedding : η × η latent vectors → vocab logits
  - compare     : η개 greedy compare (verification)
"""

import json
from dataclasses import dataclass


@dataclass
class ModelConfig:
    name: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    kv_head_size: int
    layers: int

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def approx_params(self):
        H, I, V, L = self.hidden_size, self.intermediate_size, self.vocab_size, self.layers
        return L * (4 * H * H + 3 * H * I) + V * H


class FlopsCounter:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.V = cfg.vocab_size
        self.H = cfg.hidden_size
        self.I = cfg.intermediate_size
        self.KV = cfg.kv_head_size
        self.L = cfg.layers

    # --- transformer block (길이 n 시퀀스 처리) ---
    def _block(self, n):
        H, I, KV, V = self.H, self.I, self.KV, self.V
        # attention
        rmsnorm = (4 * H + 2) * n
        qkv = n * (H + 2 * KV) * (2 * H - 1)
        rope = 3 * (H + KV) * n
        attn = (4 * H + 5) * n * n - (2 + H) * n
        oproj = n * (2 * H - 1) * H
        res1 = n * H
        # ffn
        rms2 = (4 * H + 2) * n
        gate_up = (4 * H - 2) * n * I
        silu = 5 * I * n
        down = (2 * I - 1) * n * H
        res2 = n * H
        return (rmsnorm + qkv + rope + attn + oproj + res1
                + rms2 + gate_up + silu + down + res2)

    # --- 공개 API ---
    def trunk(self, m):
        return (self.L-1) * self._block(m)

    def heads(self, m, eta, accepted):
        return self._block(m) + (eta-1) * self._block(m-eta+accepted)

    def unembedding(self, n_vectors):
        # n_vectors개의 latent 각각 rmsnorm + unembed + softmax
        per = (4 * self.H + 2) + (2 * self.H - 1) * self.V
        return n_vectors * per

    def compare(self, eta):
        # η개의 argmax over vocab
        return eta * (self.V - 1)

    def breakdown(self, m, eta, accepted, do_verify):
        """
        한 step의 FLOPs breakdown.
            - step 1 (do_verify=False): η개 head latent → unembedding (draft 생성)
            - step 2+ (do_verify=True): η² 개 latent → unembedding, η번 compare
        """
        tr = self.trunk(m)
        hd = self.heads(m, eta, accepted)
        if do_verify:
            un = self.unembedding(2*eta-1)   # η개 head × η개 draft position
            cp = self.compare(eta)
        else:
            un = self.unembedding(eta)         # draft 생성용 η개 latent만
            cp = 0
        return {
            "trunk": tr, "heads": hd,
            "unembedding": un, "compare": cp,
            "total": tr + hd + un + cp,
        }
