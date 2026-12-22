"""Reference vision tower (checkpoint's own modeling_radio + projector, fp32) as a reusable embedder with an
on-disk cache keyed by image content + resize. Parity vs the engine tower: see vision_parity.py."""
import hashlib, os
from pathlib import Path

import numpy as np
import torch

from common import CUA
from vision_parity import load_reference

CACHE = CUA / "out/emb_cache"


class RefVision:
    def __init__(self, device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        vm, proj, cfg = load_reference()
        self.vm, self.proj = vm.to(self.device), proj.to(self.device)
        self.mean = torch.tensor(cfg.norm_mean).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor(cfg.norm_std).view(1, 3, 1, 1).to(self.device)
        CACHE.mkdir(parents=True, exist_ok=True)

    def key(self, pix):
        return hashlib.sha1(pix.tobytes()).hexdigest()[:16] + f"_{pix.shape[1]}x{pix.shape[2]}_{self.device}"

    def embed(self, pix) -> Path:
        """pix [3,H,W] in [0,1] -> path of f32 [rows, 4096] (cached)."""
        p = CACHE / (self.key(pix) + ".f32")
        if p.exists(): return p
        with torch.no_grad():
            pv = (torch.from_numpy(np.ascontiguousarray(pix))[None].to(self.device) - self.mean) / self.std
            e = self.proj(pv, self.vm)[0].float().cpu().numpy()
        if self.device == "mps": torch.mps.empty_cache()
        e.astype(np.float32).tofile(p)
        return p
