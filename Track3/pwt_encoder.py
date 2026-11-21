"""PhysioWave-T EEG encoder on Muse windows (experiment; not in any solver).

Chen et al. 2026, "PhysioWave-T: Token-Efficient Wavelet Foundation Models
for Biosignals", arXiv 2611.08969. Code MIT (github.com/ForeverBlue816/
PhysioWave, commit f201ab1), weights Apache-2.0 (huggingface.co/
ForeverBlue/EEG, pretrain_eeg_c1_moe_best.pth). Pretrained on TUEG, HBN,
FACED, TDBRAIN, M3CV, PhysioNet MI and HGD (no sleep, no headband data).

Expected under tracks/sleep_onset/data/external/physiowave/ (git-ignored):
code/ (the repo), hf/ (the checkpoint), pylib/ (PyWavelets, used only to
initialise the filters before the checkpoint overwrites them).

Transfer: TP9, AF7, AF8 and TP10 are named slots of the pretraining route
E64_256 (64 electrodes, 256 Hz, 0.5-s patches); the other 60 slots are zero
and masked, as in pretraining on corpora that do not fill the route. So the
route's wavelet frontend and 256-Hz patcher load too, not only the
transformer. The checkpoint is read with torch.load(weights_only=True) (the
repo's own loader unpickles arbitrary objects).

Input convention (their preprocess.py: uV -> linear detrend -> 0.5 Hz
high-pass -> resample -> per-window z-score per channel, clip +/-20), done
here inside each 5-s window: detrend, FFT high-pass (bins < 0.5 Hz), FFT
resampling 128 -> 256 Hz (640 -> 1280 samples = 10 patches), z-score, clip.
Per window and stateless, so causal.
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn

EXT = os.environ.get("PHYSIOWAVE_DIR",
                     "tracks/sleep_onset/data/external/physiowave")
CKPT = os.path.join(EXT, "hf", "pretrain_eeg_c1_moe_best.pth")
CH = ["TP9", "AF7", "AF8", "TP10"]
ROUTE = "E64_256"
TRANSFER = ("channel_encoder.", "channel_to_token.", "channel_token_gate",
            "shared_transformer.")
REMAP = {f"wavelet_frontends.{ROUTE}.": "wavelet_frontend.",
         "patch_embed_by_rate.256.": "patch_embed."}


def _import():
    for p in (os.path.join(EXT, "pylib"), os.path.join(EXT, "code")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from physiowave.eeg_c1.downstream import EEGC1Downstream
    from channel_embedding import channel_ids_for, vocab_payload
    return EEGC1Downstream, channel_ids_for, vocab_payload


def build(pretrained=True, dropout=0.0):
    """The downstream model with the pretraining config (config_resolved.yaml:
    512-d, 8 blocks, 8 heads, RMSNorm, SwiGLU, qk-norm, RoPE over the whole
    head, i.e. rope_dim=None: the downstream class defaults to 2)."""
    D, _, payload = _import()
    m = D(in_channels=4, window_samples=1280, sampling_rate=256,
          patch_samples=128, num_classes=1, channel_names=CH, route_id=ROUTE,
          embed_dim=512, depth=8, num_heads=8, mlp_ratio=4.0, dropout=dropout,
          norm="rmsnorm", ffn="swiglu", qk_norm=True, rope_dim=None,
          max_level=3, wave_kernel_size=16,
          wavelet_names=("sym4", "sym5", "db6", "sym8", "db8"),
          wave_init_mode="pad", use_separate_channel=True, fold_synthesis=3,
          fold_gamma=0.1, channel_encoding="id", channel_embed_dim=64)
    # The checkpoint's channel encoder was trained with a LayerNorm (it has
    # norm.bias); the released ChannelEncoder now defaults to RMSNorm, and
    # the repo's loader would skip the bias without a word.
    m.channel_encoder.norm = nn.LayerNorm(64)
    if pretrained:
        ck = torch.load(CKPT, map_location="cpu", weights_only=True)
        assert ck["channel_vocab_sha256"] == payload()["channel_vocab_sha256"]
        own = m.state_dict()
        new = {}
        for k, v in ck["model"].items():
            k2 = next((b + k[len(a):] for a, b in REMAP.items()
                       if k.startswith(a)), k if k.startswith(TRANSFER) else None)
            if k2 is None:
                continue
            assert k2 in own and own[k2].shape == v.shape, (k, k2)
            new[k2] = v
        left = [k for k in own if k not in new]
        assert all(k.startswith("head") for k in left), left[:8]
        own.update(new)
        m.load_state_dict(own)
    return m


class PwtFeatures(nn.Module):
    """(N, 4, 640) raw uV [TP9, AF7, AF8, TP10] -> (N, 4, 512): the encoder's
    tokens of each Muse channel, averaged over the 10 patches; and (N, 4)
    log amplitude (removed by the z-score)."""

    def __init__(self, pretrained=True, dropout=0.0):
        super().__init__()
        self.m = build(pretrained, dropout)
        _, ids_for, _ = _import()
        ids, _ = ids_for(CH)
        self.register_buffer("ids", torch.as_tensor(ids, dtype=torch.long),
                             persistent=False)
        si = self.m.slot_index                       # route slot -> our channel
        self.slots = [int((si == j).nonzero()[0, 0]) for j in range(4)]
        n = 640
        t = torch.linspace(-1.0, 1.0, n)
        self.register_buffer("t", t, persistent=False)

    def prep(self, x):
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        x = x - x.mean(-1, keepdim=True)
        x = x - self.t * ((x * self.t).sum(-1, keepdim=True)
                          / (self.t ** 2).sum())
        amp = torch.log1p(x.std(-1, unbiased=False))
        X = torch.fft.rfft(x)                         # 0.2 Hz bins
        X[..., :3] = 0                                # < 0.5 Hz
        Xp = X.new_zeros(*X.shape[:-1], 641)
        Xp[..., :321] = X
        y = torch.fft.irfft(Xp, n=1280) * 2.0
        sd = y.std(-1, keepdim=True, unbiased=False)
        y = (y / sd.clamp_min(1e-6)).clamp(-20.0, 20.0)
        return y, amp

    def forward(self, x):
        y, amp = self.prep(x)
        meta = {"channel_ids": self.ids,
                "valid_channel_mask": torch.ones(4, dtype=torch.bool,
                                                 device=x.device)}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            tok = self.m.encode(y, meta)              # (N, 64 * 10, 512)
        tok = tok.float().view(len(x), 64, 10, -1)[:, self.slots]
        return tok.mean(2), amp


def embed(device="cuda", batch=96):
    raw = np.load("tracks/sleep_onset/data/full_raw.npz")["X"]
    f = PwtFeatures().to(device).eval()
    out = np.zeros((len(raw), 4, 512), np.float16)
    with torch.inference_mode():
        for a in range(0, len(raw), batch):
            e, _ = f(torch.from_numpy(raw[a:a + batch]).to(device))
            out[a:a + len(e)] = e.cpu().numpy()
            if (a // batch) % 100 == 0:
                print(a, len(raw), flush=True)
    np.save("tracks/sleep_onset/data/fm_pwt.npy", out)
    print("wrote fm_pwt.npy", out.shape)


def tokens(device="cuda", batch=96):
    """Frozen tokens of the four Muse channels, (windows, 40, 513) float16,
    channel-major (TP9 patches 0-9, AF7, AF8, TP10), the last feature being
    the channel's log1p(sd) / 5 -> tok_pwt.npy, for validate_cnn.py
    --raw tracks/sleep_onset/data/tok_pwt.npy --enc tok."""
    raw = np.load("tracks/sleep_onset/data/full_raw.npz")["X"]
    f = PwtFeatures().to(device).eval()
    out = np.lib.format.open_memmap("tracks/sleep_onset/data/tok_pwt.npy",
                                    mode="w+", dtype=np.float16,
                                    shape=(len(raw), 40, 513))
    with torch.inference_mode():
        for a in range(0, len(raw), batch):
            x = torch.from_numpy(raw[a:a + batch]).to(device)
            y, amp = f.prep(x)
            meta = {"channel_ids": f.ids,
                    "valid_channel_mask": torch.ones(4, dtype=torch.bool,
                                                     device=device)}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tok = f.m.encode(y, meta)
            tok = tok.float().view(len(x), 64, 10, -1)[:, f.slots]
            a5 = (amp / 5.0)[:, :, None, None].expand(-1, -1, 10, 1)
            out[a:a + len(x)] = torch.cat([tok, a5], -1).reshape(
                len(x), 40, 513).cpu().numpy()
            if (a // batch) % 100 == 0:
                print(a, len(raw), flush=True)
    out.flush()
    print("wrote tok_pwt.npy", out.shape)


if __name__ == "__main__":
    tokens() if "--tokens" in sys.argv else embed()
