"""MIT. tracker_v2 model: P3 (tracker_v1 ModalityFirst: shared 2-D encoder per frame, FiLM geometry conditioning, global
self-attention at strides 16 / 32, temporal attention over frames at strides 8 / 16 / 32, full-resolution U-Net decoder per
output frame) UNCHANGED except the input stem: one small stem per classical product group, concatenated, instead of one 3x3
conv squeezing all channels to 16. The building blocks are copied from tools/tracker_v1/models.py (that file imports the v1
data module, so it is not imported here).

Head channels: 0 mask logit | 1-2 size class logits (40-100 m, 100-200 m) | 3 centre logit | 4-5 velocity mean (m/s / 5) |
6-7 velocity log-variance | 8-9 heading (sin, cos). Channels 4-9 exist but are trained only when enabled.
forward(x [T, C_in, H, W], times [T], geom [16], out_idx) -> [len(out_idx), N_OUT, H, W] (fp32).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

GEOM_DIM = 16
N_OUT = 10
CH = [24, 32, 96, 192, 320, 448]          # strides 1, 2, 4, 8, 16, 32 (v1: 16 at stride 1)
NB = (0, 1, 2, 2, 2, 2)
STEM_W = 6                                # channels of each product-group stem


def gn(c):
    return nn.GroupNorm(min(8, c // 4) if c >= 8 else 1, c)


class ConvAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), gn(cout), nn.GELU())


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, 1, 1, bias=False); self.n1 = gn(c)
        self.c2 = nn.Conv2d(c, c, 3, 1, 1, bias=False); self.n2 = gn(c)

    def forward(self, x):
        y = F.gelu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.gelu(x + y)


class FiLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(GEOM_DIM, 64), nn.GELU(), nn.Linear(64, 2 * c))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, g):
        gb = self.mlp(g.to(x.dtype) if x.dtype != torch.float32 else g)
        ga, be = gb.chunk(2, -1)
        return x * (1 + ga.view(1, -1, 1, 1)) + be.view(1, -1, 1, 1)


class GlobalAttn(nn.Module):
    def __init__(self, c, heads=8):
        super().__init__()
        self.cpe = nn.Conv2d(c, c, 3, 1, 1, groups=c)
        self.n1 = nn.LayerNorm(c); self.qkv = nn.Linear(c, 3 * c); self.proj = nn.Linear(c, c)
        self.n2 = nn.LayerNorm(c); self.mlp = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.h = heads
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.mlp[-1].weight)

    def forward(self, x):
        x = x + self.cpe(x)
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)
        q, k, v = self.qkv(self.n1(t)).view(B, -1, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, -1, C)
        t = t + self.proj(a)
        t = t + self.mlp(self.n2(t))
        return t.transpose(1, 2).reshape(B, C, H, W)


class TemporalAttn(nn.Module):
    def __init__(self, c, heads=8):
        super().__init__()
        self.n1 = nn.LayerNorm(c); self.qkv = nn.Linear(c, 3 * c); self.proj = nn.Linear(c, c)
        self.n2 = nn.LayerNorm(c); self.mlp = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.temb = nn.Linear(32, c)
        self.h = heads
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.mlp[-1].weight)

    def forward(self, x, times):
        T, C, H, W = x.shape
        f = torch.exp(torch.arange(16, device=x.device) * (-math.log(100.0) / 16)) * 2 * math.pi / 2.0
        te = torch.cat([torch.sin(times[:, None] * f), torch.cos(times[:, None] * f)], 1)
        t = x.flatten(2).permute(2, 0, 1) + self.temb(te.to(x.dtype)).unsqueeze(0)
        step = H * W if torch.is_grad_enabled() else max(1, 2 ** 22 // max(1, T * C))
        outs = []
        for s0 in range(0, H * W, step):
            tc = t[s0:s0 + step]
            n = tc.shape[0]
            q, k, v = self.qkv(self.n1(tc)).view(n, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, T, C)
            tc = tc + self.proj(a)
            outs.append(tc + self.mlp(self.n2(tc)))
        t = outs[0] if len(outs) == 1 else torch.cat(outs, 0)
        return t.permute(1, 2, 0).reshape(T, C, H, W)


class Stage(nn.Module):
    def __init__(self, cin, cout, n, down=True, attn=False):
        super().__init__()
        self.down = ConvAct(cin, cout, 3, 2) if down else ConvAct(cin, cout, 3, 1)
        self.blocks = nn.Sequential(*[Res(cout) for _ in range(n)])
        self.attn = GlobalAttn(cout) if attn else None
        self.film = FiLM(cout)

    def forward(self, x, g):
        x = self.blocks(self.down(x))
        if self.attn is not None:
            x = self.attn(x)
        return self.film(x, g)


class Up(nn.Module):
    def __init__(self, cin, cskip, cout, res=True):
        super().__init__()
        self.fuse = ConvAct(cin + cskip, cout)
        self.res = Res(cout) if res else nn.Identity()

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.res(self.fuse(torch.cat([x, skip], 1)))


def ck(fn, *a):
    return checkpoint(fn, *a, use_reentrant=False) if torch.is_grad_enabled() else fn(*a)


class GroupStem(nn.Module):
    """one 3x3 ConvAct per product group at full resolution, concatenated (groups that are switched off are zeroed)"""

    def __init__(self, group_slices, width=STEM_W):
        super().__init__()
        self.slices = dict(group_slices)
        self.stems = nn.ModuleDict({g: ConvAct(b - a, width) for g, (a, b) in self.slices.items()})
        self.cout = width * len(self.slices)
        self.off = set()

    def forward(self, x):
        outs = []
        for g, (a, b) in self.slices.items():
            y = self.stems[g](x[:, a:b])
            outs.append(y * 0 if g in self.off else y)
        return torch.cat(outs, 1)


class P3Net(nn.Module):
    def __init__(self, group_slices, chunk=4, ch=CH, nb=NB, mask_prior=0.01, centre_prior=0.01):
        super().__init__()
        self.ch = list(ch)
        self.stem = GroupStem(group_slices)
        self.stages = nn.ModuleList([Stage(self.stem.cout if i == 0 else ch[i - 1], ch[i], nb[i], down=i > 0, attn=i in (4, 5))
                                     for i in range(len(ch))])
        self.tattn = nn.ModuleDict({str(i): TemporalAttn(self.ch[i]) for i in (3, 4, 5)})
        self.ups = nn.ModuleList([Up(ch[i + 1], ch[i], ch[i], res=i > 0) for i in range(len(ch) - 2, -1, -1)])
        self.head = nn.Sequential(ConvAct(ch[0], ch[0]), nn.Conv2d(ch[0], N_OUT, 1))
        self.chunk = chunk
        with torch.no_grad():
            self.head[-1].bias.zero_()
            self.head[-1].bias[0] = math.log(mask_prior / (1 - mask_prior))        # bias = prior foreground fraction
            self.head[-1].bias[3] = math.log(centre_prior / (1 - centre_prior))

    def encoder_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith('stem.') or n.startswith('stages.')]

    def forward(self, x_all, times, g, out_idx):
        T = x_all.shape[0]
        feats = [[] for _ in self.ch]
        keep = set(out_idx)
        for s0 in range(0, T, self.chunk):
            ids = list(range(s0, min(T, s0 + self.chunk)))
            x = ck(self.stem, x_all[ids])
            for si, st in enumerate(self.stages):
                x = ck(st, x, g)
                if si <= 2:
                    sel = [j for j, i in enumerate(ids) if i in keep]
                    feats[si].append(x[sel] if sel else None)
                else:
                    feats[si].append(x)
        hi = [torch.cat([f for f in feats[si] if f is not None], 0) for si in range(3)]
        lo = [torch.cat(feats[si], 0) for si in range(3, 6)]
        for j, si in enumerate((3, 4, 5)):
            lo[j] = ck(self.tattn[str(si)], lo[j], times)
        order = sorted(out_idx)
        pos = {i: order.index(i) for i in out_idx}
        outs = []
        for i in out_idx:
            fs = [h[pos[i]:pos[i] + 1] for h in hi] + [l[i:i + 1] for l in lo]
            y = fs[-1]
            for j, up in enumerate(self.ups):
                y = ck(up, y, fs[-2 - j])
            outs.append(ck(self.head, y).float())
        return torch.cat(outs, 0)


# ------------------------------------------------------------------------------------------------ P6D (4-direction axial attention)
# Copied from tools/tracker_v1/models_v2.py (MultiDirAttn, line_index), unchanged; that file imports the v1 data module.
_LINES = {}
DIRS = ('row', 'col', 'diag', 'anti')


def line_index(h, w, kind, device):
    """Exact (no interpolation) line layouts of an h x w grid for axial attention along one direction: 'row', 'col', 'diag'
    (c - r constant), 'anti' (c + r constant). Diagonals by the shear trick, padded, never wrapping around.
    Returns idx [L, n], valid [L, n] bool or None, inv [h*w]."""
    key = (h, w, kind, str(device))
    if key in _LINES:
        return _LINES[key]
    r = torch.arange(h); c = torch.arange(w)
    if kind == 'row':
        idx = (r[:, None] * w + c[None, :]); valid = None
    elif kind == 'col':
        idx = (r[None, :] * w + c[:, None]); valid = None
    else:
        L = h + w - 1
        j = torch.arange(L)[:, None]; rr = r[None, :].expand(L, h)
        cc = rr + (j - (h - 1)) if kind == 'diag' else j - rr
        valid = (cc >= 0) & (cc < w)
        idx = torch.where(valid, rr * w + cc.clamp(0, w - 1), torch.zeros_like(rr))
    inv = torch.empty(h * w, dtype=torch.long)
    pos = torch.arange(idx.numel())
    if valid is None:
        inv[idx.reshape(-1)] = pos
    else:
        inv[idx.reshape(-1)[valid.reshape(-1)]] = pos[valid.reshape(-1)]
    out = (idx.to(device), None if valid is None else valid.to(device), inv.to(device))
    _LINES[key] = out
    return out


def _dir_taps(kind, k=7):
    o = torch.arange(k) - k // 2
    z = torch.zeros_like(o)
    return {'row': (z, o), 'col': (o, z), 'diag': (o, o), 'anti': (o, -o)}[kind]


class MultiDirAttn(nn.Module):
    """P6D block: axial self-attention along rows, columns and both diagonals in parallel head groups on the north-up grid
    (8 heads, 2 per direction), optionally jointly over all T frames (space-time lines); conditional position encoding by a
    depthwise 7-tap conv along each direction; pre-norm, time embedding, MLP 2C, zero-initialised outputs."""

    def __init__(self, c, heads=8, time=True):
        super().__init__()
        assert heads % 4 == 0 and c % heads == 0
        self.c, self.h, self.time = c, heads, time
        self.cpe_w = nn.Parameter(torch.randn(c, 7) * (1 / 7) ** 0.5)
        self.cpe_b = nn.Parameter(torch.zeros(c))
        self.n1 = nn.LayerNorm(c); self.qkv = nn.Linear(c, 3 * c); self.proj = nn.Linear(c, c)
        self.n2 = nn.LayerNorm(c); self.mlp = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.temb = nn.Linear(32, c)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.proj.bias); nn.init.zeros_(self.mlp[-1].bias)

    def cpe(self, x):
        C = self.c; cg = C // 4
        w = torch.zeros(C, 1, 7, 7, device=x.device, dtype=x.dtype)
        for g, kind in enumerate(DIRS):
            dy, dx = _dir_taps(kind)
            w[g * cg:(g + 1) * cg, 0, dy + 3, dx + 3] = self.cpe_w[g * cg:(g + 1) * cg].to(x.dtype)
        return F.conv2d(x, w, self.cpe_b.to(x.dtype), padding=3, groups=C)

    def forward(self, x, times):
        T, C, h, w = x.shape
        H = self.h; dh = C // H; hg = H // 4
        x1 = x + self.cpe(x)
        t = x1.permute(0, 2, 3, 1)
        if self.time:
            f = torch.exp(torch.arange(16, device=x.device) * (-math.log(100.0) / 16)) * math.pi
            te = torch.cat([torch.sin(times[:, None] * f), torch.cos(times[:, None] * f)], 1)
            t = t + self.temb(te.to(x.dtype)).view(T, 1, 1, C)
        qkv = self.qkv(self.n1(t)).view(T, h * w, 3, H, dh)
        outs = []
        for g, kind in enumerate(DIRS):
            idx, valid, inv = line_index(h, w, kind, x.device)
            L, n = idx.shape
            sub = qkv[:, :, :, g * hg:(g + 1) * hg]
            s = sub[:, idx.reshape(-1)].view(T, L, n, 3, hg, dh)
            mask = None
            if self.time:
                s = s.permute(1, 0, 2, 3, 4, 5).reshape(L, T * n, 3, hg, dh)
                if valid is not None:
                    mask = valid[:, None, :].expand(L, T, n).reshape(L, 1, 1, T * n)
            else:
                s = s.reshape(T * L, n, 3, hg, dh)
                if valid is not None:
                    mask = valid[None].expand(T, L, n).reshape(T * L, 1, 1, n)
            q, k, v = s.permute(2, 0, 3, 1, 4).unbind(0)
            if mask is not None:
                mask = torch.zeros(mask.shape, device=x.device, dtype=q.dtype).masked_fill(~mask, float('-inf'))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            a = a.transpose(1, 2)
            if self.time:
                a = a.reshape(L, T, n, hg, dh).permute(1, 0, 2, 3, 4)
            a = a.reshape(T, L * n, hg, dh)[:, inv]
            outs.append(a)
        a = torch.cat(outs, 2).reshape(T, h, w, C)
        y = self.proj(a)
        y = y + self.mlp(self.n2(t + y))
        return x + y.permute(0, 3, 1, 2)


class P6Dv2(P3Net):
    """P6D on the tracker_v2 stem, encoder, decoder and heads: the global attention at strides 16 / 32 and the per-pixel
    temporal attention of P3 are replaced by 4-direction axial attention blocks, two per frame at stride 4 (decoded frames) and
    two space-time blocks at each of strides 8 / 16 / 32 (as tracker_v1 AxialMultiDir)."""

    def __init__(self, group_slices, **kw):
        super().__init__(group_slices, **kw)
        for st in self.stages:
            st.attn = None
        self.tattn = nn.ModuleDict()
        self.ax4 = nn.ModuleList([MultiDirAttn(self.ch[2], time=False), MultiDirAttn(self.ch[2], time=False)])
        self.row = nn.ModuleDict({str(i): nn.ModuleList([MultiDirAttn(self.ch[i]), MultiDirAttn(self.ch[i])]) for i in (3, 4, 5)})

    def forward(self, x_all, times, g, out_idx):
        T = x_all.shape[0]
        feats = [[] for _ in self.ch]
        keep = set(out_idx)
        for s0 in range(0, T, self.chunk):
            ids = list(range(s0, min(T, s0 + self.chunk)))
            x = ck(self.stem, x_all[ids])
            for si, st in enumerate(self.stages):
                x = ck(st, x, g)
                if si <= 2:
                    sel = [j for j, i in enumerate(ids) if i in keep]
                    feats[si].append(x[sel] if sel else None)
                else:
                    feats[si].append(x)
        hi = [torch.cat([f for f in feats[si] if f is not None], 0) for si in range(3)]
        lo = [torch.cat(feats[si], 0) for si in range(3, 6)]
        order = sorted(out_idx)
        t_out = times[order]
        for blk in self.ax4:
            hi[2] = ck(blk, hi[2], t_out)
        for j, si in enumerate((3, 4, 5)):
            for blk in self.row[str(si)]:
                lo[j] = ck(blk, lo[j], times)
        pos = {i: order.index(i) for i in out_idx}
        outs = []
        for i in out_idx:
            fs = [h[pos[i]:pos[i] + 1] for h in hi] + [l[i:i + 1] for l in lo]
            y = fs[-1]
            for j, up in enumerate(self.ups):
                y = ck(up, y, fs[-2 - j])
            outs.append(ck(self.head, y).float())
        return torch.cat(outs, 0)


_ARCH = ['P3']


def set_arch(name):
    """which network P3v2(...) builds: 'P3' (default) or 'P6D'. Loaders call this with the checkpoint's 'arch' entry."""
    assert name in ('P3', 'P6D'), name
    _ARCH[0] = name


def P3v2(group_slices, **kw):
    return (P6Dv2 if _ARCH[0] == 'P6D' else P3Net)(group_slices, **kw)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def load_compatible(model, state):
    """Load a checkpoint state into a model that may have MORE input groups than the checkpoint (extra product-group stems).
    Identical shapes are copied. A convolution whose input-channel count grew gets the old weights in its first channels and ZEROS
    for the new ones, so the model's output at the start equals the checkpoint's. Missing keys (new stems) keep their fresh
    initialisation. Returns (copied, widened, fresh)."""
    own = model.state_dict()
    copied, widened, fresh = 0, [], []
    with torch.no_grad():
        for k, v in own.items():
            if k not in state:
                fresh.append(k)
                continue
            w = state[k]
            if w.shape == v.shape:
                v.copy_(w)
                copied += 1
            elif v.ndim == 4 and w.ndim == 4 and v.shape[0] == w.shape[0] and v.shape[2:] == w.shape[2:] and v.shape[1] > w.shape[1]:
                v.zero_()
                v[:, :w.shape[1]].copy_(w)
                widened.append(k)
            else:
                raise RuntimeError('cannot load %s: checkpoint %s, model %s' % (k, tuple(w.shape), tuple(v.shape)))
    model.load_state_dict(own)
    return copied, widened, fresh
