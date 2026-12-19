"""tracker_v3 model architectures: P3v3 and HybridGeoV3 (and HybridGeoV3Large).

Key architectural fixes over tracker_v2:
 1. Stride-4 Temporal Attention (3 m resolution): small boats (18-38 m) are 6-12 px at stride 4 vs 1-3 px at stride 8,
    allowing multi-frame ATI/motion fusion BEFORE downsampling erases small hulls.
 2. Restored GlobalAttn at strides 16 & 32 in HybridGeoV3 (tracker_v2's P6Dv2 deleted GlobalAttn, hurting arbitrary-azimuth
    1-hop Doppler-displacement routing).
 3. Separated segmentation head (mask, centre) and regression head (offset, velocity, logvar, logL, logB, heading) so
    regression spikes never corrupt mask/centre probabilities.
 4. Wider GroupStem (width=8 per group) and deeper/wider stage widths tailored for RTX 5090 32 GB.

Output channels (N_OUT = 12):
  0     mask logit
  1     centre heat logit
  2..3  centre offset (de_m / 50, dn_m / 50) in ENU metres from pixel to ship centre
  4..5  ground velocity mean (ve / 5, vn / 5) in ENU m/s
  6..7  ground velocity log-variance (lv_e, lv_n) in (m/s / 5)^2 units
  8..9  hull dimensions (log(L / 100), log(B / 20))
 10..11 hull axis orientation (cos 2a, sin 2a) from heading unit vector (e, n)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

GEOM_DIM = 16
N_OUT = 12
STEM_W = 8


def gn(c: int) -> nn.GroupNorm:
    for g in (16, 8, 4, 2, 1):
        if c % g == 0 and c // g >= 4:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


class ConvAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1):
        super().__init__(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), gn(cout), nn.GELU())


def drop_path_fn(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    if p <= 0.0 or not training:
        return x
    keep = 1.0 - p
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep)
    return x * mask / keep


class Res(nn.Module):
    def __init__(self, c: int, drop_path: float = 0.0):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.n1 = gn(c)
        self.c2 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.n2 = gn(c)
        self.dp = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.gelu(x + drop_path_fn(y, self.dp, self.training))


class FiLM(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(GEOM_DIM, 64), nn.GELU(), nn.Linear(64, 2 * c))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        gb = self.mlp(g.to(x.dtype) if x.dtype != torch.float32 else g)
        ga, be = gb.chunk(2, -1)
        return x * (1.0 + ga.view(1, -1, 1, 1)) + be.view(1, -1, 1, 1)


class GlobalAttn(nn.Module):
    def __init__(self, c: int, heads: int = 8, drop_path: float = 0.0):
        super().__init__()
        self.cpe = nn.Conv2d(c, c, 3, 1, 1, groups=c)
        self.n1 = nn.LayerNorm(c)
        self.qkv = nn.Linear(c, 3 * c)
        self.proj = nn.Linear(c, c)
        self.n2 = nn.LayerNorm(c)
        self.mlp = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.h = heads
        self.dp = drop_path
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.cpe(x)
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)
        q, k, v = self.qkv(self.n1(t)).view(B, -1, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, -1, C)
        t = t + drop_path_fn(self.proj(a), self.dp, self.training)
        t = t + drop_path_fn(self.mlp(self.n2(t)), self.dp, self.training)
        return t.transpose(1, 2).reshape(B, C, H, W)


class TemporalAttn(nn.Module):
    """Per-pixel temporal self-attention across all T frames with continuous sinusoidal time embedding."""

    def __init__(self, c: int, heads: int = 8):
        super().__init__()
        while c % heads != 0 and heads > 1:
            heads //= 2
        self.n1 = nn.LayerNorm(c)
        self.qkv = nn.Linear(c, 3 * c)
        self.proj = nn.Linear(c, c)
        self.n2 = nn.LayerNorm(c)
        self.mlp = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.temb = nn.Linear(32, c)
        self.h = heads
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        T, C, H, W = x.shape
        # Relative time centred around the window midpoint (invariant to clip start time t0!)
        t_rel = times - times.mean()
        f = torch.exp(torch.arange(16, device=x.device, dtype=torch.float32) * (-math.log(100.0) / 16)) * math.pi
        te = torch.cat([torch.sin(t_rel[:, None] * f), torch.cos(t_rel[:, None] * f)], 1)
        t = x.flatten(2).permute(2, 0, 1) + self.temb(te.to(x.dtype)).unsqueeze(0)
        # Chunk over spatial pixels when H*W is large (e.g. stride 4: 160x160 = 25,600)
        step = max(1, 2 ** 20 // max(1, T * C))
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


class TemporalLocalMix(nn.Module):
    """Lightweight 3D depthwise-separable space-time residual block for stride 4 (tracks moving small boats across frames)."""

    def __init__(self, c: int):
        super().__init__()
        self.dw = nn.Conv3d(c, c, kernel_size=(3, 3, 3), padding=(1, 1, 1), groups=c, bias=False)
        self.n1 = gn(c)
        self.pw = nn.Conv3d(c, c, kernel_size=1, bias=True)
        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.pw.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [T, C, H, W] -> [1, C, T, H, W]
        y = x.transpose(0, 1).unsqueeze(0)
        y = self.dw(y)[0].transpose(0, 1)       # [T, C, H, W]
        y = F.gelu(self.n1(y))
        y = self.pw(y.transpose(0, 1).unsqueeze(0))[0].transpose(0, 1)
        return x + y


_LINES = {}
DIRS = ('row', 'col', 'diag', 'anti')


def line_index(h: int, w: int, kind: str, device):
    key = (h, w, kind, str(device))
    if key in _LINES:
        return _LINES[key]
    r = torch.arange(h)
    c = torch.arange(w)
    if kind == 'row':
        idx = r[:, None] * w + c[None, :]
        valid = None
    elif kind == 'col':
        idx = r[None, :] * w + c[:, None]
        valid = None
    else:
        L = h + w - 1
        j = torch.arange(L)[:, None]
        rr = r[None, :].expand(L, h)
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


def _dir_taps(kind: str, k: int = 7):
    o = torch.arange(k) - k // 2
    z = torch.zeros_like(o)
    return {'row': (z, o), 'col': (o, z), 'diag': (o, o), 'anti': (o, -o)}[kind]


class MultiDirAttn(nn.Module):
    """4-direction axial space-time attention (row, col, diag, anti) with centred relative time embedding."""

    def __init__(self, c: int, heads: int = 8, time: bool = True, drop_path: float = 0.0):
        super().__init__()
        assert heads % 4 == 0 and c % heads == 0
        self.c, self.h, self.time, self.dp = c, heads, time, drop_path
        self.cpe_w = nn.Parameter(torch.randn(c, 7) * (1 / 7) ** 0.5)
        self.cpe_b = nn.Parameter(torch.zeros(c))
        self.n1 = nn.LayerNorm(c)
        self.qkv = nn.Linear(c, 3 * c)
        self.proj = nn.Linear(c, c)
        self.n2 = nn.LayerNorm(c)
        self.mlp = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.temb = nn.Linear(32, c) if time else None
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def cpe(self, x: torch.Tensor) -> torch.Tensor:
        C = self.c
        cg = C // 4
        w = torch.zeros(C, 1, 7, 7, device=x.device, dtype=x.dtype)
        for g, kind in enumerate(DIRS):
            dy, dx = _dir_taps(kind)
            w[g * cg:(g + 1) * cg, 0, dy + 3, dx + 3] = self.cpe_w[g * cg:(g + 1) * cg].to(x.dtype)
        return F.conv2d(x, w, self.cpe_b.to(x.dtype), padding=3, groups=C)

    def forward(self, x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        T, C, h, w = x.shape
        H = self.h
        dh = C // H
        hg = H // 4
        x1 = x + self.cpe(x)
        t = x1.permute(0, 2, 3, 1)
        if self.time:
            t_rel = times - times.mean()
            f = torch.exp(torch.arange(16, device=x.device, dtype=torch.float32) * (-math.log(100.0) / 16)) * math.pi
            te = torch.cat([torch.sin(t_rel[:, None] * f), torch.cos(t_rel[:, None] * f)], 1)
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
        return x + drop_path_fn(y.permute(0, 3, 1, 2), self.dp, self.training)


class Stage(nn.Module):
    def __init__(self, cin: int, cout: int, n: int, down: bool = True, attn: bool = False, drop_path: float = 0.0):
        super().__init__()
        self.down = ConvAct(cin, cout, 3, 2) if down else ConvAct(cin, cout, 3, 1)
        self.blocks = nn.Sequential(*[Res(cout, drop_path=drop_path) for _ in range(n)])
        self.attn = GlobalAttn(cout, drop_path=drop_path) if attn else None
        self.film = FiLM(cout)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.down(x))
        if self.attn is not None:
            x = self.attn(x)
        return self.film(x, g)


class Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int, res: bool = True):
        super().__init__()
        self.fuse = ConvAct(cin + cskip, cout)
        self.res = Res(cout) if res else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.res(self.fuse(torch.cat([x, skip], 1)))


def ck(fn, *a):
    return checkpoint(fn, *a, use_reentrant=False) if torch.is_grad_enabled() else fn(*a)


class GroupStem(nn.Module):
    """One 3x3 ConvAct per product group at full resolution, concatenated, with optional stochastic group dropout."""

    def __init__(self, group_slices: dict, width: int = STEM_W, group_drop: float = 0.0):
        super().__init__()
        self.slices = dict(group_slices)
        self.stems = nn.ModuleDict({g: ConvAct(b - a, width) for g, (a, b) in self.slices.items()})
        self.cout = width * len(self.slices)
        self.off = set()
        self.group_drop = group_drop

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        drop_set = set()
        if self.training and self.group_drop > 0.0:
            aux = [g for g in self.slices if g not in ('mag', 'geom')]
            for g in aux:
                if torch.rand((), device=x.device).item() < self.group_drop:
                    drop_set.add(g)
            # Never drop all 3 reloc groups simultaneously
            relocs = [g for g in aux if g.startswith('reloc')]
            if relocs and all(g in drop_set for g in relocs):
                drop_set.discard(relocs[0])
        for g, (a, b) in self.slices.items():
            y = self.stems[g](x[:, a:b])
            outs.append(y * 0 if (g in self.off or g in drop_set) else y)
        return torch.cat(outs, 1)


class DualHead(nn.Module):
    """Decoupled segmentation (mask + centre) and regression (offset, vel, vel_logvar, geo) heads."""

    def __init__(self, c: int, mask_prior: float = 0.01, centre_prior: float = 0.02):
        super().__init__()
        self.seg = nn.Sequential(ConvAct(c, c), nn.Conv2d(c, 2, 1))
        self.reg = nn.Sequential(ConvAct(c, c), nn.Conv2d(c, N_OUT - 2, 1))
        with torch.no_grad():
            self.seg[-1].bias.zero_()
            self.seg[-1].bias[0] = math.log(mask_prior / (1.0 - mask_prior))
            self.seg[-1].bias[1] = math.log(centre_prior / (1.0 - centre_prior))
            self.reg[-1].bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.seg(x), self.reg(x)], 1)


class P3v3(nn.Module):
    """Upgraded P3: Stride-4 3D space-time conv + TemporalAttn at strides 4/8/16/32, GlobalAttn at strides 16/32, DualHead."""

    def __init__(self, group_slices: dict, chunk: int = 5, ch=(32, 48, 112, 224, 352, 448), nb=(1, 1, 2, 2, 2, 2)):
        super().__init__()
        self.ch = list(ch)
        self.chunk = chunk
        self.stem = GroupStem(group_slices, width=STEM_W)
        self.stages = nn.ModuleList([
            Stage(self.stem.cout if i == 0 else self.ch[i - 1], self.ch[i], nb[i], down=i > 0, attn=i in (4, 5))
            for i in range(len(self.ch))
        ])
        self.tmix4 = TemporalLocalMix(self.ch[2])
        self.tattn = nn.ModuleDict({str(i): TemporalAttn(self.ch[i]) for i in (2, 3, 4, 5)})
        self.ups = nn.ModuleList([Up(self.ch[i + 1], self.ch[i], self.ch[i], res=i > 0) for i in range(len(self.ch) - 2, -1, -1)])
        self.head = DualHead(self.ch[0])

    def encoder_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith('stem.') or n.startswith('stages.')]

    def forward(self, x_all: torch.Tensor, times: torch.Tensor, g: torch.Tensor, out_idx: list[int]) -> torch.Tensor:
        T = x_all.shape[0]
        feats = [[] for _ in self.ch]
        keep = set(out_idx)
        for s0 in range(0, T, self.chunk):
            ids = list(range(s0, min(T, s0 + self.chunk)))
            x = ck(self.stem, x_all[ids])
            for si, st in enumerate(self.stages):
                x = ck(st, x, g)
                if si <= 1:
                    sel = [j for j, i in enumerate(ids) if i in keep]
                    feats[si].append(x[sel] if sel else None)
                else:
                    feats[si].append(x)
        hi = [torch.cat([f for f in feats[si] if f is not None], 0) for si in range(2)]
        lo = [torch.cat(feats[si], 0) for si in range(2, 6)]   # strides 4, 8, 16, 32 across ALL T frames!
        lo[0] = ck(self.tmix4, lo[0])
        for j, si in enumerate((2, 3, 4, 5)):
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


class VelHead8(nn.Module):
    """Dedicated stride-8 temporal velocity head attached directly to MultiDirAttn(time=True) features.
    Predicts (ve/5, vn/5, lve, lvn) from pure space-time motion features (never diluted by single-frame stride-1 skips)."""

    def __init__(self, c: int, hidden: int = 96):
        super().__init__()
        self.net = nn.Sequential(ConvAct(c, hidden), Res(hidden), nn.Conv2d(hidden, 4, 1))
        with torch.no_grad():
            self.net[-1].bias.zero_()

    def forward(self, f8: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        v8 = self.net(f8)
        return F.interpolate(v8, size=out_hw, mode='bilinear', align_corners=False)


class HybridGeoV3(nn.Module):
    """Restored GlobalAttn (strides 16/32) + 4-direction axial space-time attention (strides 8/16/32) + Stride-4 3D+Temporal."""

    def __init__(self, group_slices: dict, chunk: int = 5, ch=(32, 48, 112, 224, 352, 448), nb=(1, 1, 2, 2, 2, 2),
                 n_ax: int = 2, drop_path: float = 0.0, group_drop: float = 0.0, vel_head8: bool = False):
        super().__init__()
        self.ch = list(ch)
        self.chunk = chunk
        self.stem = GroupStem(group_slices, width=STEM_W, group_drop=group_drop)
        # KEEP GlobalAttn at strides 16 and 32 (unlike broken tracker_v2 P6Dv2!)
        self.stages = nn.ModuleList([
            Stage(self.stem.cout if i == 0 else self.ch[i - 1], self.ch[i], nb[i], down=i > 0, attn=i in (4, 5),
                  drop_path=drop_path * (i / max(1, len(self.ch) - 1)))
            for i in range(len(self.ch))
        ])
        self.tmix4 = TemporalLocalMix(self.ch[2])
        self.tattn4 = TemporalAttn(self.ch[2])
        self.ax4 = MultiDirAttn(self.ch[2], heads=8, time=False, drop_path=drop_path * 0.5)
        self.ax = nn.ModuleDict({
            str(i): nn.ModuleList([MultiDirAttn(self.ch[i], heads=8, time=True, drop_path=drop_path) for _ in range(n_ax)])
            for i in (3, 4, 5)
        })
        self.ups = nn.ModuleList([Up(self.ch[i + 1], self.ch[i], self.ch[i], res=i > 0) for i in range(len(self.ch) - 2, -1, -1)])
        self.head = DualHead(self.ch[0])
        self.vel8 = VelHead8(self.ch[3]) if vel_head8 else None

    def encoder_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith('stem.') or n.startswith('stages.')]

    def forward(self, x_all: torch.Tensor, times: torch.Tensor, g: torch.Tensor, out_idx: list[int]) -> torch.Tensor:
        T = x_all.shape[0]
        feats = [[] for _ in self.ch]
        keep = set(out_idx)
        for s0 in range(0, T, self.chunk):
            ids = list(range(s0, min(T, s0 + self.chunk)))
            x = ck(self.stem, x_all[ids])
            for si, st in enumerate(self.stages):
                x = ck(st, x, g)
                if si <= 1:
                    sel = [j for j, i in enumerate(ids) if i in keep]
                    feats[si].append(x[sel] if sel else None)
                else:
                    feats[si].append(x)
        hi = [torch.cat([f for f in feats[si] if f is not None], 0) for si in range(2)]
        lo = [torch.cat(feats[si], 0) for si in range(2, 6)]
        # Stride 4: 3D local space-time + per-pixel temporal attn across ALL T frames, then 4-dir spatial axial on output frames
        lo[0] = ck(self.tmix4, lo[0])
        lo[0] = ck(self.tattn4, lo[0], times)
        order = sorted(out_idx)
        s4_out = ck(self.ax4, lo[0][order], times[order])
        # Strides 8, 16, 32: 4-direction space-time axial attention
        for j, si in enumerate((3, 4, 5), start=1):
            for blk in self.ax[str(si)]:
                lo[j] = ck(blk, lo[j], times)
        pos = {i: order.index(i) for i in out_idx}
        outs = []
        out_hw = (x_all.shape[-2], x_all.shape[-1])
        for i in out_idx:
            fs = [h[pos[i]:pos[i] + 1] for h in hi] + [s4_out[pos[i]:pos[i] + 1]] + [l[i:i + 1] for l in lo[1:]]
            y = fs[-1]
            for j, up in enumerate(self.ups):
                y = ck(up, y, fs[-2 - j])
            o_i = ck(self.head, y).float()
            if self.vel8 is not None:
                v_i = ck(self.vel8, lo[1][i:i + 1], out_hw).float()
                o_i = torch.cat([o_i[:, :4], v_i, o_i[:, 8:]], 1)
            outs.append(o_i)
        return torch.cat(outs, 0)


def build_model(arch: str, group_slices: dict, chunk: int = 5, drop_path: float = 0.0, group_drop: float = 0.0) -> nn.Module:
    if arch == 'P3v3':
        return P3v3(group_slices, chunk=chunk)
    if arch == 'HybridGeoV3':
        return HybridGeoV3(group_slices, chunk=chunk, drop_path=drop_path, group_drop=group_drop)
    if arch == 'HybridGeoV3Vel':
        return HybridGeoV3(group_slices, chunk=chunk, drop_path=drop_path, group_drop=group_drop, vel_head8=True)
    if arch == 'HybridGeoV3L':
        return HybridGeoV3(group_slices, chunk=chunk, ch=(32, 64, 128, 256, 416, 512), nb=(1, 2, 2, 2, 2, 2), n_ax=2,
                           drop_path=drop_path, group_drop=group_drop)
    if arch == 'HybridGeoV3LVel':
        return HybridGeoV3(group_slices, chunk=chunk, ch=(32, 64, 128, 256, 416, 512), nb=(1, 2, 2, 2, 2, 2), n_ax=2,
                           drop_path=drop_path, group_drop=group_drop, vel_head8=True)
    raise ValueError(f'Unknown arch: {arch}')


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
