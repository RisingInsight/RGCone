# Derived and modified from PBFM Darcy unet3d.py (Apache-2.0).
# XYZ spatial kernels/sampling/attention and acoustic conditioning replace video/Darcy branches.
# See docs/PBFM-LICENSE and docs/methods.md for provenance.
import math
from functools import partial
import torch
from torch import nn, einsum
from einops import rearrange


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1, 1))

    def forward(self, x):
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) / (var + self.eps).sqrt() * self.gamma


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = LayerNorm(dim)

    def forward(self, x, **kwargs):
        x = self.norm(x)
        return self.fn(x, **kwargs)


class Block(nn.Module):
    def __init__(self, dim, dim_out, padding_mode="zeros", groups=8):
        super().__init__()
        if padding_mode == "zeros":
            self.proj = nn.Conv3d(
                dim, dim_out, (3, 3, 3), padding=(1, 1, 1), padding_mode=padding_mode
            )
        else:
            raise ValueError("Unknown padding mode: {}".format(padding_mode))
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        return self.act(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, padding_mode="zeros", groups=8):
        super().__init__()
        self.mlp = (
            nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, dim_out * 2))
            if exists(time_emb_dim)
            else None
        )

        self.block1 = Block(dim, dim_out, padding_mode=padding_mode, groups=groups)
        self.block2 = Block(dim_out, dim_out, padding_mode=padding_mode, groups=groups)
        self.res_conv = nn.Conv3d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):

        scale_shift = None
        if exists(self.mlp):
            assert exists(time_emb), "time emb must be passed in"
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, "b c -> b c 1 1 1")
            scale_shift = time_emb.chunk(2, dim=1)

        h = self.block1(x, scale_shift=scale_shift)

        h = self.block2(h)
        return h + self.res_conv(x)


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        heads=4,
        dim_head=32,
        rotary_emb=None,
        cond_dim=64,
    ):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads

        self.rotary_emb = rotary_emb
        self.to_qkv = nn.Linear(dim, hidden_dim * 3, bias=False)

        self.to_out = nn.Linear(hidden_dim, dim, bias=False)

    def forward(
        self,
        x,
        pos_bias=None,
    ):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        # split out heads
        q, k, v = map(lambda t: rearrange(t, "... n (h d) -> ... h n d", h=self.heads), qkv)
        if exists(self.rotary_emb):
            k = self.rotary_emb.rotate_queries_or_keys(k)
        # scale
        q = q * self.scale
        # rotate positions into queries and keys for time attention
        if exists(self.rotary_emb):
            q = self.rotary_emb.rotate_queries_or_keys(q)
        # similarity
        sim = einsum("... h i d, ... h j d -> ... h i j", q, k)
        # relative positional bias
        if exists(pos_bias):
            sim = sim + pos_bias
        # numerical stability
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)
        # aggregate values
        out = einsum("... h i j, ... h j d -> ... h i d", attn, v)
        out = rearrange(out, "... h n d -> ... n (h d)")
        return self.to_out(out)


def Downsample(dim):
    return nn.Conv3d(dim, dim, (4, 4, 4), (2, 2, 2), (1, 1, 1))


def Upsample(dim):
    return nn.ConvTranspose3d(dim, dim, (4, 4, 4), (2, 2, 2), (1, 1, 1))


class SpatialLinearAttention(nn.Module):
    # Same linear attention contractions/normalization as upstream, over all ZYX voxels.
    def __init__(self, dim, heads=2, dim_head=16):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        self.to_qkv = nn.Conv3d(dim, heads * dim_head * 3, 1, bias=False)
        self.to_out = nn.Conv3d(heads * dim_head, dim, 1)

    def forward(self, x):
        b, c, z, y, w = x.shape
        q, k, v = [
            rearrange(t, "b (h c) z y x -> b h c (z y x)", h=self.heads)
            for t in self.to_qkv(x).chunk(3, dim=1)
        ]
        q = q.softmax(dim=-2) * self.scale
        k = k.softmax(dim=-1)
        v = v / (z * y * w)
        context = torch.einsum("b h d n,b h e n->b h d e", k, v)
        out = torch.einsum("b h d e,b h d n->b h e n", context, q)
        return self.to_out(rearrange(out, "b h c (z y x)->b (h c) z y x", z=z, y=y, x=w))


class VolumeAttention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.attention = Attention(dim, heads=heads, dim_head=dim_head)

    def forward(self, x):
        b, c, z, y, w = x.shape
        out = self.attention(rearrange(x, "b c z y x->b (z y x) c"))
        return rearrange(out, "b (z y x) c->b c z y x", z=z, y=y, x=w)


class Unet3D(nn.Module):
    # The original two-Resnet down/up + skip + bottleneck layout, with XYZ operators.
    def __init__(self, dim, dim_mults, heads, dim_head, *, state_channels=2, static_channels=6):
        super().__init__()
        time_dim = dim * 4
        self.init_conv = nn.Conv3d(state_channels, dim, 7, padding=3)
        self.static_stem = nn.Conv3d(static_channels, dim, 3, padding=1)
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        dims = [dim, *[dim * m for m in dim_mults]]
        in_out = list(zip(dims[:-1], dims[1:]))
        num = len(in_out)
        block = partial(ResnetBlock, groups=4, time_emb_dim=time_dim)
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        for i, (dim_in, dim_out) in enumerate(in_out):
            self.downs.append(
                nn.ModuleList(
                    [
                        block(dim_in, dim_out),
                        block(dim_out, dim_out),
                        Residual(
                            PreNorm(dim_out, SpatialLinearAttention(dim_out, heads, dim_head))
                        ),
                        Downsample(dim_out) if i < num - 1 else nn.Identity(),
                    ]
                )
            )
        mid = dims[-1]
        self.mid_block1 = block(mid, mid)
        self.mid_spatial_attn = Residual(PreNorm(mid, VolumeAttention(mid, heads, dim_head)))
        self.mid_block2 = block(mid, mid)
        for i, (dim_in, dim_out) in enumerate(reversed(in_out)):
            self.ups.append(
                nn.ModuleList(
                    [
                        block(dim_out * 2, dim_in),
                        block(dim_in, dim_in),
                        Residual(PreNorm(dim_in, SpatialLinearAttention(dim_in, heads, dim_head))),
                        Upsample(dim_in) if i < num - 1 else nn.Identity(),
                    ]
                )
            )
        self.final_conv = nn.Sequential(
            ResnetBlock(dim * 2, dim, groups=4), nn.Conv3d(dim, state_channels, 1)
        )

    def forward(self, x, time, spatial, context, *, static_bias=None):
        x = self.init_conv(x) + self.static_stem(spatial)
        if static_bias is not None:
            x = x + static_bias
        r = x.clone()
        t = self.time_mlp(time) + context
        h = []
        for block1, block2, attention, down in self.downs:
            x = block1(x, t)
            x = block2(x, t)
            x = attention(x)
            h.append(x)
            x = down(x)
        x = self.mid_block1(x, t)
        x = self.mid_spatial_attn(x)
        x = self.mid_block2(x, t)
        for block1, block2, attention, up in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t)
            x = block2(x, t)
            x = attention(x)
            x = up(x)
        return self.final_conv(torch.cat((x, r), dim=1))
