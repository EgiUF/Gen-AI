"""Vision Transformer (ViT) minimalis untuk CIFAR-10, ditulis dari nol.

Pemilik file: Anggota 1 (Ketua).
Aturan proyek: tidak memakai nn.MultiheadAttention, nn.TransformerEncoder, timm,
atau bobot pretrained. Dari PyTorch hanya dipakai lapisan dasar
(Conv2d, Linear, LayerNorm, Dropout, GELU).

Notasi shape:  B = batch, C = channel, N = jumlah token, D = embed_dim,
               H = jumlah head, d = dimensi per head (D / H).
"""
import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Memotong gambar menjadi patch lalu memproyeksikan tiap patch ke vektor D dimensi.

    Conv2d dengan kernel = stride = patch_size setara dengan: potong patch 4x4,
    ratakan (4*4*3 = 48 angka), lalu kalikan dengan matriks 48 x D.
    """

    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=192):
        super().__init__()
        assert img_size % patch_size == 0, "img_size harus habis dibagi patch_size"
        self.grid_size = img_size // patch_size            # 32 / 4 = 8
        self.num_patches = self.grid_size ** 2             # 8 x 8 = 64
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)           # (B, C, 32, 32) -> (B, D, 8, 8)
        x = x.flatten(2)           # (B, D, 64)
        return x.transpose(1, 2)   # (B, 64, D)


class Attention(nn.Module):
    """Multi-head self-attention yang ditulis manual."""

    def __init__(self, dim, num_heads=3, dropout=0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim harus habis dibagi num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads                   # d = 64
        self.scale = self.head_dim ** -0.5                 # 1 / sqrt(d)
        self.qkv = nn.Linear(dim, dim * 3)                 # Q, K, V sekaligus
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)
        # TODO Sesi 6 (Anggota 1): tambahkan opsi untuk menyimpan bobot attention
        # agar bisa divisualisasikan sebagai attention map.

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x)                                              # (B, N, 3D)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)      # (B, N, 3, H, d)
        qkv = qkv.permute(2, 0, 3, 1, 4)                               # (3, B, H, N, d)
        q, k, v = qkv[0], qkv[1], qkv[2]                               # masing-masing (B, H, N, d)

        attn = (q @ k.transpose(-2, -1)) * self.scale                  # (B, H, N, N)
        attn = attn.softmax(dim=-1)                                    # tiap baris berjumlah 1
        attn = self.attn_drop(attn)

        out = attn @ v                                                 # (B, H, N, d)
        out = out.transpose(1, 2).reshape(B, N, D)                     # gabungkan head -> (B, N, D)
        return self.proj_drop(self.proj(out))


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))   # (B, N, D) -> (B, N, hidden)
        return self.drop(self.fc2(x))          # (B, N, hidden) -> (B, N, D)


class TransformerBlock(nn.Module):
    """Blok encoder pre-norm: LayerNorm diletakkan SEBELUM attention dan MLP.
    Pre-norm lebih stabil daripada post-norm saat dilatih dari nol."""

    def __init__(self, dim, num_heads, mlp_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_dim, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))   # residual 1
        x = x + self.mlp(self.norm2(x))    # residual 2
        return x


class ViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 embed_dim=192, depth=6, num_heads=3, mlp_dim=384, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))                # (1, 1, D)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))  # (1, 65, D)
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_dim, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        # Inisialisasi kecil (std 0.02) yang umum dipakai pada Transformer.
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                   # (B, 64, D)
        cls = self.cls_token.expand(B, -1, -1)    # (B, 1, D)
        x = torch.cat([cls, x], dim=1)            # (B, 65, D)
        x = self.pos_drop(x + self.pos_embed)     # tambahkan informasi posisi

        for block in self.blocks:
            x = block(x)                          # (B, 65, D)

        x = self.norm(x)
        cls_out = x[:, 0]                         # ambil token [CLS] -> (B, D)
        return self.head(cls_out)                 # (B, num_classes)


def build_model(cfg):
    return ViT(
        img_size=cfg.img_size, patch_size=cfg.patch_size, in_chans=cfg.in_chans,
        num_classes=cfg.num_classes, embed_dim=cfg.embed_dim, depth=cfg.depth,
        num_heads=cfg.num_heads, mlp_dim=cfg.mlp_dim, dropout=cfg.dropout,
    )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
