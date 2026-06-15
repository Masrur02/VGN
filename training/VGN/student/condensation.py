
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# Projection Block
# ------------------------------------------------------------
class SemanticProjection(nn.Module):

    def __init__(self, in_ch=384, dim=256):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, dim, 1)
        self.norm1 = nn.GroupNorm(16, dim)
        self.act = nn.GELU()

        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.conv3 = nn.Conv2d(dim, dim, 1)

        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1)
        )

    def forward(self, x):

        x = self.act(self.norm1(self.conv1(x)))

        res = x

        x = self.act(self.conv2(x))
        x = self.conv3(x)

        x = x + res
        x = x + self.mlp(x)

        return x


# ------------------------------------------------------------
# Token Cross Attention (Region ↔ Teacher)
# ------------------------------------------------------------
class TokenCrossAttention(nn.Module):

    def __init__(self, dim=256, heads=4):
        super().__init__()

        self.norm_q = nn.LayerNorm(dim)
        self.norm_k = nn.LayerNorm(dim)

        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            batch_first=True
        )

        self.norm2 = nn.LayerNorm(dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, student_tokens, teacher_tokens):

        q = self.norm_q(student_tokens)
        k = self.norm_k(teacher_tokens)
        v = teacher_tokens

        attn_out, _ = self.attn(q, k, v)

        tokens = student_tokens + self.alpha * attn_out

        ff = self.norm2(tokens)
        tokens = tokens + self.mlp(ff)

        return tokens


# ------------------------------------------------------


# ------------------------------------------------------------
# Semantic Module
# ------------------------------------------------------------
class SemanticModule(nn.Module):

    def __init__(self, in_ch=384, dim=256, heads=4):
        super().__init__()

        self.proj = SemanticProjection(in_ch, dim)
        self.cross_attn = TokenCrossAttention(dim, heads)
        
        

    # --------------------------------------------------------
    # Build Teacher Tokens
    # --------------------------------------------------------
    def build_teacher_tokens(self, teacher_regions, device, dtype):

        tokens = [
            torch.stack([r["feat"].to(device=device, dtype=dtype)
                         for r in regions])
            for regions in teacher_regions
        ]

        tokens = nn.utils.rnn.pad_sequence(tokens, batch_first=True)

        return tokens

    # --------------------------------------------------------
    # Build Student Tokens (Masked Pooling)
    # --------------------------------------------------------
    def build_student_tokens(self, feat_map, teacher_regions):

        B, C, H, W = feat_map.shape
        device = feat_map.device

        token_list = []
        mask_list = []

        for b in range(B):

            regions = teacher_regions[b]

            tokens = []
            masks = []

            for region in regions:

                mask = torch.from_numpy(region["mask"]).to(device).float()

                masked_feat = feat_map[b] * mask.unsqueeze(0)

                token = masked_feat.sum(dim=(1, 2)) / (mask.sum() + 1e-6)

                tokens.append(token)
                masks.append(mask)

            tokens = torch.stack(tokens)

            token_list.append(tokens)
            mask_list.append(masks)

        student_tokens = nn.utils.rnn.pad_sequence(token_list, batch_first=True)

        return student_tokens, mask_list

    # --------------------------------------------------------
    # Inject Tokens Back To Pixels
    # --------------------------------------------------------
    def inject_tokens(self, feat_map, tokens, masks):

        B, C, H, W = feat_map.shape

        for b in range(B):

            for k, mask in enumerate(masks[b]):

                token = tokens[b, k].view(C, 1, 1)

                feat_map[b] = feat_map[b] + token * mask.unsqueeze(0)

        return feat_map

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------
    def forward(self, hr_feats, teacher_regions=None):

        F_proj = self.proj(hr_feats)

        if teacher_regions is None:
            return F_proj, None

        teacher_tokens = self.build_teacher_tokens(
            teacher_regions,
            device=F_proj.device,
            dtype=F_proj.dtype
        )

        student_tokens, masks = self.build_student_tokens(
            F_proj,
            teacher_regions
        )

        refined_tokens = self.cross_attn(
            student_tokens,
            teacher_tokens
        )

       

        F_ground = self.inject_tokens(
            F_proj.clone(),
            refined_tokens,
            masks
        )

        return F_proj, F_ground, refined_tokens