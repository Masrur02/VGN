import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# Utils
# =========================

def make_coord_grid(B, H, W, device):
    ys = torch.linspace(0, 1, H, device=device).view(1, 1, H, 1).expand(B, 1, H, W)
    xs = torch.linspace(0, 1, W, device=device).view(1, 1, 1, W).expand(B, 1, H, W)
    return torch.cat([xs, ys], dim=1)   # [B,2,H,W]  -> (x, y) grid


def make_goal_direction(goal_points, H, W):
    """
    goal_points: [B,2] normalized (y,x)
    returns: [B,2,H,W] (dx, dy)
    """
    B = goal_points.shape[0]
    device = goal_points.device

    ys = torch.linspace(0, 1, H, device=device).view(1, 1, H, 1)
    xs = torch.linspace(0, 1, W, device=device).view(1, 1, 1, W)

    gy = goal_points[:, 0].view(B, 1, 1, 1)
    gx = goal_points[:, 1].view(B, 1, 1, 1)

    dy = gy - ys
    dx = gx - xs

    norm = torch.sqrt(dx**2 + dy**2 + 1e-6)

    return torch.cat([dx / norm, dy / norm], dim=1)


def points_to_map(points, H, W, sigma=4.0):
    """
    points: [B,2] normalized (y, x) in [0,1]
    returns: [B,1,H,W]  soft Gaussian map (max=1.0)
    """
    B = points.shape[0]
    device = points.device
    dtype = points.dtype
    
    # Coordinate grid
    ys = torch.linspace(0, 1, H, device=device, dtype=dtype).view(1, 1, H, 1)
    xs = torch.linspace(0, 1, W, device=device, dtype=dtype).view(1, 1, 1, W)
    
    # Broadcast points
    py = points[:, 0].view(B, 1, 1, 1)   # y
    px = points[:, 1].view(B, 1, 1, 1)   # x
    
    # Squared distance
    dist_sq = (ys - py)**2 + (xs - px)**2
    
    # Gaussian blob
    gaussian = torch.exp(-dist_sq / (2 * sigma**2))
    
    # Normalize so peak = 1.0
    gaussian = gaussian / gaussian.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    
    return gaussian


# =========================
# Basic Blocks
# =========================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1,padding_mode='replicate', bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)


class ResidualConv(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = ConvBlock(ch, ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1,padding_mode='replicate', bias=False)
        self.bn = nn.BatchNorm2d(ch)

    def forward(self, x):
        out = self.c1(x)
        out = self.bn(self.c2(out))
        return F.gelu(x + out)


# =========================
# FiLM
# =========================

class FiLM(nn.Module):
    def __init__(self, cond_dim, feat_dim):
        super().__init__()
        self.cond_proj = nn.Sequential(
            ConvBlock(cond_dim, feat_dim),
            ResidualConv(feat_dim)
        )
        self.gamma = nn.Conv2d(feat_dim, feat_dim, 1)
        self.beta = nn.Conv2d(feat_dim, feat_dim, 1)

    def forward(self, feat, cond):
        cond_feat = self.cond_proj(cond)
        gamma = torch.sigmoid(self.gamma(cond_feat))
        beta = self.beta(cond_feat)
        return feat * (1 + gamma) + beta, cond_feat


# =========================
# Lite Cross Attention
# =========================

class CrossAttentionLite(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Conv2d(dim, dim, 1)
        self.k = nn.Conv2d(dim, dim, 1)
        self.v = nn.Conv2d(dim, dim, 1)
        self.out = nn.Conv2d(dim, dim, 1)

    def forward(self, feat, cond_feat):
        attn = torch.sigmoid(self.q(feat) * self.k(cond_feat))
        return feat + self.out(attn * self.v(cond_feat))


# =========================
# Cost Fusion
# =========================

class CostFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.enc = nn.Sequential(
            ConvBlock(1, dim // 2),
            ConvBlock(dim // 2, dim)
        )
        self.gate = nn.Sequential(
            ConvBlock(dim * 2, dim),
            nn.Conv2d(dim, dim, 1),
            nn.Sigmoid()
        )

    def forward(self, feat, cost):
        c = self.enc(cost)
        alpha = self.gate(torch.cat([feat, c], 1))
        return feat + alpha * c


# =========================
# Direction Tower
# =========================


# =========================
# FINAL MODEL
# =========================

class StudentPlanner(nn.Module):
    def __init__(self, dim=128, num_waypoints=20):
        super().__init__()

        self.num_waypoints = num_waypoints

        # cost -> feature
        self.cost_feat = nn.Sequential(
            ConvBlock(1, dim // 2),
            ConvBlock(dim // 2, dim),
            ResidualConv(dim)
        )

        self.coord = nn.Sequential(
            ConvBlock(2, dim // 2),
            ConvBlock(dim // 2, dim)
        )

        #  goal_map(1) + goal_dir(2) = 4
        self.film = FiLM(3, dim)
        self.cross = CrossAttentionLite(dim)
        self.cost = CostFusion(dim)

        self.refine = nn.Sequential(
            ResidualConv(dim),
            ResidualConv(dim)
        )

       

        self.cost_head = nn.Conv2d(dim, 1, 1)
        self.guide_head = nn.Conv2d(dim, 1, 1)

       
       

    def forward(self, cost_map, start, goal):
        """
        cost_map: [B,1,H,W]
        start   : [B,2] normalized (y,x)
        goal    : [B,2] normalized (y,x)
        """
        B, _, H, W = cost_map.shape
        device = cost_map.device

        # keep point versions for rollout
        start_points = start
        goal_points = goal

        # make map versions for CNN conditioning
        start_map = points_to_map(start_points, H, W)   # [B,1,H,W]
        goal_map = points_to_map(goal_points, H, W)     # [B,1,H,W]

        feat = self.cost_feat(cost_map)

        coord = make_coord_grid(B, H, W, device)
        coord_feat = self.coord(coord)
        feat = feat + coord_feat

        goal_dir =  make_goal_direction(goal_points, H, W) 
        cond = torch.cat([  goal_map, goal_dir], 1) # [B,4,H,W]

        x = feat
        x, cond_feat = self.film(x, cond)
        x = self.cross(x, cond_feat)
        x = self.cost(x, cost_map)
        x = self.refine(x)


       

        cost_pred = torch.sigmoid(self.cost_head(x))
        bottom_mask = torch.zeros_like(cost_pred)
        bottom_mask[:, :, -1, :] = 1.0

        cost_pred = cost_pred * (1 - bottom_mask) + bottom_mask
      
                        
        
        

        

        return cost_pred
              
           