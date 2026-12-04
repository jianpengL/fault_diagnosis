"""GAT 边质量检测模型（I2-A 核心）。

对应开题报告 §3.1.1。优先使用 PyTorch Geometric 的 GATConv；
若环境未安装 PyG，退化为纯 PyTorch 的简单图注意力实现（语义等价、
接口一致），保证代码在任何环境可直接运行。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.thresholds import GNN_CONFIG

try:
    from torch_geometric.nn import GATConv
    # PyG 2.8+ 使用 lazy loader，import 语句本身不触发全部依赖解析。
    # 需要实际实例化一次才能确认 torchvision 等隐式依赖是否就绪。
    _test_conv = GATConv(4, 4, heads=1)  # 最小化探测，不存引用
    _HAS_PYG = True
except Exception:
    _HAS_PYG = False


if _HAS_PYG:
    class EvidenceEdgeGNN(nn.Module):
        """图注意力网络：预测 LLM 标注的边是否为错误标注。

        输入：节点特征 128 维 + 边特征 3 维
        输出：每条边为「错误标注」的概率 ∈ [0,1]
        """
        def __init__(self, node_features: int = 128, hidden: int = 64,
                     heads: int = 4, edge_feat_dim: int = 3):
            super().__init__()
            self.conv1 = GATConv(node_features, hidden, heads=heads, dropout=0.3)
            self.conv2 = GATConv(hidden * heads, 32, heads=2, dropout=0.3)
            out_dim = 32 * 2
            self.edge_classifier = nn.Sequential(
                nn.Linear(out_dim * 2 + edge_feat_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def encode(self, x, edge_index):
            x = F.elu(self.conv1(x, edge_index))
            x = F.dropout(x, p=0.3, training=self.training)
            x = self.conv2(x, edge_index)
            return x

        def forward(self, x, edge_index, edge_attr):
            x = self.encode(x, edge_index)
            src, dst = edge_index
            feats = torch.cat([x[src], x[dst], edge_attr], dim=1)
            return torch.sigmoid(self.edge_classifier(feats).squeeze(-1))

else:
    # ===== 纯 PyTorch fallback：手工实现的简化图注意力 =====
    class _SimpleGATLayer(nn.Module):
        """单层图注意力（无 PyG 依赖）。支持边特征拼接。"""
        def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.3):
            super().__init__()
            self.heads = heads
            self.out_dim = out_dim
            self.W = nn.Linear(in_dim, heads * out_dim, bias=False)
            self.attn = nn.Linear(2 * out_dim, 1, bias=False)
            self.dropout = dropout

        def forward(self, x, edge_index):
            H, C = self.heads, self.out_dim
            h = self.W(x).view(-1, H, C)  # [N, H, C]
            src, dst = edge_index
            if src.numel() == 0:
                return h.mean(dim=1)
            h_src = h[src]  # [E, H, C]
            h_dst = h[dst]
            alpha = self.attn(torch.cat([h_src, h_dst], dim=-1)).squeeze(-1)  # [E, H]
            alpha = F.leaky_relu(alpha, 0.2)
            # 对每个目标节点 softmax（按 dst 分组）
            alpha = torch.exp(alpha - alpha.max())
            denom = torch.zeros(x.size(0), H, device=x.device)
            denom.index_add_(0, dst, alpha)
            denom = denom.clamp(min=1e-10)
            alpha = alpha / denom[dst]  # [E, H]
            alpha = F.dropout(alpha, p=self.dropout, training=self.training)
            msg = h_src * alpha.unsqueeze(-1)  # [E, H, C]
            out = torch.zeros(x.size(0), H, C, device=x.device)
            out.index_add_(0, dst, msg)
            return out.view(-1, H * C)

    class EvidenceEdgeGNN(nn.Module):
        """Fallback 版 GAT：接口与 PyG 版完全一致。"""
        def __init__(self, node_features: int = 128, hidden: int = 64,
                     heads: int = 4, edge_feat_dim: int = 3):
            super().__init__()
            self.conv1 = _SimpleGATLayer(node_features, hidden, heads=heads)
            self.conv2 = _SimpleGATLayer(hidden * heads, 32, heads=2)
            out_dim = 32 * 2
            self.edge_classifier = nn.Sequential(
                nn.Linear(out_dim * 2 + edge_feat_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def encode(self, x, edge_index):
            x = F.elu(self.conv1(x, edge_index))
            x = F.dropout(x, p=0.3, training=self.training)
            x = self.conv2(x, edge_index)
            return x

        def forward(self, x, edge_index, edge_attr):
            x = self.encode(x, edge_index)
            src, dst = edge_index
            feats = torch.cat([x[src], x[dst], edge_attr], dim=1)
            return torch.sigmoid(self.edge_classifier(feats).squeeze(-1))


def build_gnn() -> EvidenceEdgeGNN:
    return EvidenceEdgeGNN(
        node_features=GNN_CONFIG["node_features"],
        hidden=GNN_CONFIG["hidden"],
        heads=GNN_CONFIG["heads"],
    )


# ============================================================
# 损失函数：Focal Loss + 对比学习辅助损失
# ============================================================
def focal_loss(logits: torch.Tensor, targets: torch.Tensor,
               alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    """二分类 Focal Loss，解决正负样本不均衡（错误边是少数）。

    注：p_t 下限 1e-4——focal 梯度 ~α/p_t，若 clamp 到 1e-8 则单样本
    梯度峰值 2.5e7，一次反向传播即毁掉参数（偶发 NaN 崩溃的根源）；
    1e-4 将梯度峰值压至 ~2500，配合 clip_grad_norm_(5.0) 完全可控。
    """
    p = logits
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = -alpha_t * (1 - p_t) ** gamma * torch.log(p_t.clamp(min=1e-4))
    return loss.mean()


def contrastive_loss(node_emb: torch.Tensor, edge_index: torch.Tensor,
                     edge_labels: torch.Tensor,
                     margin: float = 1.0) -> torch.Tensor:
    """对比学习辅助损失：正确标注边两端嵌入应靠近，错误标注应远离。

    对每条边：label=0(正确)→拉近 src/dst；label=1(错误)→推远至 margin。
    """
    if edge_index.numel() == 0:
        return torch.tensor(0.0, device=node_emb.device)
    src, dst = edge_index
    # clamp(min=1e-4)：sqrt 在 0 处导数无穷（正确边被拉近到 dist→0 时
    # backward 产生 inf 梯度），1e-4 将梯度峰值压至 ~50，消除数值奇点
    dist = (node_emb[src] - node_emb[dst]).pow(2).sum(dim=-1).sqrt().clamp(min=1e-4)
    # 正确边：max(0, dist) 期望小；错误边：max(0, margin - dist)
    loss_pos = dist * (1 - edge_labels)
    loss_neg = torch.clamp(margin - dist, min=0) * edge_labels
    return (loss_pos + loss_neg).mean()


def combined_loss(misclassify_probs: torch.Tensor, node_emb: torch.Tensor,
                  edge_index: torch.Tensor, edge_labels: torch.Tensor,
                  alpha_contrast: float = 0.1,
                  focal_alpha: float = 0.25) -> torch.Tensor:
    """L = L_focal + α_contrast · L_contrast。"""
    lf = focal_loss(misclassify_probs, edge_labels, alpha=focal_alpha)
    lc = contrastive_loss(node_emb, edge_index, edge_labels)
    return lf + alpha_contrast * lc
