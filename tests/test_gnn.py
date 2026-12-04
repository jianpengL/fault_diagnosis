"""测试：GNN 模型前向传播与降权推理。"""
import torch

from config.thresholds import GNN_CONFIG
from src.gnn.model import build_gnn, focal_loss, combined_loss


def test_gnn_forward():
    model = build_gnn()
    model.eval()
    n = 6
    x = torch.randn(n, GNN_CONFIG["node_features"])
    edge_index = torch.tensor([[0, 1, 2, 3], [5, 5, 5, 5]], dtype=torch.long)
    edge_attr = torch.randn(4, 3)
    with torch.no_grad():
        probs = model(x, edge_index, edge_attr)
    assert probs.shape == (4,)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_focal_loss():
    logits = torch.tensor([0.1, 0.7, 0.9])
    targets = torch.tensor([0.0, 1.0, 1.0])
    loss = focal_loss(logits, targets)
    assert loss.item() >= 0


def test_combined_loss():
    model = build_gnn()
    n = 5
    x = torch.randn(n, GNN_CONFIG["node_features"])
    edge_index = torch.tensor([[0, 1, 2], [4, 4, 4]], dtype=torch.long)
    edge_attr = torch.randn(3, 3)
    probs = model(x, edge_index, edge_attr)
    labels = torch.tensor([0.0, 1.0, 0.0])
    emb = model.encode(x, edge_index)
    loss = combined_loss(probs, emb, edge_index, labels)
    assert loss.item() >= 0
