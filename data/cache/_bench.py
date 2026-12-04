"""测训练循环速度：torch 线程数对比 + _HAS_PYG 探测。"""
import sys, time
sys.path.insert(0, ".")
import torch
from src.gnn.model import build_gnn, _HAS_PYG, combined_loss
from src.gnn.dataset import GNNDataset
from experiments.t4_train_gnn import _load_split

print("_HAS_PYG =", _HAS_PYG)
samples, _ = _load_split("train")
subset = samples[:300]
ds = GNNDataset(subset)  # 预计算 300 图
print("预计算 300 图完成")

model = build_gnn()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

def bench(threads):
    torch.set_num_threads(threads)
    model.train()
    t0 = time.time()
    for i in range(len(ds)):
        b = ds[i]
        if b["edge_index"].shape[1] == 0:
            continue
        opt.zero_grad()
        probs = model(b["x"], b["edge_index"], b["edge_attr"])
        emb = model.encode(b["x"], b["edge_index"])
        loss = combined_loss(probs, emb, b["edge_index"], b["edge_labels"])
        loss.backward()
        opt.step()
    dt = time.time() - t0
    print(f"threads={threads}: 300 图 {dt:.1f}s → 全量 8280 图/epoch ≈ {dt/300*8280/60:.1f}min")
    return dt

for t in (torch.get_num_threads(), 4, 1):
    bench(t)
