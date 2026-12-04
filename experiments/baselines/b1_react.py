"""B1 原生 ReAct 基线（薄封装，便于单独调用）。"""
from experiments.baselines.bases import run_b1

if __name__ == "__main__":
    r = run_b1("order-service 频繁 OOM 重启，堆内存持续上涨至 94%")
    print(r)
