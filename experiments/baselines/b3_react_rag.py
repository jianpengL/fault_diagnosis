"""B3 ReAct + RAG 基线。"""
from experiments.baselines.bases import run_b3

if __name__ == "__main__":
    r = run_b3("order-service 频繁 OOM 重启，堆内存持续上涨至 94%")
    print(r)
