"""B2 Self-Reflect 基线。"""
from experiments.baselines.bases import run_b2

if __name__ == "__main__":
    r = run_b2("order-service 频繁 OOM 重启，堆内存持续上涨至 94%")
    print(r)
