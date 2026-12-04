"""全局配置：路径、模型、系统参数。

所有模块通过 ``from config.settings import settings`` 获取统一配置，
避免散落的硬编码。路径全部解析为绝对路径，便于任意工作目录运行。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# 项目根目录：config/ 的上一级
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PathConfig:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    loghub_dir: Path = PROJECT_ROOT / "data" / "loghub"
    samples_dir: Path = PROJECT_ROOT / "data" / "samples"
    annotations_dir: Path = PROJECT_ROOT / "data" / "annotations"
    gnn_training_dir: Path = PROJECT_ROOT / "data" / "gnn_training"
    rl_trajectories_dir: Path = PROJECT_ROOT / "data" / "rl_trajectories"
    knowledge_base_dir: Path = PROJECT_ROOT / "data" / "knowledge_base"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    results_dir: Path = PROJECT_ROOT / "outputs" / "results"
    figures_dir: Path = PROJECT_ROOT / "outputs" / "figures"
    models_dir: Path = PROJECT_ROOT / "outputs" / "models"
    logs_dir: Path = PROJECT_ROOT / "outputs" / "logs"
    prompts_dir: Path = PROJECT_ROOT / "config" / "prompts"

    def ensure(self) -> None:
        for p in [
            self.data_dir, self.raw_dir, self.loghub_dir, self.samples_dir,
            self.annotations_dir, self.gnn_training_dir,
            self.rl_trajectories_dir, self.knowledge_base_dir,
            self.results_dir, self.figures_dir, self.models_dir,
            self.logs_dir,
        ]:
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class LLMConfig:
    """LLM 与嵌入模型配置（T7）。

    统一走 OpenAI 兼容 Chat Completions 端点（src/llm_client.py），
    兼容 vLLM（AutoDL/本地 WSL2）、Ollama（11434/v1）等后端——切换
    serving 平台只改 base_url/model，不改代码。
    默认指向 AutoDL vLLM + Qwen3-4B-AWQ（经 SSH 隧道 -L 8000 转发为
    localhost:8000）；当 ``enabled=False`` 时系统退化为确定性模拟器，
    便于无 LLM 环境跑通 demo 与全部 E 实验（E1–E9 口径）。
    """
    enabled: bool = False  # 默认关闭，demo/实验用合成器；真实 LLM 时置 True
    base_url: str = "http://localhost:8000/v1"
    model: str = "qwen3-4b"  # vLLM --served-model-name
    api_key: str = "EMPTY"   # vLLM 不校验，任意非空占位
    temperature: float = 0.0
    max_tokens: int = 2048
    request_timeout: int = 120
    embedding_model: str = "all-MiniLM-L6-v2"  # 与 src/evidence_graph/embedding.py 保持一致
    embedding_dim: int = 64  # PCA 降维后维度（节点特征用）


@dataclass
class SystemConfig:
    theta_relevance: float = 0.3        # 工具相关性阈值
    min_llm_confidence: float = 0.3     # LLM 标注最低置信度
    llm_confidence_discount: float = 0.6  # LLM 置信度折扣
    random_seed: int = 42


@dataclass
class Settings:
    paths: PathConfig = field(default_factory=PathConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    system: SystemConfig = field(default_factory=SystemConfig)

    def ensure(self) -> None:
        self.paths.ensure()


settings = Settings()
settings.ensure()


def get_settings() -> Settings:
    return settings
