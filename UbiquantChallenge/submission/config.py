"""
config.py — 读取比赛配置文件和环境变量
"""
import json
import os
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class ContestConfig:
    platform_url: str
    model_name: str
    model_path: str
    contestant_port: int
    duration_s: int
    sla_levels: Dict[str, dict] = field(default_factory=dict)
    sampling_params: Dict[str, dict] = field(default_factory=dict)

    def get_sla_ttft(self, sla_level: str) -> float:
        """返回指定 SLA 等级的 TTFT 上限（秒）。"""
        default = {
            "Bronze": 10.0, "Silver": 8.0, "Gold": 6.0, "Platinum": 4.0,
            "Diamond": 2.0, "Stellar": 1.5, "Glorious": 0.8, "Supreme": 0.5,
        }
        if sla_level in self.sla_levels:
            return self.sla_levels[sla_level].get("ttft_avg", default.get(sla_level, 10.0))
        return default.get(sla_level, 10.0)


def load_config() -> ContestConfig:
    """优先从 CONFIG_PATH 读取，其次使用环境变量。"""
    contestant_port = int(os.environ.get("CONTESTANT_PORT", "9000"))
    model_path = os.environ.get("MODEL_PATH", "/mnt/model/Qwen3-32B")
    platform_url = os.environ.get("PLATFORM_URL", "")

    config_path = os.environ.get("CONFIG_PATH", "")
    if config_path and os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as f:
            data = json.load(f)
        return ContestConfig(
            platform_url=data.get("platform_url", platform_url),
            model_name=data.get("model_name", "Qwen3-32B"),
            model_path=data.get("model_path", model_path),
            contestant_port=data.get("contestant_port", contestant_port),
            duration_s=data.get("duration_s", 3600),
            sla_levels=data.get("sla_levels", {}),
            sampling_params=data.get("sampling_params", {}),
        )

    return ContestConfig(
        platform_url=platform_url,
        model_name="Qwen3-32B",
        model_path=model_path,
        contestant_port=contestant_port,
        duration_s=3600,
    )
