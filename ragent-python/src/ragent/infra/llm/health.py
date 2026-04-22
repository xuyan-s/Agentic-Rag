"""
模型健康状态管理

监控和记录各个模型的健康状态，包括：
- 响应时间统计
- 成功率计算
- 可用性评分
- 自动健康检查
"""

import time
import asyncio
from typing import Optional
from dataclasses import dataclass, field
from collections import deque

import structlog

logger = structlog.get_logger()


@dataclass
class ModelHealthStats:
    """模型健康统计数据"""
    
    model_name: str
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_latency_ms: float = 0.0
    recent_latencies: deque = field(default_factory=lambda: deque(maxlen=100))
    last_check_time: Optional[float] = None
    is_healthy: bool = True
    error_messages: deque = field(default_factory=lambda: deque(maxlen=10))
    
    @property
    def success_rate(self) -> float:
        """计算成功率"""
        if self.total_requests == 0:
            return 1.0
        return self.successful_requests / self.total_requests
    
    @property
    def avg_latency_ms(self) -> float:
        """计算平均响应时间（毫秒）"""
        if not self.recent_latencies:
            return 0.0
        return sum(self.recent_latencies) / len(self.recent_latencies)
    
    @property
    def availability_score(self) -> float:
        """
        计算可用性评分（0-1）
        
        综合考虑成功率和响应时间：
        - 成功率权重 70%
        - 响应时间权重 30%（响应越快分数越高）
        """
        # 成功率得分（0-1）
        success_score = self.success_rate
        
        # 响应时间得分（0-1）
        # 假设 5000ms 为基准，超过则得分递减
        if self.avg_latency_ms == 0:
            latency_score = 1.0
        else:
            latency_score = max(0, 1 - (self.avg_latency_ms / 5000))
        
        # 加权平均
        return (success_score * 0.7) + (latency_score * 0.3)
    
    def record_success(self, latency_ms: float):
        """记录成功请求"""
        self.total_requests += 1
        self.successful_requests += 1
        self.total_latency_ms += latency_ms
        self.recent_latencies.append(latency_ms)
        self.last_check_time = time.time()
        self.is_healthy = True
    
    def record_failure(self, error_msg: str = ""):
        """记录失败请求"""
        self.total_requests += 1
        self.failed_requests += 1
        self.last_check_time = time.time()
        if error_msg:
            self.error_messages.append(error_msg)
        
        # 如果连续失败 3 次，标记为不健康
        if self.failed_requests >= 3 and self.success_rate < 0.5:
            self.is_healthy = False
    
    def reset(self):
        """重置统计数据"""
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.total_latency_ms = 0.0
        self.recent_latencies.clear()
        self.error_messages.clear()
        self.is_healthy = True
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "model_name": self.model_name,
            "total_requests": self.total_requests,
            "success_rate": round(self.success_rate, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "availability_score": round(self.availability_score, 4),
            "is_healthy": self.is_healthy,
            "last_check_time": self.last_check_time,
            "recent_errors": list(self.error_messages)[-3:],
        }


class ModelHealthManager:
    """
    模型健康状态管理器
    
    管理多个模型的健康状态，提供统一的健康检查接口。
    """
    
    def __init__(self):
        """初始化健康状态管理器"""
        self._stats: dict[str, ModelHealthStats] = {}
    
    def get_or_create(self, model_name: str) -> ModelHealthStats:
        """获取或创建模型健康统计"""
        if model_name not in self._stats:
            self._stats[model_name] = ModelHealthStats(model_name=model_name)
        return self._stats[model_name]
    
    def record_success(self, model_name: str, latency_ms: float):
        """记录模型成功请求"""
        stats = self.get_or_create(model_name)
        stats.record_success(latency_ms)
        logger.debug(
            "model_health_record_success",
            model=model_name,
            latency_ms=round(latency_ms, 2),
        )
    
    def record_failure(self, model_name: str, error_msg: str = ""):
        """记录模型失败请求"""
        stats = self.get_or_create(model_name)
        stats.record_failure(error_msg)
        logger.warning(
            "model_health_record_failure",
            model=model_name,
            error=error_msg,
            is_healthy=stats.is_healthy,
        )
    
    def get_stats(self, model_name: str) -> dict:
        """获取单个模型的健康统计"""
        stats = self.get_or_create(model_name)
        return stats.to_dict()
    
    def get_all_stats(self) -> dict[str, dict]:
        """获取所有模型的健康统计"""
        return {name: stats.to_dict() for name, stats in self._stats.items()}
    
    def get_healthy_models(self) -> list[str]:
        """获取所有健康的模型名称"""
        return [name for name, stats in self._stats.items() if stats.is_healthy]
    
    def get_best_model(self) -> Optional[str]:
        """获取可用性评分最高的健康模型"""
        healthy_models = [
            (name, stats.availability_score)
            for name, stats in self._stats.items()
            if stats.is_healthy
        ]
        if not healthy_models:
            return None
        return max(healthy_models, key=lambda x: x[1])[0]
    
    def reset(self, model_name: Optional[str] = None):
        """重置模型统计数据"""
        if model_name:
            if model_name in self._stats:
                self._stats[model_name].reset()
        else:
            for stats in self._stats.values():
                stats.reset()


# 全局单例
health_manager = ModelHealthManager()


def get_health_manager() -> ModelHealthManager:
    """获取全局健康状态管理器实例"""
    return health_manager
