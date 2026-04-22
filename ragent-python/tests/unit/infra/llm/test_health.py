"""
模型健康状态管理单元测试
"""

import pytest
import time

from ragent.infra.llm.health import ModelHealthStats, ModelHealthManager


class TestModelHealthStats:
    """模型健康统计测试类"""
    
    def test_initial_state(self):
        """测试初始状态"""
        stats = ModelHealthStats(model_name="test-model")
        
        assert stats.total_requests == 0
        assert stats.successful_requests == 0
        assert stats.failed_requests == 0
        assert stats.is_healthy is True
        assert stats.success_rate == 1.0
        assert stats.avg_latency_ms == 0.0
    
    def test_record_success(self):
        """测试记录成功"""
        stats = ModelHealthStats(model_name="test-model")
        
        stats.record_success(latency_ms=100.0)
        
        assert stats.total_requests == 1
        assert stats.successful_requests == 1
        assert stats.failed_requests == 0
        assert stats.success_rate == 1.0
        assert stats.avg_latency_ms == 100.0
    
    def test_record_failure(self):
        """测试记录失败"""
        stats = ModelHealthStats(model_name="test-model")
        
        stats.record_failure(error_msg="timeout")
        
        assert stats.total_requests == 1
        assert stats.successful_requests == 0
        assert stats.failed_requests == 1
        assert "timeout" in list(stats.error_messages)
    
    def test_success_rate_calculation(self):
        """测试成功率计算"""
        stats = ModelHealthStats(model_name="test-model")
        
        stats.record_success(100)
        stats.record_success(100)
        stats.record_failure("error")
        
        assert stats.success_rate == pytest.approx(2/3, rel=0.01)
    
    def test_availability_score(self):
        """测试可用性评分计算"""
        stats = ModelHealthStats(model_name="test-model")
        
        # 全部成功，低延迟
        stats.record_success(100)
        stats.record_success(100)
        stats.record_success(100)
        
        score = stats.availability_score
        assert 0 < score <= 1.0
    
    def test_unhealthy_after_multiple_failures(self):
        """测试多次失败后标记为不健康"""
        stats = ModelHealthStats(model_name="test-model")
        
        # 连续失败 3 次
        stats.record_failure("error1")
        stats.record_failure("error2")
        stats.record_failure("error3")
        
        assert stats.is_healthy is False
    
    def test_reset(self):
        """测试重置"""
        stats = ModelHealthStats(model_name="test-model")
        stats.record_success(100)
        stats.record_failure("error")
        
        stats.reset()
        
        assert stats.total_requests == 0
        assert stats.is_healthy is True
    
    def test_to_dict(self):
        """测试转换为字典"""
        stats = ModelHealthStats(model_name="test-model")
        stats.record_success(100)
        
        result = stats.to_dict()
        
        assert result["model_name"] == "test-model"
        assert result["total_requests"] == 1
        assert result["success_rate"] == 1.0
        assert "avg_latency_ms" in result


class TestModelHealthManager:
    """模型健康状态管理器测试类"""
    
    def test_get_or_create(self):
        """测试获取或创建"""
        manager = ModelHealthManager()
        
        stats = manager.get_or_create("model-a")
        assert stats.model_name == "model-a"
        
        # 再次获取应该是同一个实例
        stats2 = manager.get_or_create("model-a")
        assert stats is stats2
    
    def test_record_success_and_failure(self):
        """测试记录成功和失败"""
        manager = ModelHealthManager()
        
        manager.record_success("model-a", latency_ms=100)
        manager.record_failure("model-b", error_msg="timeout")
        
        stats_a = manager.get_stats("model-a")
        stats_b = manager.get_stats("model-b")
        
        assert stats_a["total_requests"] == 1
        assert stats_a["success_rate"] == 1.0
        assert stats_b["total_requests"] == 1
        assert stats_b["success_rate"] == 0.0
    
    def test_get_all_stats(self):
        """测试获取所有统计"""
        manager = ModelHealthManager()
        
        manager.record_success("model-a", 100)
        manager.record_success("model-b", 200)
        
        all_stats = manager.get_all_stats()
        
        assert len(all_stats) == 2
        assert "model-a" in all_stats
        assert "model-b" in all_stats
    
    def test_get_healthy_models(self):
        """测试获取健康模型"""
        manager = ModelHealthManager()
        
        manager.record_success("healthy-model", 100)
        manager.record_failure("unhealthy-model", "error")
        manager.record_failure("unhealthy-model", "error")
        manager.record_failure("unhealthy-model", "error")
        
        healthy = manager.get_healthy_models()
        
        assert "healthy-model" in healthy
        assert "unhealthy-model" not in healthy
    
    def test_get_best_model(self):
        """测试获取最佳模型"""
        manager = ModelHealthManager()
        
        manager.record_success("model-a", 100)
        manager.record_success("model-b", 500)  # 延迟更高
        
        best = manager.get_best_model()
        
        # model-a 延迟更低，可用性评分应该更高
        assert best == "model-a"
    
    def test_reset(self):
        """测试重置"""
        manager = ModelHealthManager()
        
        manager.record_success("model-a", 100)
        manager.reset("model-a")
        
        stats = manager.get_stats("model-a")
        assert stats["total_requests"] == 0
