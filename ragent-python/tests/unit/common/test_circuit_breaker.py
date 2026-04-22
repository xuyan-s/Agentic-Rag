"""
熔断器单元测试
"""

import pytest
import time
from unittest.mock import AsyncMock

from ragent.common.circuit_breaker import (
    CircuitBreaker,
    CircuitState,
    CircuitBreakerError,
)


class TestCircuitBreaker:
    """熔断器测试类"""
    
    def test_initial_state_is_closed(self):
        """测试初始状态为 CLOSED"""
        cb = CircuitBreaker(name="test")
        assert cb.state == CircuitState.CLOSED
        assert cb.is_closed is True
    
    def test_opens_after_threshold_failures(self):
        """测试失败次数达到阈值后熔断器打开"""
        cb = CircuitBreaker(name="test", failure_threshold=3)
        
        # 记录 3 次失败
        cb.record_failure()
        cb.record_failure()
        cb.record_failure()
        
        assert cb.state == CircuitState.OPEN
        assert cb.is_open is True
    
    def test_resets_on_success_in_closed_state(self):
        """测试在关闭状态下成功会重置失败计数"""
        cb = CircuitBreaker(name="test", failure_threshold=3)
        
        cb.record_failure()
        cb.record_failure()
        cb.record_success()  # 重置计数
        
        cb.record_failure()
        cb.record_failure()
        # 此时失败计数应该是 2，不是 4
        
        assert cb.state == CircuitState.CLOSED
    
    def test_half_open_after_recovery_timeout(self):
        """测试冷却期后熔断器转为半开状态"""
        cb = CircuitBreaker(name="test", failure_threshold=2, recovery_timeout=0.1)
        
        # 触发熔断
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        
        # 等待冷却期
        time.sleep(0.15)
        
        # 应该转为半开
        assert cb.state == CircuitState.HALF_OPEN
    
    def test_closes_on_success_in_half_open(self):
        """测试半开状态下成功会恢复到关闭状态"""
        cb = CircuitBreaker(name="test", failure_threshold=2, recovery_timeout=0.1)
        
        # 触发熔断
        cb.record_failure()
        cb.record_failure()
        
        # 等待冷却期
        time.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN
        
        # 记录成功
        cb.record_success()
        assert cb.state == CircuitState.CLOSED
    
    def test_opens_on_failure_in_half_open(self):
        """测试半开状态下失败会回到打开状态"""
        cb = CircuitBreaker(name="test", failure_threshold=2, recovery_timeout=0.1)
        
        # 触发熔断
        cb.record_failure()
        cb.record_failure()
        
        # 等待冷却期
        time.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN
        
        # 记录失败
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
    
    @pytest.mark.asyncio
    async def test_call_rejects_when_open(self):
        """测试熔断器打开时拒绝请求"""
        cb = CircuitBreaker(name="test", failure_threshold=2, recovery_timeout=60)
        
        # 触发熔断
        cb.record_failure()
        cb.record_failure()
        
        # 尝试调用应该抛出异常
        mock_func = AsyncMock()
        with pytest.raises(CircuitBreakerError):
            await cb.call(mock_func)
        
        mock_func.assert_not_called()
    
    @pytest.mark.asyncio
    async def test_call_executes_when_closed(self):
        """测试熔断器关闭时正常执行"""
        cb = CircuitBreaker(name="test")
        mock_func = AsyncMock(return_value="success")
        
        result = await cb.call(mock_func, "arg1", kwarg1="value1")
        
        assert result == "success"
        mock_func.assert_called_once_with("arg1", kwarg1="value1")
    
    def test_get_stats(self):
        """测试获取统计信息"""
        cb = CircuitBreaker(name="test", failure_threshold=5, recovery_timeout=30)
        
        stats = cb.get_stats()
        
        assert stats["name"] == "test"
        assert stats["state"] == "closed"
        assert stats["failure_threshold"] == 5
        assert stats["recovery_timeout"] == 30
    
    def test_manual_reset(self):
        """测试手动重置"""
        cb = CircuitBreaker(name="test", failure_threshold=2)
        
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        
        cb.reset()
        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 0
