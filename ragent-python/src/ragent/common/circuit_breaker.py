"""
三态熔断器实现

熔断器有三种状态：
- CLOSED（关闭）：正常状态，允许请求通过
- OPEN（打开）：失败次数超过阈值，拒绝请求
- HALF_OPEN（半开）：冷却期后，允许一个探测请求通过

当连续失败次数达到阈值时，熔断器从 CLOSED 转为 OPEN。
经过冷却时间后，从 OPEN 转为 HALF_OPEN。
如果探测请求成功，从 HALF_OPEN 转为 CLOSED；否则回到 OPEN。
"""

import time
import asyncio
from enum import Enum
from typing import Callable, Any, Optional


class CircuitState(Enum):
    """熔断器状态枚举"""
    CLOSED = "closed"      # 正常状态
    OPEN = "open"          # 熔断状态
    HALF_OPEN = "half_open"  # 半开状态


class CircuitBreakerError(Exception):
    """熔断器异常"""
    pass


class CircuitBreaker:
    """
    三态熔断器
    
    用于保护对不稳定服务（如 LLM API）的调用。
    当服务连续失败时，快速失败，避免资源浪费。
    """
    
    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        half_open_max_calls: int = 1,
    ):
        """
        初始化熔断器
        
        Args:
            name: 熔断器名称（用于日志和监控）
            failure_threshold: 连续失败次数阈值，达到后触发熔断
            recovery_timeout: 熔断后的冷却时间（秒）
            half_open_max_calls: 半开状态下允许的最大调用次数
        """
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: Optional[float] = None
        self._half_open_calls = 0
    
    @property
    def state(self) -> CircuitState:
        """获取当前熔断器状态"""
        if self._state == CircuitState.OPEN:
            # 检查是否过了冷却期
            if self._last_failure_time and \
               (time.time() - self._last_failure_time) >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._half_open_calls = 0
        return self._state
    
    @property
    def is_closed(self) -> bool:
        """是否处于关闭状态（正常）"""
        return self.state == CircuitState.CLOSED
    
    @property
    def is_open(self) -> bool:
        """是否处于打开状态（熔断）"""
        return self.state == CircuitState.OPEN
    
    @property
    def is_half_open(self) -> bool:
        """是否处于半开状态"""
        return self.state == CircuitState.HALF_OPEN
    
    def record_success(self):
        """记录一次成功调用"""
        if self._state == CircuitState.HALF_OPEN:
            # 半开状态下成功，恢复到关闭状态
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._half_open_calls = 0
        elif self._state == CircuitState.CLOSED:
            # 关闭状态下成功，重置失败计数
            self._failure_count = 0
    
    def record_failure(self):
        """记录一次失败调用"""
        self._failure_count += 1
        self._last_failure_time = time.time()
        
        if self._state == CircuitState.HALF_OPEN:
            # 半开状态下失败，回到打开状态
            self._state = CircuitState.OPEN
        elif self._state == CircuitState.CLOSED:
            # 关闭状态下，检查是否达到阈值
            if self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN
    
    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        通过熔断器执行函数调用
        
        Args:
            func: 要执行的异步函数
            *args: 函数位置参数
            **kwargs: 函数关键字参数
            
        Returns:
            函数执行结果
            
        Raises:
            CircuitBreakerError: 熔断器打开时拒绝请求
        """
        state = self.state
        
        if state == CircuitState.OPEN:
            raise CircuitBreakerError(
                f"Circuit breaker '{self.name}' is OPEN. "
                f"Request rejected. Retry after {self.recovery_timeout}s."
            )
        
        if state == CircuitState.HALF_OPEN:
            # 半开状态下限制调用次数
            if self._half_open_calls >= self.half_open_max_calls:
                raise CircuitBreakerError(
                    f"Circuit breaker '{self.name}' is HALF_OPEN. "
                    f"Max probe calls reached."
                )
            self._half_open_calls += 1
        
        try:
            # 执行实际调用
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)
            
            self.record_success()
            return result
            
        except Exception as e:
            self.record_failure()
            raise
    
    def reset(self):
        """手动重置熔断器"""
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time = None
        self._half_open_calls = 0
    
    def get_stats(self) -> dict:
        """获取熔断器统计信息"""
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self._failure_count,
            "failure_threshold": self.failure_threshold,
            "recovery_timeout": self.recovery_timeout,
            "last_failure_time": self._last_failure_time,
        }
