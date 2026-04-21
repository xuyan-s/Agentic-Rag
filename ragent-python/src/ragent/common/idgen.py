"""
Snowflake 分布式 ID 生成器

职责：
- 生成全局唯一的 64 位整数 ID
- 保证趋势递增（有利于数据库索引）
- 线程安全（使用 threading.Lock）

ID 结构（64 位）：
| 时间戳(42位) | 数据中心ID(5位) | 机器ID(5位) | 序列号(12位) |

特点：
- 时间戳：支持 69 年（从 2010-11-04 开始）
- 数据中心 + 机器：支持 1024 个节点
- 序列号：每毫秒最多生成 4096 个 ID
"""
import time
import threading


class SnowflakeIDGenerator:
    """
    Snowflake ID 生成器
    
    参数：
        worker_id: 机器 ID（0-31）
        datacenter_id: 数据中心 ID（0-31）
    """
    def __init__(self, worker_id: int = 0, datacenter_id: int = 0):
        self.worker_id = worker_id
        self.datacenter_id = datacenter_id
        self.sequence = 0  # 当前毫秒内的序列号
        self.last_timestamp = -1  # 上次生成 ID 的时间戳
        self.lock = threading.Lock()  # 线程锁，保证并发安全

        # 纪元时间戳（2010-11-04 09:42:54 UTC）
        self.twepoch = 1288834974657
        # 各部分位数分配
        self.worker_id_bits = 5
        self.datacenter_id_bits = 5
        self.sequence_bits = 12

        # 计算最大值
        self.max_worker_id = -1 ^ (-1 << self.worker_id_bits)
        self.max_datacenter_id = -1 ^ (-1 << self.datacenter_id_bits)
        self.max_sequence = -1 ^ (-1 << self.sequence_bits)

        # 计算位移量
        self.worker_id_shift = self.sequence_bits
        self.datacenter_id_shift = self.sequence_bits + self.worker_id_bits
        self.timestamp_shift = self.sequence_bits + self.worker_id_bits + self.datacenter_id_bits

        # 验证参数范围
        if worker_id > self.max_worker_id or worker_id < 0:
            raise ValueError(f"Worker ID must be between 0 and {self.max_worker_id}")
        if datacenter_id > self.max_datacenter_id or datacenter_id < 0:
            raise ValueError(f"Datacenter ID must be between 0 and {self.max_datacenter_id}")

    def _current_millis(self) -> int:
        """获取当前毫秒级时间戳"""
        return int(time.time() * 1000)

    def generate(self) -> int:
        """
        生成一个新的 Snowflake ID
        
        Returns:
            int: 64 位唯一 ID
        
        Raises:
            RuntimeError: 时钟回拨时抛出异常
        """
        with self.lock:  # 加锁保证线程安全
            timestamp = self._current_millis()

            # 检测时钟回拨
            if timestamp < self.last_timestamp:
                raise RuntimeError(
                    f"Clock moved backwards. Refusing to generate ID for {self.last_timestamp - timestamp}ms"
                )

            # 同一毫秒内，序列号递增
            if timestamp == self.last_timestamp:
                self.sequence = (self.sequence + 1) & self.max_sequence
                # 序列号溢出，等待下一毫秒
                if self.sequence == 0:
                    timestamp = self._wait_next_millis(self.last_timestamp)
            else:
                # 不同毫秒，序列号重置
                self.sequence = 0

            self.last_timestamp = timestamp

            # 组装 64 位 ID
            return (
                ((timestamp - self.twepoch) << self.timestamp_shift)
                | (self.datacenter_id << self.datacenter_id_shift)
                | (self.worker_id << self.worker_id_shift)
                | self.sequence
            )

    def _wait_next_millis(self, last_timestamp: int) -> int:
        """
        等待直到下一毫秒
        
        用于序列号耗尽时阻塞等待
        """
        timestamp = self._current_millis()
        while timestamp <= last_timestamp:
            timestamp = self._current_millis()
        return timestamp


# 全局单例实例（worker_id=0, datacenter_id=0）
id_generator = SnowflakeIDGenerator(worker_id=0, datacenter_id=0)


def generate_id() -> int:
    """
    生成全局唯一 ID 的便捷函数
    
    Returns:
        int: 64 位 Snowflake ID
    """
    return id_generator.generate()
