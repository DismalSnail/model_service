
import time

# 雪花算法生成器
class SnowflakeGenerator:
    def __init__(self, datacenter_id, machine_id) -> object:
        self.datacenter_id = datacenter_id
        self.machine_id = machine_id
        self.sequence = 0
        self.last_timestamp = -1

        # 参数校验
        assert 0 <= self.datacenter_id < 32, "datacenter_id must be between 0 and 31"
        assert 0 <= self.machine_id < 32, "machine_id must be between 0 and 31"

    def _get_timestamp(self):
        return int(time.time() * 1000)

    def _wait_next_millis(self, last_timestamp):
        timestamp = self._get_timestamp()
        while timestamp <= last_timestamp:
            timestamp = self._get_timestamp()
        return timestamp

    def generate_id(self):
        timestamp = self._get_timestamp()

        if timestamp < self.last_timestamp:
            raise Exception("Clock moved backwards. Refusing to generate id")

        if timestamp == self.last_timestamp:
            self.sequence = (self.sequence + 1) & 4095
            if self.sequence == 0:
                timestamp = self._wait_next_millis(self.last_timestamp)
        else:
            self.sequence = 0

        self.last_timestamp = timestamp

        # 组合ID
        new_id = ((timestamp - 1609459200000) << 22) | \
                 (self.datacenter_id << 17) | \
                 (self.machine_id << 12) | \
                 self.sequence
        return new_id

# 示例使用
if __name__ == "__main__":
    generator = SnowflakeGenerator(datacenter_id=1, machine_id=1)
    for _ in range(10):
        print(generator.generate_id())
