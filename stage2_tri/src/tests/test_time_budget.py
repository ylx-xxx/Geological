"""计时上限语义测试：0 表示不设上限，不触发任何计时退出。

运行：python -B -m unittest discover -s tests -p 'test_time_budget.py' -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_l4s_qz.time_budget import time_limit_reached  # noqa: E402


class TimeLimitTest(unittest.TestCase):
    def test_zero_never_stops(self):
        # 0 = 无限时：即使耗时远超任何历史预算也不退出
        self.assertFalse(time_limit_reached(0, 0.0))
        self.assertFalse(time_limit_reached(0, 3600.0))
        self.assertFalse(time_limit_reached(0, 1e9))

    def test_positive_limit_still_works(self):
        # 正数上限仍按原语义生效，供将来需要时使用
        self.assertFalse(time_limit_reached(3600, 3599.9))
        self.assertTrue(time_limit_reached(3600, 3600.0))
        self.assertTrue(time_limit_reached(3600, 3601.0))

    def test_small_positive_limit(self):
        self.assertFalse(time_limit_reached(1, 0.999))
        self.assertTrue(time_limit_reached(1, 1.0))


if __name__ == "__main__":
    unittest.main()
