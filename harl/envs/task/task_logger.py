import numpy as np
from harl.common.base_logger import BaseLogger


class TaskEnvLogger(BaseLogger):
    # 定义任务名称（如环境场景+关键参数）
    def get_task_name(self):
        """重写必要的抽象方法，暂时返回默认任务名，后续可根据环境特性完善"""
        # 可参考其他环境日志类的实现，例如：
        # return f"{self.env_args['scenario']}"  # 示例：基于场景名定义任务名
        return "taskAllocation"  # 临时默认值，待完善