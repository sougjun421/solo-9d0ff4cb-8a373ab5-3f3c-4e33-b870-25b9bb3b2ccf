"""封口质检（Seal QC）双工位并行逻辑回归训练服务。

模块划分：
- config:   环境变量 / 路径配置
- labels:   标签归一化（完好 / 破损 的多种写法）
- imaging:  本地 PNG 读取与灰度均值、方差特征
- model:    逻辑回归（2 个灰度特征 + 偏置）与梯度
- schemas:  FastAPI / Pydantic 请求响应模型
- engine:   会话状态、双工位并行步、原子提交与中断回滚
- samples:  确定性内置 PNG 样例生成（坏图 / 中断场景）
- demo:     /docs 一键试跑的两个内置场景编排
- main:     FastAPI 路由
"""

__version__ = "1.0.0"
