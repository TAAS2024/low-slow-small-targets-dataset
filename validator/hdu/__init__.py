"""validator/hdu — 训练感知校验器（2026-12-04，14 号笔记 §5 H/D/U 三层）

与旧 V1–V9 的关系：本包**新增**，不修改任何旧文件；旧 V 级仍可单独运行。

  H 层  hard.py      逐样本否决，只管「标签错 / 物理不可能 / 明显伪影」。阈值由真实帧分布标定。
  D 层  critic.py    可训练域判别器 real-vs-syn（目标中心特征）→ 密度比 w = p/(1-p)；
                     批级 KS / MMD 距离；分档缺口报告（喂回生成端配额）。
  U 层  utility.py   任务检测器（下游 A0 / 上一轮检测器）对合成样本的检出置信 → 难度分。
  selector.py        H 过滤后按 D / U / D×U 权重无放回抽样，产出训练子集。

依赖方向：只依赖 numpy / PIL / sklearn / (可选) ultralytics，不 import loop/ 或 experiments/。
"""
from .features import FEATURE_NAMES, target_features  # noqa: F401
from .hard import HardChecker  # noqa: F401
from .critic import DomainCritic, batch_distance  # noqa: F401
from .selector import select  # noqa: F401
