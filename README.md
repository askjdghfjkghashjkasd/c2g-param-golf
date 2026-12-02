# C2G 参数高尔夫 — 极限约束下的字符级语言模型训练

在**参数预算**与**验证集 BPC**两条约束下训练字符级语言模型。纯 numpy 实现，手写反向传播与 Adam，单组实验 6–23 秒（CPU）。

## 结论速览

| 档位 | 参数 | val BPC | 配置 |
|---|---:|---:|---|
| 全局最优 | 19,209 | **2.8532** | C=16, d=8, H=96, dropout 0.05, warmup·cosine, 8000 步 |
| 性价比拐点 | **6,793** | **2.9904** | C=16, d=8, H=32, dropout 0.05, wd 1e-5, warmup·cosine |
| 参数最省 | 1,105 | 3.4687 | C=8, d=8, 输出矩阵绑定 embedding（tie） |

- 目标 T1（BPC ≤ 2.30）：**未达成**，差 0.55
- 目标 T2（≤7,000 参数下 BPC ≤ 3.00）：**达成**（6,793 / 2.9904）

## 目录

```
src/data.py             语料加载、字符词表、连续切分、batch 采样
src/model.py            MLP LM 前向/反向/Adam，count_params()
src/train.py            单配置训练 + 结果落盘 results/<tag>.json
src/run_experiments.py  九组单变量阶梯 + 排行榜
data/tinyshakespeare.txt  语料（1,115,394 字符，随仓库提交以保证字节一致）
results/*.json          每组配置的完整记录（config/参数数/loss 曲线/耗时/等价命令）
docs/方案草案.md         实验前写定的目标线与实验设计
docs/方案设计.md         实验后定稿：系统、阶梯结果、发散诊断、前沿、目标判定
docs/AI日志.md           与 AI 协作的逐轮记录（含被否决的提议）
docs/AAR.md              复盘：对/错/根因/下次怎么改
```

## 复现

```bash
pip install numpy          # 唯一依赖

# 九组阶梯（约 70 秒）
python src/run_experiments.py --steps 4000

# 单组，最优配置
python src/train.py --tag F2 --ctx 16 --d 8 --hidden 96 --steps 8000 \
    --batch 128 --lr 0.005 --dropout 0.05 --schedule warmup_cosine

# 高尔夫档
python src/train.py --tag F3_golf_h32 --ctx 16 --d 8 --hidden 32 --steps 8000 \
    --batch 128 --lr 0.005 --dropout 0.05 --wd 1e-5 --schedule warmup_cosine
```

参数说明：`--ctx` 上下文长度，`--d` 嵌入维度，`--hidden` 隐层维度，`--tie` 绑定输入输出矩阵（要求 hidden=d），`--schedule const|cosine|warmup_cosine`。

## 关键发现

**正则强度不能脱离学习率单独讨论。** 三组配置（E3/E7/E8）在 dropout/wd 配 lr=0.01 的 Adam 下全部发散（BPC 4.95–11.34）。机制：inverted dropout 把激活放大 1/(1-p)，Adam 的自适应步长再按梯度幅值归一化，有效步长被乘性放大，权重进 tanh 饱和区、梯度消失。把 lr 降到 0.005 并加 warmup 后，同样的 dropout 0.05 不再发散且带来收益（F2 为新最优）。

**宽度不是瓶颈，上下文才是。** 隐层 64→128 花掉 +8,320 参数换来 +0.097 BPC（更差）；上下文 8→16 花掉 +4,096 参数换来 −0.099 BPC。

**省参数要砍最大项。** 输出矩阵占 E0 总参数的 47%（4,225/8,905），绑定 embedding 后参数降到 1,105，BPC 只退 0.34。

## 已知局限

- 未使用独立 test split，2.8532 带有在同一验证集上选型 13 次的选择偏差，真实泛化不会更好。
- 未使用 GPU（环境无 torch）。BPC 2.30 需要更长上下文与 ≥5 万步，本预算下达不到。
- 手写反向传播已用逐层手算参数数与 loss 单调下降间接验证，未做数值梯度检查。
