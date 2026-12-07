# toygpt

用两个合成任务探索模型架构：每次重新生成的图检验上下文检索与多跳组合；固定的随机事实表检验权重记忆。没有语料下载、分词器或训练框架，运行依赖只有 PyTorch。

实现分为四个文件，方便直接修改：

| 文件 | 修改位置 |
| --- | --- |
| [tasks.py](tasks.py) | 数据生成、事实表、终点猜测基线 |
| [mixers.py](mixers.py) | full / SWA / GDN / KDA / GDN2 / DeltaProduct |
| [model.py](model.py) | 输入嵌入、Loop、dense / MoE、参数统计 |
| [train.py](train.py) | 训练、评测、对照实验、保存结果 |
| [test_toygpt.py](test_toygpt.py) | 公式与梯度、因果性、padding、共享权重、路由和学习检查 |

## 运行

Python 3.10+。下面安装 CPU 版 PyTorch；已有环境也可以直接安装 `requirements.txt`。

```bash
uv venv
uv pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
source .venv/bin/activate

python -m unittest -v
python train.py --task facts --facts 512 --steps 400 --out runs/facts-small
python train.py --task links --no-causal --out runs/links-set
```

默认宽度 64、4 个头、2 层 core，前后各 1 层 full attention；模型权重约 0.8 MiB。默认在 CPU 上使用一个线程，物理 batch 为 16，累积 8 次梯度再更新，有效 batch 为 128。

**实验按顺序运行。** `--suite` 也逐个训练模型。权重文件大小不等于进程内存：PyTorch、梯度、优化器和中间激活都占 RAM。增加 Loop 次数会增加激活内存。

进一步降低内存时，保留有效 batch，减小物理 batch：

```bash
python train.py --batch-size 4 --accumulation 32 --width 32 --heads 2
```

`--steps` 是优化器更新次数。`batch-size × accumulation × steps` 才是训练样本总数。较小的物理 batch 会增加 Python 调用开销；增大宽度、深度或循环次数后，先用 `--steps 2 --accumulation 1 --eval-size 16` 检查资源开销。

本机串行验证结果如下：Xeon 8255C、单线程、Python 3.14、PyTorch 2.15 CPU，使用默认配置和 seed 0。峰值 RSS 包含 PyTorch 本身；时间只统计训练。三次运行保存在 `runs/cpu-*`。

| 验证 | 准确率 | 训练时间 | 峰值 RSS |
| --- | --- | --- | --- |
| 2,048 条随机事实 | seen 100%，unseen 9.0% | 约 50 秒 | 341 MiB |
| 双向 full，新图 | 1–4 跳 99.9%，5–8 跳 30.0% | 约 83 秒 | 347 MiB |
| 因果 full，新图 | 1–4 跳 88.0%，5–8 跳 17.5% | 约 85 秒 | 347 MiB |

这些是功能与资源验证。事实的随机预测基线为 6.25%，unseen 共 256 条；图的 5–8 跳终点猜测基线约为 35.7%。架构结论应使用相同协议、多个随机种子和充分训练的对照实验。14 项语义测试，以及全部预设、组合训练和检查点重新加载也已通过。

## 两个任务与评测协议

**Links**：将所有节点随机重命名，组成互不相交的链，打乱边的顺序。每条边用一个 token 表示，最后一个 token 给出目标链的起点，要求回答该链终点。训练图在线生成；评测使用独立随机种子的固定新图，按跳数分别报告准确率。没有绝对位置编码。

| 协议 | 命令 | 含义 |
| --- | --- | --- |
| 因果，默认 | `python train.py --task links` | 所有模块只能读取当前和之前的有效 token，用于比较 full、SWA 和递归模块 |
| 博客的集合协议 | `python train.py --task links --no-causal --mixers full` | 双向 full attention，边的排列不改变答案，用于探索 Loop 的并行指针跳跃能力 |

这两个协议的分数应分开比较。递归模块要求因果协议；SWA 即使双向也依赖边的排列，因此双向 SWA 不具备集合的不变性。递归模块内部的时间顺序和短卷积本身也是架构归纳偏置。

默认训练 1–4 跳，评测 1–8 跳。`id` 是训练跳数范围内的新图，`ood` 是更长的链；两者都没有见过评测图。`reach90` 要求从第 1 跳开始连续达到 90%，缺失的跳数不能跳过。

图任务仍有一个构造偏差：链越长，剩余干扰链越少。结果包含 `terminal_guess_accuracy`，表示完全忽略查询、仅在可见终点中均匀猜测的期望准确率。不要把长链上的准确率回升直接解释为推理更强。研究较长的链时，应相应增大 `--symbols`。

**Facts**：由 `--data-seed` 固定生成不重复的 subject，每个 subject 有 `--slots` 个符号，答案是独立均匀随机符号。输入只给 subject，答案不会出现在上下文中。subject 的槽位有不同嵌入，最后加一个查询 token。

- `seen`：遍历全部训练事实，衡量权重记忆。
- `unseen`：subject 与训练集不相交，答案独立随机，作为泄漏对照。预期接近 `1 / symbols`，不能从训练事实推断答案。
- `correct_facts`：回答正确的事实数，包含猜中的部分。
- `chance_corrected_facts_estimate`：扣除随机猜测的粗略估计，不代表逐条证明已经记住。
- `bits_per_parameter_nll`：`facts × max(0, log2(symbols) − seen_loss / ln(2)) / parameters`，表示相对均匀预测恢复的信息量估计。

这个任务测的是训练后保存在权重里的记忆容量。测持续训练后的遗忘，需要额外设计分阶段训练。比较容量时要增大事实表并训练到趋于稳定；把很小的表全部记住只能验证实现能学习。

## 架构实验

网络是 `prelude → core × loops → coda`。prelude/coda 使用 full attention；`--layers` 仅指实际存储的 core 层数，`--mixers` 在 core 内循环排列。每次 Loop 复用同一组参数，隐藏状态继续流动；递归注意力的时间状态在每次层调用时从零开始，不跨样本或 Loop 偷带缓存。

```bash
# 三组对照：相同参数量的浅层/Loop，以及相同执行深度的独立深层。
python train.py --suite loop --no-causal --out runs/loop

# 每一层都由指定 pattern 构成；去掉外侧 full，得到纯 GDN。
python train.py --mixers gdn --prelude 0 --coda 0

# core 为 [GDN, full]，重复执行 3 次；外侧 full 各执行一次。
python train.py --mixers gdn,full --layers 2 --loops 3

# [SWA, SWA, SWA, full]；窗口包括当前 token，按有效 token 计数。
python train.py --mixers swa,swa,swa,full --layers 4 --window 4

# 其它混合模式；所有模块都可以和 Loop、MoE 组合。
python train.py --mixers kda,full
python train.py --mixers gdn2,full
python train.py --mixers deltaproduct,full --delta-rank 2

# 全部纯模块与四种递归+full 混合；此 suite 自动去掉 prelude/coda。
python train.py --suite mixers --steps 2 --accumulation 1 --eval-size 16

# 真正执行 top-k 专家分派；无 token 丢弃，带负载均衡辅助损失。
python train.py --experts 4 --top-k 2 --mixers gdn,full --loops 2
python train.py --task facts --suite moe --out runs/moe

# 训练时随机循环次数，推理时在同一批评测样本上改变次数。
python train.py --no-causal --loop-range 1 4 --eval-loops 1 2 4 8
```

`--suite loop` 固定为：`layers × 1`、`layers × 4`、`4*layers × 1`。`--suite moe` 比较 1、4、8 个专家，保留每个专家的宽度；因此总参数量不同。每个 suite 内使用相同的事实表、训练采样种子与评测图。跨随机种子验证时，分别运行 `--seed 0`、`--seed 1` 等；`--data-seed` 独立控制固定数据。

Loop 默认直接把上一轮输出交给下一轮。`--carry inject` 每轮重新注入 prelude 的输出；`--carry gated` 通过可学习的门插值更新，并归一化反馈。额外的推理循环不保证提升，必须查看 `--eval-loops` 的实测结果。

若想快速检查记忆容量对照，可以从更小的网络开始，再逐步增加步数和事实数量：

```bash
python train.py --task facts --suite loop --width 32 --heads 2 \
  --layers 1 --prelude 0 --coda 0 --facts 8192 --steps 4000 \
  --out runs/memory-capacity
```

## 结果与修改

每个实验写出 `model.pt`、`metrics.jsonl` 和 `result.json`；suite 另外写 `comparison.csv`。指定的输出目录必须不存在，避免覆盖旧实验。

`result.json` 包含完整配置、Python/PyTorch 版本、总参数量、激活参数估计、存储层数、执行层数、权重大小、训练时间、吞吐和逐跳/逐循环评测。吞吐按有效输入 token 计数。参数使用次数是估计值，不是 FLOPs；MoE 的激活参数也不等于整个 batch 或所有循环实际访问的唯一参数数。结论应同时检查参数量、执行深度、训练样本数与实际耗时。

重新评测保存的模型，不再训练：

```bash
python train.py --load runs/links-set/model.pt --eval-loops 1 2 4 \
  --eval-hops 1 2 3 4 5 6 7 8 --out runs/links-reeval
```

加载时使用 checkpoint 内的任务和模型配置；运行设备、评测 batch、跳数和循环次数使用命令行设置。事实表本身也保存在 checkpoint 中。这个入口用于评测，不恢复优化器继续训练。

增加 mixer 时，在 `mixers.py` 实现 `forward(x, valid)` 并注册到 `MIXERS` / `make_mixer`；其余训练与评测无需更改。输入是 `[batch, time, width]`，`valid` 是有效 token 掩码。新增任务时，参考 `tasks.py` 的输入字典和 `ToyGPT.embed()`。

线性模块使用可反向传播的逐 token PyTorch 递归，保留 L2 归一化、因果短卷积、衰减门、输出门和按头归一化。GDN 使用按头标量衰减，KDA 使用按 key 通道衰减，GDN2 进一步分离按 key 通道擦除与按 value 通道写入；DeltaProduct 对每个 token 连续执行多次独立的 delta 更新。

这是用于机制比较的小型实现：key/value 维度相同，门使用直接线性投影；未照搬官方大模型的维度扩展、低秩门投影、GVA、缓存和融合内核。SWA 使用显式局部掩码，也没有稀疏 kernel。这里的耗时适合判断本项目的实验成本，不能用于评价这些架构的生产性能。

参考来源：[原博客](https://huggingface.co/spaces/dlouapre/looped-transformers)、[博客完整脚本所在 MDX](https://huggingface.co/spaces/dlouapre/looped-transformers/blob/main/app/src/content/chapters/post.mdx)、[nanoGPT](https://github.com/karpathy/nanoGPT/blob/master/model.py)。递归公式核对了 FLA 的 [GDN](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py)、[KDA](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/naive.py)、[GDN2](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gdn2/naive.py) 和 [DeltaProduct](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_product/naive.py) 参考实现；运行不依赖 FLA、CUDA 或 Triton。
