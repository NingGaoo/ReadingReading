---
title: "动手学深度学习：GPU 并行与多 GPU 训练"
slug: "d2l-gpu-parallel-training"
source: "https://zh.d2l.ai/chapter_computational-performance/index.html"
course: "动手学深度学习"
instructor: "李沐"
language: "zh-CN"
topics:
  - "GPU"
  - "PyTorch"
  - "数据并行"
  - "分布式训练"
  - "参数服务器"
status: "read"
read_date: "2026-07-30"
draft: false
---

# 一句话总结

多 GPU 训练的主线并不复杂：**复制模型、切分小批量、各卡独立计算梯度、聚合梯度、同步更新参数**；真正决定扩展效率的，是能否让计算、数据传输和梯度通信尽量重叠，并避免某一设备或链路成为瓶颈。

> 本笔记提炼《动手学深度学习》“自动并行”“多 GPU 训练”“多 GPU 的简洁实现”和“参数服务器”四节的 PyTorch 内容。教材中的手写同步与 `nn.DataParallel` 代码有很强的教学价值；实际项目中，PyTorch 当前更推荐 `DistributedDataParallel`（DDP）。

# 1. 先建立整体认识

假设一台机器有 \(k\) 块 GPU，最常见的**同步数据并行**过程是：

1. 每块 GPU 保存一份完整且初始值相同的模型；
2. 将一个全局小批量沿 batch 维切成 \(k\) 份；
3. 每块 GPU 对自己的数据分片执行前向传播和反向传播；
4. 对各卡的局部梯度做求和或求平均；
5. 各卡使用相同的聚合梯度更新参数，因此模型副本继续保持一致。

设第 \(j\) 块 GPU 上的局部损失为 \(L_j\)，则全局梯度可写为

\[
g=\sum_{j=1}^{k}\nabla_\theta L_j
\]

如果局部损失使用 `sum`，更新时再除以**全局 batch size**，就与对整个小批量取平均损失等价。框架也常在通信过程中直接对梯度求平均；两种约定都可以，关键是不要重复除以 GPU 数量。

**数据并行提高的是吞吐量，不会减少每块 GPU 上保存完整模型所需的显存。** 如果单卡放不下模型，需要参数分片、张量并行、流水线并行或 FSDP 等其他方案。

# 2. 自动并行：异步执行与正确计时

## 2.1 CUDA 操作默认异步提交

Python 发出 CUDA 操作后通常会立即返回，GPU 在后台执行。两个没有数据依赖、且位于不同 GPU 上的任务可以并行运行，框架会根据计算图维护必要的依赖关系。

下面的代码在两块 GPU 上分别提交矩阵乘法：

```python
import torch

devices = [torch.device("cuda:0"), torch.device("cuda:1")]

def run(x):
    return [x.mm(x) for _ in range(50)]

x_gpu0 = torch.rand((4000, 4000), device=devices[0])
x_gpu1 = torch.rand((4000, 4000), device=devices[1])

# 预热：排除首次初始化、内核加载和缓存建立等影响
run(x_gpu0)
run(x_gpu1)
torch.cuda.synchronize(devices[0])
torch.cuda.synchronize(devices[1])

# 两个任务之间没有同步点，能够在两块 GPU 上重叠执行
run(x_gpu0)
run(x_gpu1)
torch.cuda.synchronize()  # 只在真正需要结果或停止计时时同步
```

这里最重要的是：

- **张量所在的设备决定操作在哪块 GPU 上执行**；
- `run(x_gpu0)` 返回，不代表矩阵乘法已经执行完；
- 两次 `run` 之间没有依赖和同步点，所以两块 GPU 可以同时工作；
- `torch.cuda.synchronize(device)` 会等待指定设备上所有 CUDA 流此前提交的任务完成。

## 2.2 基准测试必须显式同步

直接用 CPU 计时器包住 CUDA 调用，测到的往往只是“提交任务”的时间。一个可靠的简化计时方式是：

```python
import time
import torch

def benchmark_cuda(fn, device):
    fn()  # 预热
    torch.cuda.synchronize(device)

    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return result, elapsed

_, seconds = benchmark_cuda(lambda: run(x_gpu0), devices[0])
print(f"{seconds:.4f} s")
```

也可以使用 CUDA Event，它记录的是 GPU 时间：

```python
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()
y = run(x_gpu0)
end.record()
end.synchronize()

print(f"{start.elapsed_time(end):.3f} ms")
```

**预热和同步缺一不可**：不预热会混入一次性初始化开销，不同步则会低估真实执行时间。

## 2.3 让计算与通信重叠

训练时，某些梯度会比其他梯度更早算完。如果等全部反向传播结束后才开始传输，GPU 计算单元与 PCIe/NVLink/网络链路会轮流空闲。更高效的方式是：

```text
计算梯度 g[i] ───────────────┐
                            ├─> 通信 g[i]
计算梯度 g[i-1] ─> 通信 g[i-1]
```

即在计算 `g[i]` 的同时传输已经就绪的 `g[i-1]`。现代分布式框架会把梯度分桶，并尝试让反向计算与梯度归约重叠。

CPU 到 GPU 的传输也可采用同样思路：

```python
from torch.utils.data import DataLoader

loader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
)

for X, y in loader:
    X = X.to("cuda:0", non_blocking=True)
    y = y.to("cuda:0", non_blocking=True)
```

其中：

- `pin_memory=True` 让 DataLoader 将 batch 放入**页锁定内存**；
- `non_blocking=True` 允许主机在条件满足时不等待拷贝结束；
- 二者配合，才更有机会把主机到 GPU 的传输与计算重叠。

**异步不等于没有依赖。** 在 CPU 或其他 CUDA 流使用传输结果前，仍要由事件、流依赖或显式同步保证数据已经就绪；过度使用页锁定内存也会占用宝贵的系统内存。

# 3. 手写多 GPU 数据并行

手写版本不适合作为高性能生产实现，但它把框架隐藏的四个核心动作展示得很清楚：**参数复制、数据分发、梯度聚合、同步更新**。

## 3.1 将参数复制到每块 GPU

```python
def copy_params_to_device(params, device):
    """复制参数，并让副本成为可求梯度的叶子张量。"""
    return [
        p.detach().to(device).requires_grad_()
        for p in params
    ]

devices = [torch.device("cuda:0"), torch.device("cuda:1")]
device_params = [
    copy_params_to_device(params, device)
    for device in devices
]
```

`detach()` 切断原参数的计算图，`to(device)` 完成设备复制，`requires_grad_()` 让每个副本能够独立保存本地梯度。**所有副本必须从同一组初始参数复制**，否则即使后续梯度相同，各卡参数也不会自动变成一致。

## 3.2 切分一个小批量

```python
def split_batch(X, y, devices):
    """沿 batch 维切分数据，并把每份移动到对应设备。"""
    assert X.shape[0] == y.shape[0]
    X_shards = torch.chunk(X, len(devices), dim=0)
    y_shards = torch.chunk(y, len(devices), dim=0)
    return (
        [part.to(device) for part, device in zip(X_shards, devices)],
        [part.to(device) for part, device in zip(y_shards, devices)],
    )
```

实际训练中应尽量让每块 GPU 获得相近数量的样本。**全局 batch size 最好不小于 GPU 数量**；为了让各卡工作量完全一致，通常还会令其能被 GPU 数量整除。

## 3.3 教学版 `all-reduce`

```python
@torch.no_grad()
def allreduce_sum(tensors):
    """在 GPU 0 求和，再把结果广播回所有 GPU。"""
    target = tensors[0]
    for tensor in tensors[1:]:
        target.add_(tensor.to(target.device))
    for tensor in tensors[1:]:
        tensor.copy_(target.to(tensor.device))
```

输入 `tensors` 是同一个参数在不同 GPU 上的梯度。函数先把其他梯度复制到第 0 块 GPU 并求和，再把结果广播回去。

这段代码适合帮助理解，却存在明显瓶颈：

- GPU 0 承担全部聚合工作；
- 发生多次显式跨卡复制；
- 没有梯度分桶，也没有让通信与反向计算重叠；
- 没有根据硬件拓扑选择更好的通信路径。

生产实现应交给 NCCL 和 DDP 等经过优化的通信组件。

## 3.4 完整的单批次训练逻辑

下面假设 `model_fn(X, params)` 是函数式模型，`loss_fn` 返回每个样本的损失：

```python
def train_batch(
    X, y, device_params, devices, lr, model_fn, loss_fn
):
    X_shards, y_shards = split_batch(X, y, devices)

    # 1. 各卡独立执行前向和反向传播
    losses = [
        loss_fn(model_fn(X_i, params_i), y_i).sum()
        for X_i, y_i, params_i in zip(
            X_shards, y_shards, device_params
        )
    ]
    for loss in losses:
        loss.backward()

    # 2. 对同一参数的各卡梯度求和，并广播回所有卡
    for param_index in range(len(device_params[0])):
        grads = [
            replica[param_index].grad
            for replica in device_params
        ]
        allreduce_sum(grads)

    # 3. 所有副本执行完全相同的 SGD 更新
    global_batch_size = X.shape[0]
    with torch.no_grad():
        for replica in device_params:
            for param in replica:
                param -= lr * param.grad / global_batch_size
                param.grad.zero_()
```

关键细节是：

- 每个局部损失使用 `.sum()`，聚合后再除以**全局** batch size；
- 同一参数的梯度按参数索引归约；
- 所有副本都收到相同梯度并执行相同更新，所以参数保持一致；
- `zero_grad` 必不可少，否则下一批次会继续累加旧梯度。

# 4. `nn.DataParallel`：教材中的简洁实现

`DataParallel` 把手写版本封装成四步：

1. 把模型复制到多块 GPU；
2. 沿 batch 维自动切分输入；
3. 各副本并行完成前向和反向传播；
4. 将梯度汇总到主设备上的原始模块。

保留教材思路并补齐设备与数据加载细节后，一个简洁训练循环如下：

```python
import torch
from torch import nn
from torch.utils.data import DataLoader

def train_data_parallel(
    net,
    train_dataset,
    num_gpus=2,
    batch_size=512,
    lr=0.2,
    num_epochs=10,
):
    if torch.cuda.device_count() < num_gpus:
        raise RuntimeError(f"至少需要 {num_gpus} 块 CUDA GPU")

    device_ids = list(range(num_gpus))
    primary_device = torch.device(f"cuda:{device_ids[0]}")

    def init_weights(module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(module.weight, std=0.01)

    net.apply(init_weights)
    net = net.to(primary_device)
    net = nn.DataParallel(net, device_ids=device_ids)

    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        net.train()
        for X, y in loader:
            X = X.to(primary_device, non_blocking=True)
            y = y.to(primary_device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(X), y)
            loss.backward()
            optimizer.step()

    return net
```

这里最值得记住的是：

- **原模型参数和 buffer 必须先位于 `device_ids[0]`**；
- 输入先放到主设备，`DataParallel` 再负责切分与分发；
- batch size 应明显大于 GPU 数量，否则切分和复制开销会盖过并行收益；
- `optimizer` 应接收包装后的 `net.parameters()`。

教材用 1 块 GPU 时采用 `batch_size=256, lr=0.1`，2 块 GPU 时采用 `batch_size=512, lr=0.2`，展示了常见的**线性学习率缩放**思路。不过这只是经验法则；batch 变大后是否能等比例提高学习率，还取决于优化器、归一化、预热策略和任务本身。

# 5. 现代项目优先使用 DDP

PyTorch 官方当前建议：即使只有一台机器，绝大多数多 GPU 训练也优先使用 `DistributedDataParallel`。两者的核心区别是：

| 项目 | `DataParallel` | `DistributedDataParallel` |
| --- | --- | --- |
| 执行方式 | 单进程、多线程 | **一块 GPU 一个进程** |
| 梯度同步 | 汇总到主设备 | 通常通过 NCCL `all-reduce` |
| Python GIL 影响 | 更明显 | 较小 |
| 多机支持 | 不支持 | **支持** |
| 性能与扩展性 | 较弱 | **通常更好** |

DDP 不会自动替你切分数据，因此必须配合 `DistributedSampler`：

```python
# train_ddp.py
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

def main(model, train_dataset, epochs=10):
    dist.init_process_group(backend="nccl")

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    model = model.to(device)
    model = DDP(model, device_ids=[local_rank])

    sampler = DistributedSampler(
        train_dataset,
        shuffle=True,
    )
    loader = DataLoader(
        train_dataset,
        batch_size=256,       # 每个进程的 batch size
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
    )

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(epochs):
        sampler.set_epoch(epoch)  # 让各轮的确定性洗牌结果不同
        model.train()

        for X, y in loader:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(X), y)
            loss.backward()       # DDP 在反向传播中同步梯度
            optimizer.step()

    dist.destroy_process_group()
```

两块 GPU 的单机启动命令：

```bash
torchrun --standalone --nproc-per-node=2 train_ddp.py
```

注意 `DataLoader(batch_size=256)` 是**每个进程**的 batch size；两块 GPU 时，全局 batch size 是 `256 × 2 = 512`。DDP 在各进程间同步梯度，但每个进程保留自己的优化器，并执行相同的参数更新。

# 6. 参数服务器、环同步与多机训练

## 6.1 为什么通信拓扑很重要

GPU 计算、GPU 间互连、GPU 到 CPU 的 PCIe，以及机器间网络的带宽可能相差一个数量级。相同的“把所有梯度加起来”这一数学操作，选择不同通信路径，耗时可能完全不同。

最朴素的集中式方案是：

```text
各 GPU 计算局部梯度
        ↓
梯度全部发送到 GPU 0 或中央服务器
        ↓
聚合并更新参数
        ↓
把新参数广播给所有工作节点
```

它容易理解，但中心节点的计算和带宽会成为瓶颈。改进思路包括：

- 把参数和梯度切成多块，在多块 GPU 或多个参数服务器上并行聚合；
- 梯度一旦就绪就开始通信，让通信与反向传播重叠；
- 根据 NVLink、PCIe、网卡和交换机拓扑选择通信路径。

## 6.2 环形 `all-reduce`

环同步将 \(n\) 个设备连成逻辑环，并把梯度切成 \(n\) 个块。每个设备同时发送一个块并接收另一个块，典型实现包含：

1. **reduce-scatter**：各块沿环传递并累加，最终每个设备拥有一个完整聚合后的块；
2. **all-gather**：各设备继续沿环交换聚合块，最终每个设备都得到完整结果。

与“所有数据汇聚到一个中心”相比，环形方案能让所有链路持续工作，避免中心节点成为唯一热点。理想大消息模型下，每个设备大约传输

\[
2\frac{n-1}{n}S
\]

的数据，其中 \(S\) 是完整梯度大小；当 \(n\) 增大时，它趋近于 \(2S\)，而不是随设备数线性增长。实际性能还受消息延迟、梯度分桶、拓扑和链路竞争影响。

**环同步不是一种不同的优化算法，它只是实现聚合通信的一种路径设计。** 最佳拓扑依赖具体硬件，不能机械地认为环一定优于树。

## 6.3 多机参数服务器

经典同步参数服务器可以抽象为：

- `push(key, value)`：工作节点把某个参数键对应的梯度发送到公共存储并参与聚合；
- `pull(key)`：工作节点取得该键对应的聚合梯度或更新后的参数。

若共有 \(m\) 个工作节点、1 个中央参数服务器，中央服务器的带宽开销会随 \(m\) 增长。把参数分片到 \(n\) 个服务器后，每台服务器只负责约 \(1/n\) 的参数，理想聚合压力可降为原来的 \(1/n\)。

教材中的参数服务器主要用于解释**通信、存储与同步的系统设计**。现代 PyTorch DDP 的典型梯度同步走集体通信 `all-reduce`，并不要求一个经典的中央参数服务器；两者不要混为一谈。

# 7. 性能与正确性检查清单

## 正确性

- **所有模型副本必须从相同参数开始**；
- 每个训练样本只应由一个数据并行进程处理，DDP 使用 `DistributedSampler`；
- 明确梯度究竟是求和还是求平均，避免重复缩放；
- DDP 每轮调用 `sampler.set_epoch(epoch)`；
- 保存 DDP 模型时通常保存 `model.module.state_dict()`，加载时为每个进程设置正确的 `map_location`；
- 不要在包装 DDP 后再增删模型参数；
- 多卡下普通 BatchNorm 使用的是每卡局部统计量；若确实需要全局统计，应评估 `SyncBatchNorm`。

## 性能

- 使用足够大的每卡 batch，避免调度和通信开销占主导；
- DataLoader 可结合 `num_workers`、`pin_memory=True` 和 `.to(..., non_blocking=True)`；
- 计时时先预热，并在计时边界同步；
- 优先减少 CPU↔GPU 往返，避免在训练循环里频繁 `.item()`；
- 让梯度通信与反向计算重叠；
- 优先使用 DDP/NCCL，不要用 Python 循环手写生产级 `all-reduce`；
- 关注**吞吐量、扩展效率和显存**，不要只看单步耗时。

若单卡吞吐量为 \(T_1\)，\(k\) 卡总吞吐量为 \(T_k\)，常用扩展效率是

\[
\text{scaling efficiency}=\frac{T_k}{kT_1}
\]

多一块 GPU 并不必然带来一倍加速。当模型计算量太小、batch 太小、通信太慢或数据加载跟不上时，扩展效率会明显下降。

# 8. 最终记忆版

1. **CUDA 默认异步；正确计时必须预热并同步。**
2. **数据并行 = 模型复制 + 数据切分 + 局部反传 + 梯度聚合 + 同步更新。**
3. **计算和通信应尽量重叠，而不是串行等待。**
4. `DataParallel` 适合理解高级 API 如何封装多卡流程，**实际项目优先 DDP**。
5. 多 GPU 增大的是吞吐能力，不会让完整模型自动变得更省单卡显存。
6. 分布式性能既是算法问题，也是硬件拓扑、带宽、延迟和调度问题。

# 参考资料

- [动手学深度学习 12.3：自动并行](https://zh.d2l.ai/chapter_computational-performance/auto-parallelism.html)
- [动手学深度学习 12.5：多 GPU 训练](https://zh.d2l.ai/chapter_computational-performance/multiple-gpus.html)
- [动手学深度学习 12.6：多 GPU 的简洁实现](https://zh.d2l.ai/chapter_computational-performance/multiple-gpus-concise.html)
- [动手学深度学习 12.7：参数服务器](https://zh.d2l.ai/chapter_computational-performance/parameterserver.html)
- [PyTorch：CUDA 语义与异步传输](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [PyTorch：DataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.DataParallel.html)
- [PyTorch：DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
- [PyTorch：DistributedSampler](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler)
