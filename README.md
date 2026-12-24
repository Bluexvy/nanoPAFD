# nanoPAF

单机三卡的 Qwen MoE 推理实验。一个 CPU `LLMEngine` 通过 `spawn` 启动 P、A、F 三个常驻进程。默认后端为 `nvlink`，要求三卡之间都有 NVLink。TP 与 EP 均为 1。

目标权重是 [Qwen/Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B)。按[原始模型配置](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/blob/main/config.json)实现 24 层、2048 隐藏维、16 个 KV 头、60 选 4 和一个独立门控共享专家。路由先对全部专家做 FP32 softmax，取 Top-4 后保留原概率。

| 进程 | 权重和计算 | 拥有的缓存 |
| --- | --- | --- |
| P · GPU 0 | 完整模型做 Prefill，采样第一个 token | 当层 Q、K、V，跨卡写 A 的 KV |
| A · GPU 1 | Decode Attention、Router、残差、LM Head 和采样 | 分页 KV、两块 FFN 输出和 done |
| F · GPU 2 | Routed + Shared Experts，常驻协作网格 | 两块 FFN 输入、ready 和一份工作区 |

本机已完成 CPU 三进程验证和 CUDA 12.6 的 SM80、SM90 编译。**三卡通信、GPU 精度、性能和完整权重推理待实机验证**。本目录不含模型权重。

## 先跑通 CPU 版本

本机 Windows PowerShell 在本目录运行下列命令。脚本使用已安装的 WSL Ubuntu-24.04 和隔离环境 `~/.cache/nanopaf/venv`。

```powershell
.\smoke.ps1
```

也可以在独立 Python 环境安装。先按系统安装 PyTorch，再在项目根目录运行。

```bash
python -m pip install -e '.[test]'
python examples/smoke.py
OMP_NUM_THREADS=1 python -m pytest -q -rs
```

`backend="cpu"` 未传模型路径时使用随机的两层小尺寸 Qwen2MoE，保留 Top-4 和共享专家。CPU 使用共享内存、双槽和 Pipe 做数值对照。示例先跑一个 128 token 的 prompt 到第 2 个生成 token，再跑 48 条独立序列。随机模型的输出 ID 仅供复现。

## 在三卡服务器上构建

使用同一台 Linux 主机，三个进程保持相同的 CUDA 可见设备顺序。需要 SM80 及以上、BF16、CUDA IPC、F 卡支持协作启动、A↔F 支持原生 P2P 原子操作。使用对应驱动的 CUDA PyTorch、NVCC、CMake 3.22+、Triton、FlashAttention 2。推荐使用已有 CUDA PyTorch 环境。

```bash
nvidia-smi topo -m
python -m pip install -e '.[test]' packaging ninja
python -m pip install 'flash-attn>=2.6,<3' --no-build-isolation
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;90"
cmake --build build -j 2
python -c 'from nanopaf.communication.topology import check_nvlink; check_nvlink((0,1,2))'
```

在服务器上从源码重新编译。可按目标卡调整架构。默认读取 `build/libnanopaf.so`，也可通过 `NANOPAF_LIBRARY` 指定路径。Python 通过 ctypes 调用 CUDA C 接口，启动时会核对协议和显存大小。KV 的无拷贝视图依赖 PyTorch 的 `torch._C._construct_storage_from_data_pointer`。拓扑检查把 CUDA 序号按 PCI 地址映射回 `nvidia-smi`，不满足要求会直接报错。

### 验证顺序

前两步无需模型权重。第三步使用本地 Hugging Face 模型目录，需有 `config.json`、原始格式的 safetensors 权重及分片索引。文本生成另需 tokenizer 文件。

```bash
# 1. 单卡，直接比较常驻 MoE 与 PyTorch。单卡并发仅供测试
NANOPAF_GPU_TEST=1 python -m pytest -q tests/test_persistent.py

# 2. 三卡，跨进程远端写 KV、双槽、回传、STOP，另测 FlashAttention
CUDA_VISIBLE_DEVICES=0,1,2 NANOPAF_NVLINK_TEST=1 python -m pytest -q -rs tests/test_nvlink.py tests/test_attention.py

# 3. 真实权重，128 个输入 token，验证前两个贪心 token
MODEL=/models/Qwen1.5-MoE-A2.7B
NANOPAF_CHECKPOINT="$MODEL" python -m pytest -q tests/test_checkpoint.py

# 4. 生成文本
python examples/generate.py "$MODEL" --devices 0 1 2 --prompt 'The capital of France is' --max-tokens 16
```

第三步先跑 PAF，回收进程后用 GPU 0 的完整模型逐步重算，比较贪心 token。BF16 结果接近并列时可能导致选择不同，失败信息会给出 logit 差距。调试 Attention 可加 `--attention torch`，此时仍然走 IPC 和 F 常驻核。

仅 BF16 权重约占 P 26.67 GiB、A 1.92 GiB、F 24.75 GiB。A 的 256-token 页包含全部层 K、V，共 48 MiB。默认 128 页为 6 GiB。需另留空间给 CUDA 上下文、激活、临时张量和框架。可用 `--pages` 调整。

## Python 调用

```python
from nanopaf import LLMEngine, SamplingParams

if __name__ == "__main__":
    params = SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True)
    with LLMEngine("/models/Qwen1.5-MoE-A2.7B", pages=128, microbatch=48) as engine:
        for index, token in engine.stream([list(range(128))], params):
            print(index, token)
        outputs = engine.generate([[100, 101], [200, 201, 202]], params)
```

`stream` 按事件返回输入下标和新 token ID，`generate` 按输入顺序返回生成 ID 列表。一次只处理一个调用。流式迭代器需完整消费，放弃迭代会关闭该引擎以隔离未消费的响应。

## 一个请求从 128 到 130 个 token

1. 引擎先向 A 发 `RESERVE`。A 预留覆盖 `prompt_len + max_tokens - 1` 的物理页。P 收到 token 和 A 的页号。
2. P 用本地 Q、K、V 做因果注意力。每层将旋转后的 K 和原始 V 写进 A 的 IPC 映射。128 个位置合计写入 24 MiB。首 token 的主机读取完成同一 CUDA 流上此前的写入。
3. P 将 `FIRST(y1)` 交给引擎，将 `KV_READY` 交给 A。引擎转发 `SEED(y1)`。A 回 `KV_ACK`，两条消息按任意顺序到达都可以。此时有效 KV 长度为 128。
4. A 以 y1 为输入，位置 128，注意力长度 129。若物理页号为 9，写入槽位 `9 * 256 + 128 = 2432`。每层先写 KV，再查询包含新位置的缓存，避免重复追加。
5. 每层 A 保留残差，将归一化激活、INT32 专家号、BF16 路由概率写入 F。F 计算 routed 和 shared 部分，直接把结果写回 A。A 只加一次残差。
6. A 完成第 24 层后采样 y2。序列共 130 个 token，此时 KV 只有 129 个位置。若请求结束，A 释放预留页。

## 阅读入口

| 文件 | 关注点 |
| --- | --- |
| [llm_engine.py](nanopaf/engine/llm_engine.py) · [scheduler.py](nanopaf/engine/scheduler.py) | 四个队列、批次准入、超时、生命周期 |
| [bootstrap.py](nanopaf/workers/bootstrap.py) · [forward.py](nanopaf/workers/forward.py) | 显存句柄交换、首 token、双微批 Decode |
| [qwen2_moe.py](nanopaf/models/qwen2_moe.py) · [loader.py](nanopaf/models/loader.py) | 按角色分配权重、逐分片加载和参考计算 |
| [attention.py](nanopaf/layers/attention.py) · [store_kvcache.py](nanopaf/layers/store_kvcache.py) | P/A 共用 Attention 与 Triton 写入 |
| [af.py](nanopaf/communication/af.py) · [runtime.cu](csrc/runtime.cu) | 双槽票据、IPC、发送、等待与残差 |
| [protocol.cuh](csrc/protocol.cuh) · [persistent.cu](csrc/moe/persistent.cu) | 数据包、协作网格、代次、PROBE 和 STOP |
| [tile_scheduler.cuh](csrc/scheduler/tile_scheduler.cuh) · [tiles.cuh](csrc/moe/tiles.cuh) | 专家分组、就绪掩码、BF16 WMMA 和 Combine |

## 首版边界

- 整段 Prefill，按批次预留页，同批请求全部就绪后开始 Decode。暂未支持连续加批、Chunked Prefill、Prefix Cache 或跨机部署。
- 每个微批最多 128 行，每批最多两个微批。A 发出两笔独立工作后按序回收。F 一次算一笔，同一条序列的相邻层仍有数据依赖。
- P 的本地专家按 Torch 分组实现，每层读取一次路由计数。GPU 后端 F 的主机只参与启动和退出，逐层调度全部在 GPU 上。A 由 Python 发起算子。
- F 使用 WMMA 的首版实现，尚未进行性能调优。小批量不一定能摊薄网格同步开销。不可根据 CPU 数值验证或离线编译推断 GPU 延迟、带宽与吞吐。
