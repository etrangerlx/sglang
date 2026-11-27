# Mini-SGLang 项目介绍

> A **lightweight yet high-performance** inference framework for Large Language Models.
> 项目地址：`sgl-project/mini-sglang` · 许可证：MIT · 语言：Python 3.10+ · 平台：仅 Linux（x86_64 / aarch64）

## 1. 项目概述

Mini-SGLang 是 [SGLang](https://github.com/sgl-project/sglang) 的**紧凑实现**，用约 5,000 行 Python 代码复刻了现代 LLM 推理服务系统的核心机制。它有两个定位：

1. **可用的推理引擎**：提供 OpenAI 兼容的 HTTP API、交互式 Shell、离线/在线 Benchmark；
2. **透明的参考实现**：代码规模小、模块边界清晰、全量类型标注，方便研究者与开发者阅读、修改和做消融实验。

它不是一个玩具项目：Radix Cache、Chunked Prefill、Overlap Scheduling、Tensor Parallelism、CUDA Graph、FlashAttention / FlashInfer / TensorRT-LLM 注意力后端等生产级优化都已落地。

### 一句话理解

```
用户请求 → FastAPI(前端) → Tokenizer → Scheduler(每个 GPU 一个) → Engine(模型+KV Cache+Attention)
        → Detokenizer → FastAPI → 流式/非流式响应
```

## 2. 核心特性

| 特性 | 说明 | 主要开关 |
| --- | --- | --- |
| OpenAI 兼容 API | `/v1/models`、`/v1/chat/completions`，支持流式与非流式 | `--host` / `--port` |
| Radix Cache | 跨请求复用相同前缀的 KV Cache，减少重复计算 | `--cache-type naive\|radix`（默认 `radix`） |
| Chunked Prefill | 把长 prompt 切块 prefill，降低峰值显存、避免长上下文 OOM | `--max-prefill-length`（默认 8192） |
| Overlap Scheduling | 将 CPU 调度开销与 GPU 计算重叠（源自 NanoFlow） | `MINISGL_DISABLE_OVERLAP_SCHEDULING=1` 可关闭 |
| CUDA Graph | 捕获并回放 decode 阶段的 kernel，消除 CPU launch 开销 | `--cuda-graph-max-bs`（0 表示关闭） |
| Tensor Parallelism | 多 GPU 张量并行，每张 GPU 一个 Scheduler 进程 | `--tp` |
| 混合注意力后端 | prefill 与 decode 可分别指定不同后端 | `--attn fa,fi` |
| 自定义 CUDA Kernel | 索引、存储、MoE、通信等，经 `tvm-ffi` 做 Python 绑定与 JIT | — |
| 交互式 Shell | 终端直接对话，`/reset` 清空历史 | `--shell` |
| 多权重来源 | HuggingFace / ModelScope / 本地目录 | `--model-source` |

## 3. 支持的模型与硬件

### 代码层支持的架构

模型注册表位于 `python/minisgl/models/register.py`，按 `config.json` 中的 `architectures[0]` 选择实现：

| 模型族 | `architectures` 值 | 实现文件 |
| --- | --- | --- |
| Llama 3.x | `LlamaForCausalLM` | `models/llama.py` |
| Qwen2 / Qwen2.5 | `Qwen2ForCausalLM` | `models/qwen2.py` |
| Qwen3 dense | `Qwen3ForCausalLM` | `models/qwen3.py` |
| Qwen3 MoE | `Qwen3MoeForCausalLM` | `models/qwen3_moe.py` |
| Mistral | `MistralForCausalLM` | `models/mistral.py` |
| Mistral 3 | `Mistral3ForConditionalGeneration` | `models/mistral.py`（映射到 `MistralForCausalLM`） |

权重加载与切分工具在 `models/weight.py`、`models/utils.py`。

### HuggingFace 仓库清单

以下仓库可直接作为 `--model` 的参数（也可先下载到本地目录再传本地路径）。

**Qwen3（dense，架构 `Qwen3ForCausalLM`）**

| HF 仓库 | 规模 |
| --- | --- |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 0.6B（本项目当前部署模型） |
| [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 1.7B |
| [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 4B |
| [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 8B |
| [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) | 14B |
| [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) | 32B |

**Qwen3（MoE，架构 `Qwen3MoeForCausalLM`）**

| HF 仓库 | 规模 |
| --- | --- |
| [Qwen/Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | 30B 总参数 / 3B 激活 |
| [Qwen/Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B) | 235B 总参数 / 22B 激活 |

**Qwen2.5（架构 `Qwen2ForCausalLM`）**

[Qwen2.5 官方集合](https://huggingface.co/collections/Qwen/qwen25)提供 0.5B / 1.5B / 3B / 7B / 14B / 32B / 72B 七种规模，每种都有 base 与 Instruct 版本，例如：

| HF 仓库 | 规模 |
| --- | --- |
| [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 0.5B |
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 1.5B |
| [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | 3B |
| [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 7B |
| [Qwen/Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) | 14B |
| [Qwen/Qwen2.5-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct) | 32B |
| [Qwen/Qwen2.5-72B-Instruct](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct) | 72B |

**Llama 3.x（架构 `LlamaForCausalLM`）**

| HF 仓库 | 规模 |
| --- | --- |
| [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | 1B |
| [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 3B |
| [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 8B |
| [meta-llama/Llama-3.1-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct) | 70B（README 中的 `--tp 4` 示例） |
| [meta-llama/Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) | 70B |

> Llama 仓库是 gated 模型，需先在 HuggingFace 申请访问许可并登录（`huggingface-cli login`），否则请改用 `--model-source modelscope` 或本地目录。

**Mistral（架构 `MistralForCausalLM` / `Mistral3ForConditionalGeneration`）**

| HF 仓库 | 规模 | 说明 |
| --- | --- | --- |
| [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) | 7B | dense |
| [mistralai/Mistral-Nemo-Instruct-2407](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407) | 12B | dense |
| [mistralai/Mistral-Small-3.1-24B-Instruct-2503](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503) | 24B | 多模态模型；权重加载会跳过 `vision_tower` / `multi_modal_projector`，只跑文本部分 |

> Mistral 3 属于"架构可加载"支持，文本路径可用，但视觉输入未实现；量化版（GGUF / AWQ / GPTQ）不被支持，因为加载器只读取 `.safetensors`。
>
> 判断任意第三方模型能否运行的最可靠方式：查看其 `config.json` 的 `architectures` 是否在上表中。同架构的微调模型（如 Qwen2.5-Coder、各类 Llama-3.1 衍生模型）通常可直接部署。

### 硬件与系统

- **仅支持 Linux**（x86_64 / aarch64）。Windows / macOS 因依赖 Linux 专用 CUDA kernel（`sgl-kernel`、`flashinfer`）不支持；Windows 用户请使用 WSL2 或 Docker。
- NVIDIA GPU + 与驱动匹配的 CUDA Toolkit。部分 kernel 在首次运行时 **JIT 编译**，需要可用的 nvcc。
- Python ≥ 3.10（推荐 3.12）。

## 4. 安装

### 4.1 本地源码安装（推荐 `uv`）

```bash
git clone https://github.com/sgl-project/mini-sglang.git
cd mini-sglang
uv venv --python=3.12 && source .venv/bin/activate
uv pip install -e .
```

开发依赖（pytest、ruff、mypy 等）：

```bash
uv pip install -e '.[dev]'
```

### 4.2 Docker

```bash
docker build -t minisgl .
docker run --gpus all -p 1919:1919 \
    -v huggingface_cache:/app/.cache/huggingface \
    -v tvm_cache:/app/.cache/tvm-ffi \
    -v flashinfer_cache:/app/.cache/flashinfer \
    minisgl --model Qwen/Qwen3-0.6B --host 0.0.0.0
```

挂载缓存目录可显著加速后续启动（避免重复下载模型与重复 JIT 编译）。

## 5. 快速开始：部署与验证

### 5.1 启动服务

本项目当前的部署方式是使用**本地模型目录**：

```bash
python -m minisgl --model /workspace/models/Qwen3-0.6B
```

服务默认监听 `127.0.0.1:1919`（可用 `--host` / `--port` 修改）。其他常见启动方式：

```bash
# HuggingFace repo id
python -m minisgl --model Qwen/Qwen3-0.6B

# 4 卡张量并行，指定端口
python -m minisgl --model Qwen/Qwen3-32B --tp 4 --port 30000

# 国内网络：从 ModelScope 下载
python -m minisgl --model Qwen/Qwen3-32B --model-source modelscope

# 终端交互模式
python -m minisgl --model Qwen/Qwen3-0.6B --shell
```

完整参数见 `python -m minisgl --help` 与本文第 11 节。

### 5.2 用 curl 验证服务

**查看模型列表：**

```bash
curl http://127.0.0.1:1919/v1/models
```

典型返回：

```json
{
  "object": "list",
  "data": [
    {
      "id": "/workspace/models/Qwen3-0.6B",
      "object": "model",
      "created": 1730000000,
      "owned_by": "mini-sglang",
      "root": "/workspace/models/Qwen3-0.6B"
    }
  ]
}
```

> 注意：`id` 就是启动时传入的 `--model` 值（本地路径或 repo id），客户端的 `"model"` 字段必须与之保持一致。

**发起对话：**

```bash
curl http://127.0.0.1:1919/v1/chat/completions \
-H 'Content-Type: application/json' \
-d '{
"model": "/workspace/models/Qwen3-0.6B",
"messages": [{"role": "user", "content": "Hello! Briefly introduce yourself."}],
"max_tokens": 100
}'
```

非流式响应格式：

```json
{
  "id": "chatcmpl-0",
  "object": "chat.completion",
  "created": 1730000000,
  "model": "/workspace/models/Qwen3-0.6B",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "..."},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
}
```

### 5.3 一键冒烟测试脚本

上述部署 + 两条 curl 命令已固化为可执行脚本 [`tests/test_online_api.sh`](../tests/test_online_api.sh)。脚本会：

1. 若 `127.0.0.1:1919` 没有服务，自动以后台进程启动 `python -m minisgl --model ...`，并等待其就绪（带超时与进程存活检查）；
2. 调用 `/v1/models`，校验返回的 `data[].id` 是否包含当前模型；
3. 用与上面完全相同的 JSON 请求 `/v1/chat/completions`，校验 `choices[0].message.content` 非空并打印；
4. 退出时自动清理它启动的服务进程组（包含 tokenizer / scheduler 子进程）。

```bash
# 默认：/workspace/models/Qwen3-0.6B @ 1919，自动拉起服务
bash tests/test_online_api.sh

# 复用已运行的服务
START_SERVER=never bash tests/test_online_api.sh

# 自定义模型 / 端口 / 生成长度
MODEL_PATH=Qwen/Qwen3-0.6B PORT=30000 MAX_TOKENS=64 bash tests/test_online_api.sh
```

可用环境变量：`MODEL_PATH`、`HOST`、`PORT`、`MAX_TOKENS`、`START_SERVER`（`auto|always|never`）、`WAIT_TIMEOUT`、`REQ_TIMEOUT`、`LOG_FILE`。若启动失败，脚本会打印服务日志尾部（默认 `/tmp/minisgl_api_test.log`）。

## 6. OpenAI 兼容 API 详解

| 端点 | 方法 | 说明 |
| --- | --- | --- |
| `/v1` | GET / POST / HEAD / OPTIONS | 健康检查，返回 `{"status": "ok"}` |
| `/v1/models` | GET | 返回当前加载的模型卡片 |
| `/v1/chat/completions` | POST | 聊天补全，支持 `stream=true` 的 SSE 流式返回 |
| `/v1/completions` | POST | 纯文本 prompt 补全（与 chat 共用内部逻辑） |

### 请求字段（`OpenAICompletionRequest`）

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `model` | str | 必填 | 需与 `/v1/models` 返回的 id 一致 |
| `messages` | list | `null` | `[{"role": "system\|user\|assistant", "content": "..."}]` |
| `prompt` | str | `null` | 与 `messages` 二选一 |
| `max_tokens` | int | 16 | 最大生成 token 数 |
| `temperature` | float | 1.0 | 采样温度 |
| `top_k` | int | -1 | top-k 采样 |
| `top_p` | float | 1.0 | nucleus 采样 |
| `stream` | bool | false | 是否以 SSE 流式返回 |
| `stop` | list[str] | `[]` | 停止词 |
| `ignore_eos` | bool | false | 是否忽略 EOS |

`system` / `user` / `assistant` 三种角色都会被转换为 prompt 传给 tokenizer，由对应模型的 chat template 处理。

### Python 客户端示例

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:1919/v1", api_key="dummy")
resp = client.chat.completions.create(
    model="/workspace/models/Qwen3-0.6B",
    messages=[{"role": "user", "content": "Hello! Briefly introduce yourself."}],
    max_tokens=100,
    stream=False,
)
print(resp.choices[0].message.content)
```

> Qwen3 的思考模式可能让输出以 `<think>...</think>` 开头，这是模型行为，不代表服务异常。

## 7. 系统架构与请求生命周期

Mini-SGLang 是一个**多进程系统**，各组件独立运行、通过消息传递协作：

- **API Server**：FastAPI + uvicorn 前端，接收 HTTP 请求并返回结果；
- **Tokenizer Worker**：文本 → token id；**Detokenizer Worker**：token id → 文本，并缓存聊天上下文；
- **Scheduler Worker**：每个 GPU 一个进程（对应一个 TP Rank），负责请求调度、KV Cache 分配、调用 Engine 计算下一个 token；
- **Engine**：单进程内的计算单元，管理模型、Context、KVCache、注意力后端与 CUDA Graph 回放。

进程间通信：控制消息走 **ZeroMQ（IPC socket）**，多 GPU 间的 tensor 通信走 **NCCL / `torch.distributed`**。

一次请求的完整路径：

1. 用户 → API Server；
2. API Server → Tokenizer；
3. Tokenizer 转 token → Scheduler（Rank 0）；
4. Rank 0 广播给所有 Scheduler（多卡时）；
5. 各 Scheduler 调度并调用本地 Engine 计算下一个 token；
6. Rank 0 收集输出 token → Detokenizer；
7. Detokenizer 转文本 → API Server；
8. API Server 流式或非流式返回给用户。

## 8. 代码目录结构

```
mini-sglang/
├── python/minisgl/            # 核心包
│   ├── __main__.py            # python -m minisgl 入口
│   ├── core.py                # Req / Batch / Context / SamplingParams
│   ├── engine/                # Engine、配置、CUDA Graph、采样
│   ├── scheduler/             # 调度器、CacheManager、prefill/decode 逻辑
│   ├── models/                # Llama / Qwen2 / Qwen3 / Qwen3-MoE 与权重加载
│   ├── layers/                # Linear / Norm / Embedding / RoPE / Attention / MoE
│   ├── attention/             # fa / fi / trtllm 后端与 HybridBackend
│   ├── kvcache/               # MHA KV pool、naive / radix 管理策略
│   ├── distributed/           # TP 通信封装、DistributedInfo
│   ├── kernel/                # 自定义 CUDA/Triton kernel + tvm-ffi 绑定
│   ├── moe/                   # MoE 后端
│   ├── message/               # ZMQ 消息类型与序列化
│   ├── tokenizer/             # tokenize / detokenize worker
│   ├── server/                # CLI 参数、进程拉起、FastAPI 服务
│   ├── llm/                   # Python 层 LLM 接口
│   ├── benchmark/             # 基准测试客户端工具
│   └── utils/                 # 日志、注册表、多进程、HF 工具等
├── tests/                     # 单元测试 + API 冒烟脚本
│   ├── core/  kernel/  misc/
│   └── test_online_api.sh     # 部署 + curl 端到端验证（新增）
├── benchmark/                 # offline / online benchmark 脚本
├── docs/                      # features.md / structures.md / 本文档
├── Dockerfile
└── pyproject.toml
```

## 9. 关键优化技术

- **Radix Cache**：把 KV Cache 组织成基数树，跨请求复用公共前缀，典型场景（多轮对话、共享 system prompt）可大幅降低首 token 延迟。默认开启，`--cache-type naive` 可关闭做对比。
- **Chunked Prefill**：来自 Sarathi-Serve。长 prompt 被切成不超过 `--max-prefill-length` 的块，与 decode 混合调度，控制峰值显存、改善吞吐。过小的值（如 128）会明显拖慢性能。
- **Overlap Scheduling**：来自 NanoFlow。CPU 提前为下一批计算调度信息，与当前批的 GPU 计算重叠，隐藏调度开销。
- **CUDA Graph**：decode 阶段捕获固定 shape 的 kernel 序列并回放，降低小 batch 下的 launch 开销。默认开启，`--cuda-graph-max-bs 0` 关闭。
- **注意力后端**：`fa`（FlashAttention）、`fi`（FlashInfer）、`trtllm`（TensorRT-LLM FMHA）。`--attn fa,fi` 表示 prefill 用 FA、decode 用 FlashInfer；Hopper 上默认即此组合。`trtllm` 只支持 page size 16/32/64。
- **Tensor Parallelism**：`--tp n` 启动 n 个 Scheduler，通过 PyNCCL / `torch.distributed` 做 all-reduce / all-gather，线性层、Attention、Embedding 均按 TP 切分。
- **Page Size**：`--page-size` 控制 KV Cache 分页粒度，默认 1，影响内存碎片与索引开销。

## 10. 命令行参数速查

| 参数 | 别名 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--model` | `--model-path` | 必填 | 本地目录或 HF repo id |
| `--dtype` | — | `auto` | `auto` / `float16` / `bfloat16` / `float32` |
| `--tp` | `--tensor-parallel-size`、`--tp-size` | 1 | 张量并行度 |
| `--host` | — | `127.0.0.1` | 监听地址 |
| `--port` | — | `1919` | 监听端口（分布式地址自动使用 port+1） |
| `--max-running-requests` | — | 256 | 最大并发请求数 |
| `--max-seq-len-override` | — | 模型配置值 | 覆盖最大序列长度 |
| `--memory-ratio` | — | 0.9 | 分配给 KV Cache 的显存比例 |
| `--max-prefill-length` | `--max-extend-length` | 8192 | chunked prefill 块大小 |
| `--num-pages` | — | 自动 | KV Cache 页数上限 |
| `--page-size` | — | 1 | KV Cache 分页大小 |
| `--attention-backend` | `--attn` | `auto` | `fa` / `fi` / `trtllm` 或 `prefill,decode` |
| `--cache-type` | — | `radix` | `radix` / `naive` |
| `--moe-backend` | — | `auto` | `auto` / `fused` |
| `--cuda-graph-max-bs` | `--graph` | 自动 | CUDA Graph 最大 batch；0 关闭 |
| `--num-tokenizer` | `--tokenizer-count` | 0 | tokenizer 进程数；0 表示与 detokenizer 共享 |
| `--model-source` | — | `huggingface` | `huggingface` / `modelscope` |
| `--dummy-weight` | — | false | 用随机权重测试（跳过权重下载） |
| `--disable-pynccl` | — | false | 禁用 PyNCCL |
| `--shell` | `--shell-mode` | false | 交互式终端模式 |

> 注：部分早期文档中的 `--cache naive` 写法对应当前的 `--cache-type naive`，请以 `python -m minisgl --help` 为准。

## 11. 环境变量

所有环境变量以 `MINISGL_` 为前缀，定义于 `python/minisgl/env.py`：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MINISGL_DISABLE_OVERLAP_SCHEDULING` | false | 设为 1/true 关闭 overlap scheduling，用于消融实验 |
| `MINISGL_FLASHINFER_USE_TENSOR_CORES` | 自动 | 控制 FlashInfer 是否用 Tensor Core |
| `MINISGL_PYNCCL_MAX_BUFFER_SIZE` | 1GiB | PyNCCL 通信缓冲区大小 |
| `MINISGL_SHELL_MAX_TOKENS` | 2048 | Shell 模式默认生成长度 |
| `MINISGL_SHELL_TEMPERATURE` | 0.6 | Shell 模式默认温度 |
| `MINISGL_SHELL_TOP_K` / `MINISGL_SHELL_TOP_P` | -1 / 1.0 | Shell 模式采样参数 |

## 12. 测试与基准

### 单元测试

```bash
pytest tests/
```

覆盖缓存分配与淘汰、调度器、kernel（comm/index/store/tensor）、消息序列化等。

### API 冒烟测试

```bash
bash tests/test_online_api.sh
```

详见第 5.3 节。

### 性能基准

- 离线：`benchmark/offline/bench.py`（测试配置：1×H200，Qwen3-0.6B / 14B，256 请求，输入/输出各 100–1024 token）；
- 在线：`benchmark/online/bench_qwen.py`（4×H200 NVLink，Qwen3-32B，回放 Qwen trace 前 1000 条）与 `bench_simple.py`（随机 prompt + OpenAI client）。

```bash
python benchmark/online/bench_simple.py
```

## 13. 常见问题

| 问题 | 处理 |
| --- | --- |
| Windows / macOS 无法安装 | 依赖 Linux 专用 CUDA kernel，请用 WSL2 或 Docker |
| 启动报 CUDA / nvcc 相关错误 | 确认 CUDA Toolkit 已安装且版本与驱动匹配；首次 JIT 编译需要 nvcc |
| HuggingFace 下载失败 | 加 `--model-source modelscope`，或提前下载到本地目录后用 `--model` 指向它 |
| 端口 1919 被占用 | 用 `--port` 改端口，并同步修改客户端 URL |
| 请求报模型名不匹配 | `model` 字段必须与 `/v1/models` 返回的 `id`（即启动时 `--model` 的值）完全一致 |
| 长 prompt OOM | 调小 `--max-prefill-length`，或增大 `--memory-ratio`、`--num-pages` |
| 输出以 `<think>` 开头 | Qwen3 思考模式的正常行为，可用对话内容继续追问 |

## 14. 参考

- [SGLang](https://github.com/sgl-project/sglang) · [LMSYS Blog: Mini-SGLang](https://lmsys.org/blog/)
- [Sarathi-Serve (Chunked Prefill)](https://arxiv.org/abs/2403.02310) · [NanoFlow (Overlap Scheduling)](https://arxiv.org/abs/2408.12757)
- [FlashAttention](https://github.com/Dao-AILab/flash-attention) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) · [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)
- 项目内文档：[README.md](../README.md) · [features.md](./features.md) · [structures.md](./structures.md)
