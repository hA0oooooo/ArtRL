##### ArtRL 在星云上的使用方法

目标是复现 [Figure 7d](https://arxiv.org/html/2612.21970v1#S6.SS5) 的 Qwen3.8-27B 改题组。27B 冻结，读取解题轨迹和记忆，改写题目及参考解。独立模型编写测试。通过检查的新版本进入 [Qwen3.5-9B 的在线 DPPO 训练](../tmax/runbook/REPRO_9B.md)。所有命令从仓库根目录执行。第 6 步包含训练入口，第 8 步列出论文对照。第 7 步是独立的离线分析

| 要做的事 | 执行位置 | 入口 | 通过条件 |
|---|---|---|---|
| 检查训练集、评测集和基座权重结构 | 本地 | [check.py](check.py) | 训练 1,235 题、评测 89 题，摘要与模型结构匹配 |
| 生成星云测试包 | 本地 | [package.py](package.py) | 生成 `worker/`，配置齐全后打印提交命令，不分配 GPU |
| 测试 9B 参数更新 | 星云单卡 | [gpu_probe.py](gpu_probe.py) | 作业成功退出，日志显示 `OPTIMIZER_STEP_OK` 或 `DPPO_CONTROL_OK` |
| 测试 27B 改题接口 | 星云 GPU | [author_probe.py](author_probe.py) | 本地引擎生成文本，Codex 通过工具读回随机文件 |
| 运行 ROCK 对照测试 | 控制端与临时 CPU 主机 | [rock_host.py](rock_host.py) 和 [rock_check.py](rock_check.py) | 空提交 0/6、参考解 6/6，实例停止 |
| 存储和恢复 | 挂载 OSS 的节点 | [storage.py](storage.py) | 数据摘要一致，完整检查点有校验清单 |
| 预演训练或独立评测 | 已挂载数据和模型的 Linux 节点 | [plan.sh](plan.sh) | 上游预检通过，打印启动计划 |

打包和预演不会自动提交星云任务。第 4 步会实际创建并停止一个 ROCK 实例，第 5 步的写入操作须显式执行。正式训练与全量评测另行启动

##### 已验证的独立步骤

| 检查 | 观测结果 | 能说明什么 |
|---|---|---|
| Qwen3.5-9B，单张 4090，BF16 | 上游 DPPOLoss、两项固定优势、一次 SGD 更新。首层 MLP 投影权重变化范数 0.00912，峰值显存 34.61 GiB | 损失可反传并更新参数。尚未用真实任务奖励更新模型 |
| 两台单卡 4090 | 一次 16 MiB 的 NCCL 求和结果正确，另一批节点在建立连接时超时 | 已有跨机成功样例，启动稳定性、权重同步和分布式检查点仍需验证 |
| Qwen3.8-27B，单张 MI308X，BF16 | 加载 27,356,728,560 个参数，根据一道真实题面生成了 175 个 token | Transformers 和 vLLM 都已从真实题面生成草案。未验收带轨迹、记忆和独立测试的完整改题 |
| Qwen3.8-27B 与 Codex 0.155.1，单张 MI308X | vLLM 0.32.0 在 32K 上下文启动。两次 Responses 请求成功，工具读取随机文件并准确返回内容 | 验证了模型调用只读工具的能力。尚未验证多轮编辑、运行参考解和发布改题 |
| ROCK，TB2.1 `cancel-async-tasks` | 空提交 0/6，参考解 6/6 | 同一判题器能区分两种输入 |
| ROCK，CalibForge PageRank | 原始代码 0/6，回放参考操作 6/6 | Terminus 可在训练题中执行录制的操作并提交判题 |

**工作盘检查**　使用两个单卡节点分别在临时目录、检查点目录、代码目录创建文件和硬链接。两个节点都能读到自己的标记，无法读到对方的标记。节点可用空间均约 116 GiB。正式多机实验需另行挂载共享工作盘

**改题草案为何被拒绝**　原题 `mathematics_20260604_193356_003` 要求修复 PageRank。27B 提议增加悬挂节点的处理要求，原有测试 `test_pagerank_handles_dangling_nodes` 已覆盖这一点。模型还预测在边集合 `[(0, 1), (1, 2)]`、阻尼系数 0.85、悬挂节点均匀分配的条件下，排名为 `1 > 2 > 0`。求解平稳分布得到 `(0.184417, 0.341171, 0.474412)`，正确排名为 `2 > 1 > 0`。另一次 vLLM 生成的测试输入把节点 3 称为悬挂节点，却包含出边 3 → 1。这两种草案都只输入了题面，不能用于估计完整流程的改题合格率

##### 1. 首次配置

本地需要 Python 3.12 和 uv。首次在 macOS 安装时执行以下命令，已有虚拟环境时跳过安装

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[all]' 'transformers==5.14.1'
cp -n .env.example .env
```

按 [配置模板](../.env.example) 编辑仓库根目录的 `.env`，逐行使用 `KEY=value`，不加引号、空格或 `export`。只在本机填写项目、队列、镜像和存储位置，凭据单独保管

| 配置项 | 填写内容 |
|---|---|
| `ART_DATA` | 数据根目录，默认 `../ArtRL-data`，相对仓库根目录解析 |
| `ART_OSS_BUCKET`、`ART_OSS_ENDPOINT` | OSS 桶名和星云节点可访问的服务域名 |
| `ART_MODEL_KEY` | 桶内 Qwen3.5-9B 目录，直接包含 `config.json`、分词器和权重分片 |
| `ART_OUTPUT_KEY` | 计划导出的模型目录，训练和评测预演都要求填写 |
| `ART_QUEUE_MONITOR` | 现有队列监控脚本路径，提供 QUEUES、query 和 nebula_cli |
| `ART_AMD_QUEUE`、`ART_CUDA_QUEUE` | 监控列表中的 MI308X 和 48 GiB 4090 队列 |
| `ART_PROBE_IMAGE`、`ART_PROBE_PYTHON`、`ART_PROBE_PY310` | CUDA 诊断镜像、镜像内安装了 PyTorch 的解释器路径。最后一项为 1 时为普通单卡诊断单独打包 Python 3.10 依赖 |
| `ART_ROCM_IMAGE`、`ART_ROCM_BUILD`、`ART_ROCM_MIRROR` | AMD 推理镜像。设为 1 时从源码构建 vLLM 0.32.0，可选填只读 Python 镜像站根地址，省略 /simple/ 和凭据 |
| `ART_CODEX_BIN` | 可选的 Linux x86_64 Codex 可执行文件。默认使用镜像内的 Codex |
| `ART_AUTHOR_MODEL_KEY` | 桶内 Qwen3.8-27B 目录 |
| `ART_QWEN_BASE`、`ART_QWEN_KEY_FILE` | 独立的 27B Responses 接口和私有密钥文件 |
| `ART_DATA_KEY` | OSS 数据归档前缀 |
| `ART_REWRITER_MODEL`、`ART_EFFORT` | 改题模型与推理强度，默认 `gpt-6.2-sol`、`high` |
| `ART_API_BASE`、`ART_KEY_FILE` | Responses 网关根地址和运行节点私有密钥文件的路径。文件保留一行有效密钥，权限设为 600 |
| `ART_TRAIN_IMAGE`、`ART_NODE_ENV` | Linux 训练栈镜像及平台私密挂载提供的节点配置文件路径 |

模型、数据、输出的 `*_KEY` 都填桶内相对路径，省略 `oss://桶名/` 和开头的斜杠。例如 `ART_MODEL_KEY=models/Qwen3.5-9B` 对应测试节点上的 `/data/oss_bucket_0/models/Qwen3.5-9B`

##### 2. 在本地验证输入

在 `ART_DATA` 下保留一个完整的 `prepared/mixes/<digest>/` 目录，包含 `manifest.json`、`mix.jsonl` 和 `sources/`，并将 `tb2_1_eval.jsonl` 放在数据根目录。原始数据可分别保存在 `calibforge-partial/data/` 和 `terminal-bench-2.1/tasks/`。需要重建时参考 [训练集预处理](../evolve/PREPROCESSING.md) 和 [评测集构建](../tmax/prepare_tb2_1_data.py)

```bash
source .venv/bin/activate
python -B nebula/check.py --oss
```

只检查数据时去掉 `--oss`。脚本校验任务清单和内容摘要，再通过 `TMaxDataset` 读取两份数据，检查 ID 重复和交集。评测集接受作者记录的原版和 QEMU 修补版

加上 `--oss` 需要本地 `ossutil` 有权读取基座模型。脚本读取配置、权重索引及各分片头尾，核对参数名和形状。它不会下载全部权重，也无法检查分片中间的每个字节

可选的本地回归测试如下。改题示例使用录制的轨迹，不调用在线模型

```bash
art-rl test smoke
python -m examples.quickstart_rewrite.demo
```

##### 3. 选择资源和镜像

[resources.py](resources.py) 只读取监控脚本列出的项目和队列。打包前再查一次对应型号和空闲卡数，空闲总数不能保证整机可调度。可在 `ART_CUDA_GPUS_PER_HOST` 填入单台机器实际可申请的卡数，避免生成超出限制的提交命令

```bash
python -B nebula/resources.py
stage=$(mktemp -d)
python -B nebula/package.py "$stage/solver" --gpu 4090 --signed-inputs
python -B nebula/package.py "$stage/dppo" --dppo --signed-inputs
python -B nebula/package.py "$stage/draft" --draft --gpu mi308x --signed-inputs
python -B nebula/package.py "$stage/amd" --author --gpu mi308x --tp 1 --signed-inputs
```

如果 AMD 镜像没有 Linux x86_64 版 Codex，先在打包端执行以下命令，再执行上面的 `--author` 命令。Qwen3.8 模板支持 `xhigh`、`medium` 和 `low`，本实验使用 `xhigh`。独立评审继续使用 `ART_EFFORT`

```bash
tools=$(mktemp -d)
npm pack @openai/codex@0.155.1-linux-x64 --pack-destination "$tools"
tar -xzf "$tools/openai-codex-0.155.1-linux-x64.tgz" -C "$tools" package/vendor/x86_64-unknown-linux-musl
export ART_CODEX_BIN="$tools/package/vendor/x86_64-unknown-linux-musl/bin/codex"
```

- 普通单卡检查使用真实种子题的前 64 个 token 做 BF16 前向、反传和一次 SGD 更新，检查梯度与参数变化，结束后丢弃权重
- `--dppo` 按上游锁文件准备训练环境。两个候选 token 的优势固定为 +1 和 −1，旧策略概率取自本次前向。检查原版 DPPOLoss 能否驱动真实 9B 权重变化，并导入分布式训练所需模块。该检查不包含在线采样或判题，不能据此推断模型表现
- `--draft` 在一张 MI308X 上直接运行 27B，只输入原始题面和改难要求。输出 `AUTHOR_DRAFT_OK` 表示完成生成。复核时先查新增要求是否已由原始测试覆盖，再独立计算预期输出。该模式没有轨迹、记忆、工具和独立测试作者
- [27B 检查](author_probe.py) 默认用四张 MI308X 或两张 4090，可通过 `--tp` 调整。先在本机启动 vLLM，让模型给 PageRank 种子题提出一个新约束和测试输入，记录为 `AUTHOR_DRAFT`。再由 Codex 以只读工具读取随机文件，正确返回内容后打印 `AUTHOR_TOOL_OK` 并关闭服务。草案只验证模型能生成文本，仍需真实轨迹、参考解和独立验收。32K 上下文和单请求并发只供诊断。正式改题需要独立的持续服务
- [作者的训练环境](../tmax/runbook/pyproject.toml) 锁定 Linux x86_64、Python 3.12、CUDA 13 和特定 nightly 包。仓库提供依赖清单，未给出已在星云验证的镜像地址。[Dockerfile](Dockerfile) 从包含 uv、git、CUDA 13 工具链、Codex、rockcli、Docker CLI、jq 和 OpenSSH 的底图构建。基础镜像、Python 依赖和驱动仍需实机验收
- MI308X 已通过冻结模型推理和只读工具调用检查。原训练配方使用 CUDA 13，两类作业分别使用 ROCm 和 CUDA 镜像

```bash
docker build --platform linux/amd64 -f nebula/Dockerfile \
  --build-arg ART_CUDA_BASE="$ART_CUDA_BASE" -t "$ART_TRAIN_IMAGE" .
```

打包只生成命令。`--signed-inputs` 用本地 ossutil 为每个对象生成两小时只读链接，保存在工作包内权限为 600 的 `model.read.json`。工作包需保持私有，任务结束后删除整个临时目录。请勿将长期凭据放入调度参数或属性文件，调度记录可能保留展开后的值

正式改题服务在已配置 vLLM 和 Codex 的推理节点启动。下列命令使用挂载的模型与独立的 `ART_QWEN_KEY_FILE`，完成文本和工具检查后继续监听本机 8077 端口。通过私有转发将该端口接入训练节点，令 `ART_QWEN_BASE` 指向转发后的 `/v1` 地址。服务运行期间保持连接，两端读取同一个服务密钥。根据显存用 `--context` 调整默认 131,072 token 的上下文

```bash
python -Bu nebula/author_probe.py "$ART_AUTHOR_DIR" mi308x --tp 1 --serve
```

##### 4. 用 ROCK 验证解题和判题环境

控制端需有已登录的 rockcli、Docker CLI、OpenSSH 和 [Harbor-RSI](https://github.com/stein-wang0226/Harbor-RSI) 工作副本。以下命令复用其 `config/exps/rock-harbor-v2.json` 和 `scripts/rock/ssh_transport.py`，优先使用显式注入的 `ROCK_API_KEY`，否则从 `ART_ROCK_KEY_FILE` 读取，默认 `~/.config/art-rl/rock.key`。用 `ART_ROCK_CPUS`、`ART_ROCK_MEMORY_GIB` 和 `ART_ROCK_DISK_GIB` 指定主机资源

```bash
ART_CHECK_SEED=1 SWE_BOOT_RETRIES=1 python -B nebula/rock_host.py \
  --rsi ../Harbor-RSI -- python -B nebula/rock_check.py
```

一个临时 ROCK 主机通过 SSH 转发私有 Docker socket。每次解题通过 [RockSandbox](../harness/sandbox/rock.py) 新建一个容器，保留原始镜像或用题包的 Dockerfile 与构建文件生成镜像。控制端通过 `exec`、`write_file` 和 `read_file` 完成终端操作及原地判题。测试不启动 Qwen，也不调用改题模型

- `cancel-async-tasks` 在两个容器分别运行空提交和原参考解，检查奖励与 CTRF 结果
- `ART_CHECK_SEED=1` 构建 CalibForge 的 PageRank 训练题，分别用两个新容器验证初始代码和参考解。后者由 Terminus 按原始时间间隔回放题包中的 `solution/gpt6_actions.json`，检查终端提交状态、奖励和测试通过数。该记录来自数据集，不能充当 9B 自主解题的轨迹
- 子命令限时 720 秒，退出后关闭通道并核对 `ROCK stopped`。该测试主机不适合长训练，长期运行需要独立的容器池与故障恢复
- 当前后端限制 CPU 和内存，Docker 默认 bridge，题目要求断网时使用 none。磁盘由主机共享，尚未逐容器限制。只覆盖这里用到的单容器任务

##### 5. 在 OSS 和节点临时盘之间传递数据

`ART_MOUNT` 默认指向星云的第一个 OSS 挂载点。下面三条命令分别用于归档、恢复和保存完整 DCP，按需单独执行。首次归档需在能同时访问原始数据和 OSS 挂载的环境运行

```bash
python -B nebula/storage.py stage
python -B nebula/storage.py restore "$ART_ARCHIVE" "$ART_DATA_DIR"
python -B nebula/storage.py checkpoint evolve "$COMPLETE_DCP_STEP"
```

`stage` 打包一个预处理后的训练集、评测 JSONL 和验收用的单题参考解，打印归档路径。参考解只供验收脚本使用。恢复到不存在的节点目录，校验归档 SHA-256 和原始任务摘要。训练时使用该目录的本地副本，避免把热更新、文件锁和临时检查点直接放在对象存储上

只归档已写完且不会再变动的 DCP 目录。按 `ART_OUTPUT_KEY/<fixed|evolve|qwen27b>/<run>/<step>/` 分开保存，逐文件读回核对，最后写入 `checksums.json`。单个完整检查点约 102 GiB，导出仅含推理权重的版本可参考 [ckpt_export.py](../tmax/runbook/ckpt_export.py)。恢复训练还需要同一时刻的题目版本、改题记忆和运行状态

##### 6. 启动 Figure 7d 训练和评测

在 Linux GPU 节点准备 Python 3.12、CUDA 13、与 [训练锁文件](../tmax/runbook/uv.lock) 一致的依赖，以及 codex、jq、Docker CLI、rockcli 和 OpenSSH。单卡诊断镜像只提供第 3 步所需的环境

在已连接的控制端设置 `TT_ROCK_DOCKER_HOST=unix:///path/to/forwarded.sock`，让 `ART_DATA_DIR` 指向恢复后的数据，`ART_MODEL_DIR` 指向挂载的基座模型。已有训练环境通过 `TRL_VENV` 指定，默认使用 `tmax/runbook/.venv`

```bash
bash nebula/plan.sh fixed
bash nebula/plan.sh evolve
bash nebula/plan.sh qwen27b
bash nebula/plan.sh eval
```

`fixed`、`evolve`、`qwen27b` 加 `--prepare` 后调用上游 `--prepare-only`，分别创建实验目录、配置和启动记录，不启动训练。各组使用独立的新目录，避免在已改写的数据上启动固定题组。临时凭据、转发 socket 及本地配置不能随运行目录归档

| 变量 | 默认值 | 用途 |
|---|---|---|
| `RL_GPUS`、`SWE_DP_SHARD` | 0 到 7、4 | 单机预演分配 4 卡训练、3 卡生成、1 卡评测。独立评测使用 4 卡加载、4 卡生成 |
| `ART_TRAIN_STEPS` | 300 | 按论文表 B.1 覆盖仓库配方中的 400 |
| `ART_ROLLOUTS`、`ART_EVAL_ROLLOUTS`、`ART_EDITORS` | 各 1 | 仅供连通性检查，实际吞吐需单独测量，再按资源设置 |
| `ART_SCRATCH` | 临时盘下的 artrl | 本地工作区，按实验组隔离 |

下面的训练包依赖八卡单机。单机只有一张卡时，需要按[上游多机部署](../tmax/runbook/REPRO_9B.md#multi-node-launch-slurm--monarch-tcp)为训练、生成、评测分配不同机器。须在工作节点之间共享支持硬链接的实验目录，并验证权重同步和检查点读写。多机 NCCL 通信成功只覆盖梯度归约。下列命令在本地打包

```bash
stage=$(mktemp -d)
python -B nebula/package.py --recipe "$stage/artrl"
```

打包脚本复制运行源码，排除本地配置、Git 元数据和原始数据。填写 `ART_TRAIN_IMAGE`、`ART_NODE_ENV` 后才打印八卡预检命令。节点配置须从包外安全提供，包含上面的节点路径、模型和改题配置、`ART_ARCHIVE`、`ART_RSI_HOME` 和 `TRL_VENV`。ROCK 身份单独注入。节点上的 [node.sh](node.sh) 检查 GPU 和软件依赖，恢复数据，创建临时 ROCK 主机，预演两组启动和独立评测，运行单题对照。预检完成后，正式作业使用全新的工作目录和长期 ROCK 连接。先用真实 rollout 验收改题、独立测试和权重同步，再执行以下两条路径之一

```bash
# 在已配置的 Linux 节点直接启动
bash nebula/plan.sh qwen27b --run
# 或在本机为独立的星云作业生成启动命令
python -B nebula/package.py --recipe --run "$stage/online"
```

正式作业必须挂载可用的 `TT_ROCK_DOCKER_HOST`、模型与数据、两组接口密钥文件和足够容纳多个 DCP 的持久盘。临时 ROCK 验收主机有 15 分钟时限。启动器在前台等待训练进程，检查点留在工作盘，另按第 5 步归档。用独立的 `fixed` 作业测对照组

##### 7. 可选的冻结 Solver 评测 InBand-Eval

[论文附录 F](https://arxiv.org/html/2612.21970v1#A6) 固定起始任务和 Solver，用混合通过率和独立盲审共同衡量改题质量。下述方案把这个评测用于图 7d 的 27B 改题模型。公开配方没有提供原始起始题清单、对应 Solver 快照和完整 27B 改题启动配置，需单独报告替换项

先用 [inband.py](inband.py) 从已验摘要的训练集抽样，保留 TB2.1 用于下游评测。下列命令在独立临时盘工作区执行，`RUN`、`MIX`、`CKPT` 分别指绝对工作目录、原始 mix.jsonl 和不可变的 9B 权重版本。轨迹头没有权重摘要，需用节点实际挂载的模型核对 `CKPT`

```bash
python -B nebula/inband.py screen "$MIX" "$RUN/seeds.jsonl" --checkpoint "$CKPT" --count 64 --seed 42
python -B nebula/inband.py subset "$MIX" "$RUN/seeds.jsonl" "$RUN/screen.jsonl"
export ART_INBAND_DATA="$RUN/screen.jsonl" ART_INBAND_OUT="$RUN/screen"
bash nebula/plan.sh inband
```

默认预演。真实冻结评测需在具备长期 ROCK 通道和已验证 GPU 栈的 Linux 节点显式追加 `--run`，调用上游零更新评测。该入口用 `ART_MODEL_DIR` 中的 HF 权重，每题 12 次。不要用第 4 步限时主机运行整批任务。完成后按固定顺序各取 8 道全对题和全错题，数量不足时停止。两组改题器使用同一份起始题和轨迹，输出分别隔离

```bash
python -B nebula/inband.py select "$RUN/seeds.jsonl" "$RUN/screen/validation_rollouts" "$RUN/starts.jsonl"
python -B nebula/inband.py signals "$RUN/starts.jsonl" "$RUN/author-root"
python -B nebula/inband.py blind "$ORIGINAL" "$REVISION" harder "$REVIEW_DIR"
```

`signals` 把轨迹和信号复制到新实验目录，供上游 RewritePipeline 读取。后续需接入实际改题器、独立测试作者与验证环境。`blind` 对每个获准版本单独运行，方向按题选择 harder 或 easier。它调用作者的打包器，只提交题面、环境、解答和测试给盲审端，不把作者名、通过率和运行记录放入材料。需另行运行盲审并保留原始判定。原文审稿模型为 Opus 5.5，更换模型需单列结果

对改后题重新生成 mix，用 `subset` 选出获准任务及新版 rev，按相同设置重跑 12 次。每个实验组准备结果 JSONL，每道起始题一行，以下两种格式中的路径与版本应替换为实际值

```jsonl
{"task":"example-a","checkpoint":"9b-v0","status":"accepted","rev":1,"rollouts":"/scratch/revised/validation_rollouts","audit":"EFFECTIVE"}
{"task":"example-b","checkpoint":"9b-v0","status":"rejected"}
```

```bash
python -B nebula/inband.py score "$RUN/starts.jsonl" "$RUN/results.jsonl"
python -B nebula/inband.py score "$RUN/starts.jsonl" "$RUN/unchanged.jsonl" --control
```

- 原来全对的题改难，全错的题改易。两类分开报告。改后 1 至 11 次通过且审查为 EFFECTIVE 才计分。未产出合格改题计零，分母保留全部起始题。缺记录、重复记录或基础设施失败需核实补跑
- 不改题对照使用原 rev、独立运行目录和 accepted 状态，不需要 audit，只统计重新采样后自然出现混合结果的比例
- 初测按 64 题筛选、16 题各做原题重测、27B 改题、强模型改题，最多 1,344 次 Solver 尝试，另计改题与验收。新题第一轮没有多轮记忆，不能据此解释完整系统的 75.8%
- 为后续小模型 SFT 保存原始任务、可见轨迹、修改差异和验收证据。按原始任务划分训练集和留出集，所有衍生版本保持在同一侧。仅将经独立验收的修改作为候选监督目标，Solver 的解题轨迹只作输入

##### 8. 下游训练与判定标准

[论文表 B.1、B.2 和附录 M](https://arxiv.org/html/2612.21970v1) 使用 128 张 H100，单机配置用于验证能否缩小规模。先实测显存、权重同步、真实模型解题、在线改题与盲测，再决定训练规模

| 组别 | Qwen3.5-9B 更新方式 | 题目 | 论文 TB2.1 avg@5 |
|---|---|---|---|
| Base | 不更新 | 原始评测题 | 22.2% |
| Fixed | DPPO | 固定 1,235 道训练题 | 31.0% |
| Qwen3.8-27B 改题 | 同一 DPPO 配方 | 在线改题 | 35.1% |
| Claude Opus 5.5 改题 | 同一 DPPO 配方 | 在线改题 | 40.2% |

训练每步抽 32 题，每题 12 次尝试，最多落后 5 步。至少 8 次有效评分且全部通过时改难，全部失败时改易。改题模型读取 Qwen 轨迹和两级记忆，独立测试作者看不到参考解。验收合格后新版本才进入下一轮采样。奖励来自题目测试，只有 Qwen3.5-9B 参数更新

第 0 步和之后每 25 步评测一次。每题 5 次，温度和 top-p 都为 1，最多 300 轮，223,232 token。主指标 avg@5 是 445 次尝试的平均成功率，pass@5 是至少成功一次的题目比例。核对 `validation/valid` 和有效题数，基础设施失败单独统计。主比较是第 300 步 Evolve 与 Fixed 的差值，同时报告相对 Base 的变化和逐题配对置信区间

`evolve` 使用配置的 GPT，`qwen27b` 单独指定 27B 接口并禁用联网搜索。通过 `EVOLVE_MODEL_BY_KIND` 只切换改题会话及其续写，独立测试作者继续走默认 GPT 接口。离线盲审需另行运行。图 7d 的 GPT-5.6 成绩为 37.1%，本地替代模型的结果另列
