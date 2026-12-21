##### Figure 7d 独立对照

入口在 [scripts/paper](../scripts/paper)，从仓库根目录执行。沿用 [作者的 9B 配置](../tmax/runbook/recipes/qwen35_9b.env) 和 [原生训练器](../backbone/torchtitan/rl/train.py)，取论文 Figure 7d 的第 300 步作为比较点。发布脚本默认 400 步。使用上游单机 8 卡布局，训练占 4 卡、生成占 3 卡、验证占 1 卡，计算资源和并发与论文的 16 机布局不同

| 组别 | 9B Solver | 改题与验收 |
| --- | --- | --- |
| `base` | 原始权重，仅评测 | 不改题 |
| `fixed` | 固定题 DPPO | 关闭热更新和改题信号 |
| `codex` | 在线 DPPO | Codex 负责改题、修复和独立盲审 |
| `qwen27b` | 在线 DPPO | 冻结 Qwen3.8-27B 改题，续写沿用原作者，独立盲审交给 Codex |

训练每步 32 组，每组 12 条轨迹，使用 DPPO、`prompt_mean`、阈值 0.1、学习率 1.5e-6。保留原来的 Terminus-2 多轮交互、题目文件、原生判分、教师记忆、双向改题和验收流程。使用 Codex 替换 Claude，模型名称和推理强度由本地配置决定。27B 的本地 Responses 服务是本 fork 的适配，公开仓库未给出作者完全相同的服务配置

[审核名单](../scripts/paper/reviewed.tsv) 固定 143 / 1235 道 CalibForge 训练题及 46 / 89 道 TB2.1 评测题。逐行校验原始数据和顺序，只挂载名单内的任务源。三个训练组从相同的种子开始。每 25 步评测一次，每题 5 次。每轮应有 230 个结果，报告时另列缺测和基础设施错误。只比较同一名单、同一判分协议下的结果。不能拿这组 avg@5 与论文 89 题的数值直接作差。附录 F 的 InBand-Eval 需要真实训练轨迹与停滞题，不能用旧版简化样本替代

```bash
batch=output/paper/20261221
python -B -m scripts.paper.prepare "$batch"
for arm in base fixed codex qwen27b; do
  python -B -m scripts.paper.run "$batch" "$arm" --model "$SOLVER_DIR" --dry-run
done
```

`SOLVER_DIR` 指向 Qwen3.5-9B 的 Hugging Face 目录。预演只读取配置，临时运行目录自动清理。首次准备还需要本机 `codex`、`jq` 和下文介绍的原始数据。跨机器时应在目标机重新生成输入和工具链接。Linux 使用 PATH 中的工具，若已缓存 `.venv/linux-tools/` 则优先使用其中的 Linux 可执行文件。当前准备的是 npm 包 `@openai/codex@0.155.1-linux-x64` 中的 codex 与 rg，以及 jq 官方的 `jq-1.7.1/jq-linux-amd64`，下载后分别按 npm integrity 与 jq 发布校验清单核验。勿把 Mac 二进制或宿主机的配置目录复制进训练环境

```bash
python -B -m scripts.paper.worker_check "$batch" --queue "$QUEUE" --stage platform
python -B -m scripts.paper.worker_check "$batch" --queue "$QUEUE" --stage setup
python -B -m scripts.paper.worker_check "$batch" --queue "$QUEUE" --stage author --tp 8
python -B -m scripts.paper.worker_check "$batch" --status
```

前三条命令分别提交有时限的星云环境检查，先核验前一步的日志再继续。最后一条只核验回执。`setup` 在原版控制器完成初始化后、首次 rollout 前停止，成功标识为 `ART_SETUP`。`author` 验证本地模型的流式 Responses 工具调用，成功标识为 `ART_AUTHOR`。调度器显示成功仍需核对标识。这些作业都不产生训练分数

星云 MI308X 的临时环境使用 `amdsmi==27.2.0`，对指定 ROCm 镜像的 vLLM 0.27.0+rocm1000 通过 [运行时适配](../scripts/paper/rocm_overlay.py) 读取 PyTorch 检测到的芯片架构和设备名。此改动只写入当前作业的 `rocm/`。原生 Hopper 生成器在 MI308X 上无法识别 FlashAttention 版本，指定该目录时改用[上游支持的 vLLM 原生生成器](../tmax/runbook/REPRO_9B.md)，训练算法与采样设置保持一致。单独使用训练节点入口时，将 `ART_ROCM_OVERLAY` 设为这个目录的绝对路径

##### 星云基线评测

按下文配置 ROCK。首次打包自动从 Docker 官方 Debian 12 amd64 软件包提取 `docker-ce-cli` 27.5.1，校验后缓存到 `.venv/linux-docker-cli`。控制进程需保持运行，任务结束后自动回收沙箱和临时对象

```bash
export ART_ROCK_CPUS=16 ART_ROCK_MEMORY_GIB=42 ART_ROCK_DISK_GIB=70
python -B -m scripts.paper.worker_check "$batch" --queue "$QUEUE" --stage base
```

星云从 OSS 读取模型，临时盘承载推理和轨迹写入。Mac 用作业日志里的临时公钥将 ROCK 连接信息加密传给该节点。只有连接进程收到 ROCK 凭据。任务容器只获得各自的工作环境。基线使用 [eval.sh](../tmax/runbook/eval.sh) 原生验证，4 个生成器共享 14 路并发。输出经 OSS 回到 `$batch/base/`，检查 `trainer/validation_traces/step-0/` 的摘要、索引及逐次记录。缺少判分时保留诊断文件，不作为基线分数

##### 星云固定题训练

固定题训练在启动前校验基线的 46 × 5 条判分记录。复现本批低并发对照时，沿用上面的 `batch` 和 ROCK 资源设置，在基线验收通过后执行

```bash
printf '%s\n' '{"train":10,"eval":4}' > "$batch/concurrency.json"
python -B -m scripts.paper.worker_check "$batch" --queue "$QUEUE" --stage fixed
```

三个训练组共用这份配置，训练 10 路并发、评测 4 路并发。未提供该文件时沿用上游单机的 89 路训练与 14 路评测。并发会影响样本到达顺序，每步分组、采样数、验证间隔和评分标准保持不变

训练节点执行原始 `launch_9b.sh`，读同一份审核过的 `train.jsonl`，只禁用改题、数据热更新和外部观测服务。临时盘上的完整原生 DCP 按 1 GiB 分片交替同步到 `$ART_OUTPUT_KEY/paper/<批次>/fixed/<作业名>/{0,1}/`。只同步写完 `.metadata` 的断点，分片完成后才发布 `manifest.json`

作业因时间或资源中断且已有远程断点时，在同一命令末尾添加 `--resume fixed-job`，名称取自当前批次 `checks/` 下对应回执的文件名，省略 `.json`。脚本读取最新完整分片，校验内容并恢复模型、优化器和训练状态。尚未完成的采样可能重做。收到的训练记录放在 `$batch/fixed/runs/<作业名>/`，验收同时核对步数、验证采样数与是否缺测

##### 训练节点直接启动

训练需要可恢复的原生 DCP 权重、训练环境的 Docker 客户端、可访问 ROCK 的私有 Unix socket（`TT_ROCK_DOCKER_HOST`）和充足的沙箱并发。改题组还需在隔离环境配置 Codex 与本地凭据，27B 组另用独立显卡运行 `python -B -m scripts.paper.author "$AUTHOR_DIR"`，通过本地转发将 `EVOLVE_QWEN_AUTHOR_URL` 指向 `http://127.0.0.1:8037/v1`。确认依赖后，在训练节点执行 `python -B -m scripts.paper.run "$batch" "$arm" --model "$SOLVER_DIR" --checkpoints "$CKPT_DIR"`。该命令是训练节点入口，不会自动申请星云资源

##### 附录 F

[盲审和统计](../scripts/paper/inband.py) 复用作者的匿名任务包，给 Codex 单独的只读目录，只呈现原始任务、修改后的任务、差异和改题方向。评审看不到改题模型或通过率。附录 F 按顺序判定测试错误、答案泄漏和要求不公平，只有改难任务还会检查是否只收紧判分、是否过于简单。发布时的通用审查独立于这项离线评测

不同改题方法共用冻结的训练起点和同一 9B 评测 checkpoint。未生成修改的起点留在分母里。改题后 12 次中通过 1 至 11 次且盲审为 `EFFECTIVE` 才计入分子。缺轨迹、缺判分或缺盲审证据时先补齐，不能把测量失败当作得分 0

##### 早期简化实验

下列脚本为小规模接口对照，使用单文件 Python 提交。两步 DPPO 和两轮改题的结果只适用于各自批次，不计入 Figure 7d

| 实验 | 入口 | 仓库内的本地输出 |
| --- | --- | --- |
| 两轮 InBand 评测 | [选题](../scripts/inband_eval/prepare.py) · [运行](../scripts/inband_eval/run.py) | `output/inband_eval/<batch>/` |
| 固定题与改题训练 | [运行](../scripts/solver_rl/run.py) | `output/solver_rl/<batch>/{fixed,evolve-27b,instruction-only}/` |
| 多机单步训练 | [运行](../scripts/online/run.py) | `output/online/<run>/` |
| 双卡改题对照 | [运行](../scripts/paired_rewrite/run.py) | `output/paired_rewrite/<run>/` |
| 四卡多轮 shell | [运行](../scripts/shell_compare/run.py) | `output/shell_compare/<run>/` |

##### 目录和批次

- `data/` 放公开数据，由 `ART_DATA` 指定。私有配置只放在本地 `.env`
- 新实验在 `scripts/<实验名>/run.py` 实现，复用 `nebula/` 的公共逻辑。自制输入、回执、轨迹、报表和权重放在 `output/<实验名>/<批次>/`
- 两轮改题和训练对照共用 `ART_BATCH`。完成后执行 `python -B -m scripts.summarize --write`，在两组实验目录生成五份报表，并将可分享的摘要写入 `scripts/batches/<批次>.json`。已有摘要的批次只读，新实验改用新的批次名
- Git 管理代码、配置样例、[选题表](../scripts/inband_eval/tasks.tsv) 和汇总索引。数据与实验原件留在本机

##### 2026-12-19 实验结果

[公开批次索引](../scripts/batches/2026-12-19.json) 收录六份输入清单的 SHA-256、各轮改题统计与训练前后配对结果。星云 MI308X 完成 35 个 GPU 作业。ROCK 配额不足，判分使用 Colima 的 Linux ARM64 Python 3.12 离线容器。64 题中 19 题缺少有效执行对照，1 题超时，44 题取得完整评分。31 题全错，13 题有对有错。选全部 31 道全错题和 3 道混合题做两轮评测，所有触发改写的题目均为改易，未覆盖改难

| 作者 | 首轮验收 / 触发 | 次轮验收 / 触发 | 两轮 InBand 成功 |
| --- | --- | --- | --- |
| A · GPT-6.2-sol high | 3/31 | 1/30 | 0/61 |
| B · Qwen3.8-27B | 0/31 | 1/30 | 0/61 |
| C · Qwen3-4B-Instruct-2507 | 0/31 | 0/30 | 0/61 |

5 份通过验收的改写复测均为 0/12。另行开展的题面改写训练中，27B 连续两次改写同一道 HMM 题，均未产生混合组。两个训练组都只用了两道题的有效轨迹，最终 8 个权重分片逐一同哈希。训练题通过数由基座的 14/96 变为两组各 16/96，留出题由 6/95 变为各 10/95。一份提交超过容器内存上限，按配对交集排除。两组间未观察到改题收益

##### 离线复核

在仓库根目录执行。只需公开数据就能校验题包并重建 64 道题的输入和四份分组清单。后两条命令使用 `output/` 下的实验结果，核对六份输入和五份报表

```bash
export ART_BATCH=2026-12-19
python -B nebula/check.py
python -B -m scripts.inband_eval.prepare --public
python -B -m scripts.inband_eval.prepare
python -B -m scripts.summarize
```

本批次两组 checkpoint 含推理权重和分词器，未保存 AdamW 状态。新训练的权重写在 OSS，按各组 `batch.json` 的 `config.prefix` 下载到组内 `checkpoint/`，再核对 `update.json` 中的 `shard.sha256`

##### 准备控制端

在干净的仓库根目录执行。控制端使用 Python 3.12，星云 worker 的 ROCm 镜像和 Python 依赖由 [launch.py](launch.py) 配置

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r nebula/requirements.txt
test -f .env || cp .env.example .env
```

先按 [.env.example](../.env.example) 填写本地配置。下文的 shell 变量 ART_DATA 与配置文件指向同一目录。不要上传私有配置、临时签名、作业包或模型

| 配置 | 用途 |
| --- | --- |
| ART_DATA | 公开数据缓存，默认 `data` |
| ART_AMD_QUEUES、ART_AMD_QUEUE | 允许的 `队列名:项目名` 列表，以逗号分隔，以及其中一个默认队列名。需要已登录的 nebula-cli |
| ART_ROCM_IMAGE、ART_ROCM_MIRROR | 可访问的 MI308X PyTorch ROCm 镜像，已验证环境为 Python 3.13、PyTorch 2.13、ROCm 10。可选的无凭据 Python 镜像地址 |
| ART_OSS_BUCKET、ART_OUTPUT_KEY | 桶名及可读写输出前缀。桶内前缀不带协议或桶名。控制端使用 ossutil 默认配置签名 |
| ART_MODEL_KEY、ART_AUTHOR_MODEL_KEY、ART_SMALL_MODEL_KEY | Qwen3.5-9B、Qwen3.8-27B、Qwen3-4B-Instruct-2507 的 Hugging Face 权重前缀。基础训练只需要 9B，双卡改题还需要 27B，四卡对照需要三者 |
| ART_API_BASE、OPENAI_API_KEY、ART_REWRITER_MODEL、ART_EFFORT | 改题对照和独立验题使用的 Responses API 地址、密钥、模型和推理强度。也可用 ART_KEY_FILE 指定独立密钥文件，优先于内联密钥。原题批次无需 API |

ROCK 需要 Docker CLI。已有私有隧道可导出 `TT_ROCK_DOCKER_HOST=unix:///path/to/docker.sock`。否则安装 rockcli 和 OpenSSH，按 [rock_host.py](rock_host.py) 在本地 `.env` 设置 ART_ROCK_API_KEY，或配置环境变量 ROCK_API_KEY 或 ART_ROCK_KEY_FILE，并在相邻的 Harbor-RSI 仓库准备 `config/exps/rock-harbor-v2.json` 与 `scripts/rock/ssh_transport.py`。自动创建的主机由控制端回收，已有隧道归调用者管理

```bash
export ART_DATA=data
export ART_ROCK_CPUS=16 ART_ROCK_MEMORY_GIB=42 ART_ROCK_DISK_GIB=70
python -B nebula/resources.py
```

##### 数据与检查

已有 prepared 和 tb2_1_eval.jsonl 时直接运行检查。首次准备从 [固定版本配置](../evolve/seeds.json) 获取 [CalibForge](https://huggingface.co/datasets/ArtRL/calibforge-partial/tree/a59aee511331646b675aa7726f7ed18dc19e6970) 和 [Terminal-Bench 2.1](https://huggingface.co/datasets/harborframework/terminal-bench-2.1/tree/3e235dff6880252a587fa479c09bcb1e16edf2eb)。原始 mix 构建提交为 `3c65dcabdcdcffff224c5289b4354e20254a817d`，在其他提交重建时清单标识可能变化，需另用干净的缓存目录。构建器要求 Git 跟踪文件没有未提交改动。评测集按固定版本下载到相对路径，以保留上游摘要包含的 task_source 字段

```bash
export PYTHONPATH="$PWD:$PWD/evolve:$PWD/backbone/torchtitan/core"
python -B evolve/preprocessing.py build --config evolve/seeds.json --out "$ART_DATA/prepared"
(
  cd "$ART_DATA"
  hf download harborframework/terminal-bench-2.1 --repo-type dataset \
    --revision 3e235dff6880252a587fa479c09bcb1e16edf2eb --local-dir harborframework/terminal-bench-2.1
  python -B -m tmax.prepare_tb2_1_data --tasks-root harborframework/terminal-bench-2.1 --out tb2_1_eval.jsonl
)
python -B nebula/check.py

# 可选，访问 OSS 核验权重
python -B nebula/check.py --oss
```

每个数据目录只放一个准备好的 mix。检查覆盖 1,235 个训练样本和 89 个评测样本的摘要、数量和 ID。可选的 `--oss` 额外核对 9B 和已配置的 27B、4B 权重，不提交 GPU 作业。检查器按文件头核对分片长度、张量偏移、名称和形状。索引的 total_size 与实际张量字节数不同时会警告，缺少分片、张量缺失或形状不符会报错

##### 两轮改题与两步训练

在新批次中准备清单仅使用本地文件。下方运行环节会使用真实 GPU、API 和沙箱。通过 [共享控制端](study.py) 读取已有 job.json 可复用同一作业。若只有 batch.json，先按 run 核实提交状态。不要删除回执重新提交。实际采样与质量验收可能改变可用题集，遇到原分组缺题时先核查排除记录，不得自动补零

```bash
export ART_BATCH=trial-01
python -B -m scripts.inband_eval.prepare --write
```

判分需要可用的 Docker socket。以下为离线 Python 环境，使用原题工作区与测试脚本，省略原镜像中特有的系统依赖。只有初始文件失败、参考文件通过的题才进入统计。部分脚本题先运行提交生成输出文件，再挂入隐藏测试。每份提交使用独立无网络容器。测试超时或容器内存不足保留空分数，训练批次遇到空分数暂停

```bash
export TT_ROCK_DOCKER_HOST="$(docker context inspect --format '{{.Endpoints.docker.Host}}')"
export ART_VERIFIER_IMAGE=artrl-verifier:py312 ART_GRADERS=2
docker build -t "$ART_VERIFIER_IMAGE" - < nebula/Verifier.Dockerfile
for bank in screen extra; do
  python -Bu -m scripts.inband_eval.run screen --cohort "$bank" --cards 32
done
```

首轮全错改易、全对改难，其余只复测。A 为配置的 API，B 为 27B，C 为 4B。三组校验通过后统一复测，同一版本复用同一批回答。第二轮用第一轮实际保留的题目与回答，附加明确的输出格式示例。每轮的 InBand 分母包含所有触发改题的样本，分子要求改题通过验收且复测 12 次中答对 1 至 11 次。两轮的触发集合可能不同

```bash
for cohort in pilot panel-02 panel-03 panel-04; do
  cards=8
  if [ "$cohort" = panel-03 ]; then cards=16; fi
  python -Bu -m scripts.inband_eval.run authors --cohort "$cohort" --cards "$cards"
  for arm in A B C; do
    python -Bu -m scripts.inband_eval.run verify --cohort "$cohort" --arm "$arm"
  done
  python -Bu -m scripts.inband_eval.run retest --cohort "$cohort" --cards "$cards"
  python -Bu -m scripts.inband_eval.run second --cohort "$cohort" --cards "$cards"
done
```

[训练脚本](../scripts/solver_rl/run.py) 独立构造训练对照，只允许 27B 更改题面。首轮从 pilot 的全错题开始，完整改写未通过时尝试补充短提示。若首轮仍全部失败，再尝试一个诊断问题。每个候选使用同一盲审规则，只接受 EFFECTIVE。若始终没有合格改动则停止。第二步对实际训练中全错的版本重新改写或补提示，失败时保留上一步版本

```bash
python -Bu -m scripts.solver_rl.run fixed
python -Bu -m scripts.solver_rl.run evaluate --arm fixed
python -Bu -m scripts.solver_rl.run revise
python -Bu -m scripts.solver_rl.run train
python -Bu -m scripts.solver_rl.run evaluate --arm evolve-27b
python -B -m scripts.summarize --write
```

两组均用 8 卡从同一个 9B 基座开始。同一步使用相同采样种子，只有混合组参与 DPPO 更新。两个优化步在同一进程保留 AdamW 状态，最后导出推理权重。每个 step 的 update.json 中 delta 是第 0 层 MLP 下投影权重变化的范数。evaluation 使用各自导出的检查点评估原始题面，复用原先的逐题采样种子。若有缺失分数，跨组比较取共同可判的样本位置。留出题来自同一批 CalibForge，未参与这两步训练

##### 多机训练与复测

以下提交命令会占用真实 GPU。每次提交后把输出的 run 编号输入对应的 read 命令，保留控制端直到结束。[任务清单](../scripts/inband_eval/tasks.tsv) 的 screen 行与两轮改题实验共用，按原顺序取前 4 题或全部 32 题。控制端重新读取原题、构建环境，在无网络的独立容器中检查初始文件失败、参考解通过。复测使用相同任务和构建输入

```bash
python -Bu -m scripts.online.run --batch-size 4 --cards 16
read -r small_run
python -Bu -m scripts.online.run --drive "$small_run"

python -Bu -m scripts.online.run --batch-size 32 --cards 32
read -r run
python -Bu -m scripts.online.run --drive "$run"

python -Bu -m scripts.online.run --evaluate "$run" --cards 16
read -r eval_run
python -Bu -m scripts.online.run --drive "$eval_run"
```

- 4 题用清单前四行，基础种子 9601。32 题用全部任务，基础种子 12601。每台 8 卡。复测要求每张卡分到完整题组，适用于上述 32 题作业
- 默认全部使用原题。复现带一题 27B 改写的批次时，先完成下方双卡改题，再给训练提交命令追加 `--revision "output/paired_rewrite/$rewrite_run/revision.json"`。仅替换源文件与任务名匹配的那一题。重新生成的改题、测试与分数可能不同
- 每题 12 次采样，温度和 top-p 均为 1，最多 3,072 个生成 token，按实际提交计分。对有对有错的组标准化二元奖励，只对生成部分计算原版 [DPPOLoss](../backbone/torchtitan/rl/losses/dppo.py)。Gloo 汇总梯度，按全局生成 token 数归一化，梯度范数上限 1，分片执行 AdamW，学习率 1.5e-6。没有混合组则不更新
- 每次作业独立启动。[控制端](online.py) 在 `output/online/<run>/` 保存 batch.json、rollouts.json、逐组判分与 rewards.json。控制端中断时可按同一编号继续判分，训练 worker 等待奖励约 27 分钟。训练完成后核对 update.json 和 `verified` 输出。临时通信对象在成功后清理
- [训练端](batch.py) 将权重写到 OSS 输出前缀的 `checkpoints/<run>/step-0001/`，回读分片核对 SHA-256 和张量。保存模型与分词器，未保存优化器状态及 Transformers 未加载的 MTP 模块。复测重新加载该检查点，按题号复用采样种子。比较两份 rewards.json 可以观察同题变化，跨题泛化需要独立评测

##### 双卡改题与原题对照

等每次 worker 日志出现 `READY 2` 再启动对应控制端。[experiment.py](experiment.py) 筛选多项式求根和 PageRank 两道题。遇到全对或全错时，由 27B 读取轨迹、测试、参考解和同批样例并改题，独立 API 生成新测试。初始代码须失败，新参考解须通过。改难时还要求旧参考解不能直接通过新题，新解需兼容原测试。只有验收通过才保存 revision.json

```bash
python -Bu nebula/launch.py
read -r rewrite_run
python -Bu -m scripts.paired_rewrite.run "$rewrite_run"

python -Bu nebula/launch.py --fixed
read -r fixed_run
python -Bu -m scripts.paired_rewrite.run "$fixed_run" --fixed "output/paired_rewrite/$rewrite_run/revision.json"
```

两组都从基础 9B 开始，分别在改题和原题上更新一步，再测两个题面。双卡流程只在显存中更新权重。筛选种子 3407，训练对照种子 3408，截断或缺少可训练组时终止。若未产生合格 revision.json，不应继续改题对照

##### 四卡冻结 Solver 对照

等 `READY 4` 后运行 [compare.py](compare.py)。A 为配置的 API，B 为 27B，C 为 4B。三组复用相同的 9B 初始轨迹，完成两轮改题、验题与盲审。全对改难，全错改易，混合组保留并复测。每份提交从独立容器开始，最多交互四轮。第二轮接收第一轮实际选中的版本和新轨迹

```bash
python -Bu nebula/launch.py --panel
read -r panel_run
python -Bu -m scripts.shell_compare.run "$panel_run" data-processing_20260603_181444_002 data-processing_20260607_104421_004 data-processing_20260617_051646_004
```

可在新四卡作业中用 `--direct` 测试文本改题，或用 `--instruction-only` 只运行 B 组并在改易时复用原测试。固定数据和模型版本后，`--reuse "$panel_run"` 可复用原题筛选记录。两轮对照不更新模型参数
