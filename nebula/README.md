##### ArtRL 实验入口

本 fork 的实验脚本位于 [scripts](../scripts)，星云提交、模型加载、判分和作业通信由 [nebula](.) 提供。以下命令均从仓库根目录执行。实验使用单文件 Python 提交，9B 负责解题，27B 只改题。复现范围为两轮改题和两步 DPPO，没有完成论文 Figure 7d 的 300 步训练或完整 TB2.1 评测

| 实验 | 入口 | 仓库内的本地输出 |
| --- | --- | --- |
| 两轮 InBand 评测 | [选题](../scripts/inband_eval/prepare.py) · [运行](../scripts/inband_eval/run.py) | `output/inband_eval/<batch>/` |
| 固定题与改题训练 | [运行](../scripts/solver_rl/run.py) | `output/solver_rl/<batch>/{fixed,evolve-27b,instruction-only}/` |
| 多机单步训练 | [运行](../scripts/online/run.py) | `output/online/<run>/` |
| 双卡改题对照 | [运行](../scripts/paired_rewrite/run.py) | `output/paired_rewrite/<run>/` |
| 四卡多轮 shell | [运行](../scripts/shell_compare/run.py) | `output/shell_compare/<run>/` |

##### 扩展约定

新实验使用 `scripts/<实验名>/run.py` 作为入口，复用星云和判分模块。用 `output/<实验名>/<批次>/` 保存自制输入、原始回执、逐条判分、失败原因、汇总及需要保留的权重。跨实验共用的证据和清单放入 `output/archive/<批次>/`。公开数据可独立重建，缓存由 `ART_DATA` 定位，实验脚本不会把结果写回缓存

新增同类批次时保留原批次的选题顺序和随机种子。若改用另一组题，另外保存其选题表和构建参数。完成判分后，`python -B -m scripts.summarize --write` 为新批次生成五份本地报表和 `output/archive/<批次>/index.json`。核对内容后只将可分享的批次索引放在 `scripts/batches/<批次>.json`。已有索引或已冻结清单的批次禁止通过新实验入口写入

##### 2026-12-19 冻结结果

[公开批次索引](../scripts/batches/2026-12-19.json) 收录六份输入清单的 SHA-256、各轮改题统计与训练前后配对结果。星云 MI308X 完成 35 个 GPU 作业。ROCK 配额不足，判分使用 Colima 的 Linux ARM64 Python 3.12 离线容器。64 题中 19 题缺少有效执行对照，1 题超时，44 题取得完整评分。31 题全错，13 题有对有错。选全部 31 道全错题和 3 道混合题做两轮评测，所有触发改写的题目均为改易，未覆盖改难

| 作者 | 首轮验收 / 触发 | 次轮验收 / 触发 | 两轮 InBand 成功 |
| --- | --- | --- | --- |
| A · GPT-6.2-sol high | 3/31 | 1/30 | 0/61 |
| B · Qwen3.8-27B | 0/31 | 1/30 | 0/61 |
| C · Qwen3-4B-Instruct-2507 | 0/31 | 0/30 | 0/61 |

5 份通过验收的改写复测均为 0/12。另行开展的题面改写训练中，27B 连续两次改写同一道 HMM 题，均未产生混合组。两个训练组都只用了两道题的有效轨迹，最终 8 个权重分片逐一同哈希。训练题通过数由基座的 14/96 变为两组各 16/96，留出题由 6/95 变为各 10/95。一份提交超过容器内存上限，按配对交集排除。两组间未观察到改题收益

##### 离线复核和归档

- `ART_DATA` 只指向公开数据缓存。实验按 `ART_BATCH` 隔离，默认读取 `2026-12-19`。新作业必须指定单独的批次名。三个独立旧实验继续使用自动生成的 run 编号
- Git 可分享代码、[选题表](../scripts/inband_eval/tasks.tsv)、本页和空白配置。选题表只记录公开题号、文件名、接口、组别和次序。用公开题包即可重建两份 inputs.json 和四份 ids.json，无需分发题面、测试或模型回答
- 本地原件在 Git 忽略的 `output/` 下。以后外部归档请整体保存 `output/`，包括两个实验的全部批次、各自的自制题目、轨迹、审核记录、评分、权重及 `output/archive/2026-12-19/`。保存当前代码版本或对应补丁，单独管理私有连接配置，不随材料发布
- 冻结归档包含原 README、作业回执 jobs.csv、旧版 summarize.py、原补丁 ArtRL.patch、原 SHA256SUMS 和独立的当期数据快照。两个旧目录名是指向同批实验原件的相对链接，迁移时保留链接和三目录的相对位置。原清单共 18,019 项，SHA256SUMS 文件自身的 SHA-256 为 `b4722fde77cacf60bca9d8fd8ee65755bdec872c89e8f75a50294532516c4e2d`
- 原补丁基于 `e2cd315200e1bbce1cbc137874899b8ef563b5c4`，只用于恢复运行当时的代码。汇总使用当前 [离线脚本](../scripts/summarize.py)，旧版脚本保留作证据。仅有 Git 副本时可以重建样本和运行方法，原回答、作业回执、训练权重及精确历史分数须从私有归档恢复
- 本批次两个 checkpoint 含推理权重和分词器，未保存 AdamW 状态。新训练由控制端把权重写入 OSS，另需按各组 batch.json 的 config.prefix 下载到该组 checkpoint/，并与 update.json 中的 shard.sha256 核对后再归档

仅有代码和预处理后的公开 CalibForge 缓存时，以下命令用 Python 标准库重新生成 64 道题的输入和 4 份分组清单，在内存中与公开摘要核对。无需私有归档、GPU 或 API 凭据

```bash
ART_BATCH=2026-12-19 python -B -m scripts.inband_eval.prepare --public
```

已有私有归档时，以下命令只读核验。汇总逐字节比较 screen.csv、decisions.csv、summary.csv、updates.csv 和 paired.csv。公开数据缓存缺失时也可直接使用归档快照

```bash
export ART_BATCH=2026-12-19
python -B -m scripts.summarize
ART_DATA=output/archive/$ART_BATCH python -B -m scripts.inband_eval.prepare
python -B -m scripts.verify
```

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
| ART_DATA | 公开数据缓存，默认 `../ArtRL-data` |
| ART_AMD_QUEUES、ART_AMD_QUEUE | 允许的 `队列名:项目名` 列表，以逗号分隔，以及其中一个默认队列名。需要已登录的 nebula-cli |
| ART_ROCM_IMAGE、ART_ROCM_MIRROR | 可访问的 MI308X PyTorch ROCm 镜像，已验证环境为 Python 3.13、PyTorch 2.13、ROCm 10。可选的无凭据 Python 镜像地址 |
| ART_OSS_BUCKET、ART_OUTPUT_KEY | 桶名及可读写输出前缀。桶内前缀不带协议或桶名。控制端使用 ossutil 默认配置签名 |
| ART_MODEL_KEY、ART_AUTHOR_MODEL_KEY、ART_SMALL_MODEL_KEY | Qwen3.5-9B、Qwen3.8-27B、Qwen3-4B-Instruct-2507 的 Hugging Face 权重前缀。基础训练只需要 9B，双卡改题还需要 27B，四卡对照需要三者 |
| ART_API_BASE、ART_KEY_FILE、ART_REWRITER_MODEL、ART_EFFORT | 改题对照和独立验题使用的 Responses API 地址、私有密钥文件、模型和推理强度。原题批次无需 API |

ROCK 需要 Docker CLI。已有私有隧道可导出 `TT_ROCK_DOCKER_HOST=unix:///path/to/docker.sock`。否则安装 rockcli 和 OpenSSH，按 [rock_host.py](rock_host.py) 配置环境变量 ROCK_API_KEY 或 ART_ROCK_KEY_FILE，并在相邻的 Harbor-RSI 仓库准备 `config/exps/rock-harbor-v2.json` 与 `scripts/rock/ssh_transport.py`。自动创建的主机由控制端回收，已有隧道归调用者管理

```bash
export ART_DATA=../ArtRL-data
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

# 已有原始缓存清单时核验文件字节
if [ -f "$ART_DATA/SHA256SUMS" ]; then python -B -m scripts.verify "$ART_DATA"; fi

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
