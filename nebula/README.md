##### ArtRL 在 MI308X 上的适配

这里有三条独立流程。双卡运行 27B 改题与原题对照，四卡比较冻结 Solver 下的改题模型，多机运行 9B Solver 的一次同步 DPPO 更新和同题复测。训练采用单轮 Python 文件替换。四卡对照使用多轮 shell。当前版本未实现论文 Figure 7d 的 300 步动态改题训练和 TB2.1 整套评测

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
| ART_DATA | 本地数据根目录，默认 `../ArtRL-data` |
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

已有 prepared 和 tb2_1_eval.jsonl 时直接运行检查。首次准备从 [固定版本配置](../evolve/seeds.json) 获取 CalibForge。构建器要求 Git 跟踪文件没有未提交改动。评测集按固定版本下载到相对路径，以保留上游摘要包含的 task_source 字段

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
python -B nebula/check.py --oss
```

每个数据目录只放一个准备好的 mix。检查覆盖 1,235 个训练样本和 89 个评测样本的摘要、数量和 ID。可选的 `--oss` 额外核对 9B 和已配置的 27B、4B 权重，不提交 GPU 作业。检查器按文件头核对分片长度、张量偏移、名称和形状。索引的 total_size 与实际张量字节数不同时会警告，缺少分片、张量缺失或形状不符会报错

##### 多机训练与复测

以下提交命令会占用真实 GPU。每次提交后把输出的 run 编号输入对应的 read 命令，保留控制端直到结束。[任务清单](tasks.tsv) 每行仅含公开任务编号与目标文件。控制端重新读取原题、构建环境，在无网络的独立容器中检查初始文件失败、参考解通过。复测使用相同任务和构建输入

```bash
python -Bu nebula/online.py --batch-size 4 --cards 16
read -r small_run
python -Bu nebula/online.py --drive "$small_run"

python -Bu nebula/online.py --batch-size 32 --cards 32
read -r run
python -Bu nebula/online.py --drive "$run"

python -Bu nebula/online.py --evaluate "$run" --cards 16
read -r eval_run
python -Bu nebula/online.py --drive "$eval_run"
```

- 4 题用清单前四行，基础种子 9601。32 题用全部任务，基础种子 12601。每台 8 卡。复测要求每张卡分到完整题组，适用于上述 32 题作业
- 默认全部使用原题。复现带一题 27B 改写的批次时，先完成下方双卡改题，再给训练提交命令追加 `--revision "$ART_DATA/results/$rewrite_run/revision.json"`。仅替换源文件与任务名匹配的那一题。重新生成的改题、测试与分数可能不同
- 每题 12 次采样，温度和 top-p 均为 1，最多 3,072 个生成 token，按实际提交计分。对有对有错的组标准化二元奖励，只对生成部分计算原版 [DPPOLoss](../backbone/torchtitan/rl/losses/dppo.py)。Gloo 汇总梯度，按全局生成 token 数归一化，梯度范数上限 1，分片执行 AdamW，学习率 1.5e-6。没有混合组则不更新
- 每次作业独立启动。[控制端](online.py) 在 `results/<run>/` 保存 batch.json、rollouts.json、逐组判分与 rewards.json。控制端中断时可按同一编号继续判分，训练 worker 等待奖励约 27 分钟。训练完成后核对 update.json 和 `verified` 输出。临时通信对象在成功后清理
- [训练端](batch.py) 将权重写到 OSS 输出前缀的 `checkpoints/<run>/step-0001/`，回读分片核对 SHA-256 和张量。保存模型与分词器，未保存优化器状态及 Transformers 未加载的 MTP 模块。复测重新加载该检查点，按题号复用采样种子。比较两份 rewards.json 可以观察同题变化，跨题泛化需要独立评测

##### 双卡改题与原题对照

等每次 worker 日志出现 `READY 2` 再启动对应控制端。[experiment.py](experiment.py) 筛选多项式求根和 PageRank 两道题。遇到全对或全错时，由 27B 读取轨迹、测试、参考解和同批样例并改题，独立 API 生成新测试。初始代码须失败，新参考解须通过。改难时还要求旧参考解不能直接通过新题，新解需兼容原测试。只有验收通过才保存 revision.json

```bash
python -Bu nebula/launch.py
read -r rewrite_run
python -Bu nebula/experiment.py "$rewrite_run"

python -Bu nebula/launch.py --fixed
read -r fixed_run
python -Bu nebula/experiment.py "$fixed_run" --fixed "$ART_DATA/results/$rewrite_run/revision.json"
```

两组都从基础 9B 开始，分别在改题和原题上更新一步，再测两个题面。双卡流程只在显存中更新权重。筛选种子 3407，训练对照种子 3408，截断或缺少可训练组时终止。若未产生合格 revision.json，不应继续改题对照

##### 四卡冻结 Solver 对照

等 `READY 4` 后运行 [compare.py](compare.py)。A 为配置的 API，B 为 27B，C 为 4B。三组复用相同的 9B 初始轨迹，完成两轮改题、验题与盲审。全对改难，全错改易，混合组保留并复测。每份提交从独立容器开始，最多交互四轮。第二轮接收第一轮实际选中的版本和新轨迹

```bash
python -Bu nebula/launch.py --panel
read -r panel_run
python -Bu nebula/compare.py "$panel_run" data-processing_20260603_181444_002 data-processing_20260607_104421_004 data-processing_20260617_051646_004
```

可在新四卡作业中用 `--direct` 测试文本改题，或用 `--instruction-only` 只运行 B 组并在改易时复用原测试。固定数据和模型版本后，`--reuse "$panel_run"` 可复用原题筛选记录。两轮对照不更新模型参数
