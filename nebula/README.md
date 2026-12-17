##### 单机双卡复现 ArtRL 的 27B 改题机制

[Figure 7d](https://arxiv.org/html/2612.21970v1#S6.SS5) 比较不同的改题模型训练出的 Solver。本目录在一台星云主机上用两张 MI308X 跑配对实验。Qwen3.8-27B 冻结，只负责改题。接受 DPPO 更新的是 Qwen3.5-9B

##### 实验设计

1. 从 CalibForge 读取多项式求根和 PageRank 两道单文件题。用原环境回放参考解，确认初始代码失败、原参考解通过。9B 每题采样 12 次，每卡 6 次，温度和 top-p 均为 1，最多生成 3,072 个 token。有截断的整组不参与评分或更新
2. [控制端](experiment.py) 选择第一道全对或全错的题，分别要求改难或改易。27B 在第一张卡上读取题面、初始文件、参考解、测试、12 次提交及结果，还有同批混合题组的成功与失败样例，输出新题面和参考解
3. 独立的 GPT 评审只接收新题面、初始文件与旧测试，生成 pytest。新测试必须拒绝初始代码、接受新参考解。改难还要求旧解不能直接通过新题，新解能通过旧测试。每份答案都在 ROCK 的独立禁网容器中使用原测试入口判题
4. 同一初始权重、同一采样种子下分别回答改题和原题。交叉使用两套测试，检查结果变化是否来自判题标准。分别从相同权重启动两个独立作业，每组只用对应题面的 12 份回答更新一步，随后重测两个题面。训练组必须同时有正确与错误回答
5. [训练端](amd.py) 使用 PyTorch ROCm、Transformers 和原版 [DPPOLoss](../backbone/torchtitan/rl/losses/dppo.py)。按组标准化二元奖励，保存行为策略的 token 对数概率，只对生成部分计算损失。两张卡各自完成前向和反向，通过主机内存用 Gloo 归约 FP32 梯度，分摊 FP32 AdamW 状态并同步 BF16 权重。学习率为 1.5e-6

本实验使用单轮完整文件提交、同步改题和一步训练，模型更新只保存在显存中。论文使用多轮终端操作、跨轮记忆和异步训练。下列通过数测量同一训练题的变化，不能用来估算论文 300 步后的 TB2.1 avg@5

##### PageRank 单步对照

首次筛选使用种子 3407。多项式求根通过 3/12，提供同批成功与失败样例。PageRank 通过 0/12，触发改易。27B 在题面中给出了阻尼更新公式、悬空节点处理和收敛条件。独立评审 GPT-6.2-sol 生成了 15 项测试，初始错误代码通过 5 项，新旧参考解均通过 15 项

后续两组都使用种子 3408，每个单元格记录 12 份提交中完全通过对应测试的次数。两个作业从相同初始权重独立生成的原题答案和判题记录逐份一致

| 9B 状态 | 原题和原测试 | 改题和新测试 |
| --- | --- | --- |
| 更新前 | 1/12 | 5/12 |
| 原题更新一步 | 1/12 | 5/12 |
| 改题更新一步 | 1/12 | 8/12 |

交叉判题时，更新前的改题答案在原测试上通过 6/12，原题答案在新测试上通过 0/12。27B 的提示让更多答案通过了同一套原测试。用改题训练后，提升只出现在带提示的题面上。这一题只覆盖改易方向，不能判断改难能力或跨题泛化

##### 启动

使用已有的 ArtRL Python 3.12 环境，安装 uv、nebula-cli、ossutil、rockcli 与 Docker CLI。将 [.env.example](../.env.example) 复制到仓库根目录的 `.env` 后填写配置

- `ART_DATA` 指向本地数据目录。[数据检查](check.py) 读取并核对 1,235 道训练题和 89 道 TB2.1 评测题
- `ART_QUEUE_MONITOR` 指向本地队列监控程序，`ART_AMD_QUEUE` 需在监控清单内。`ART_ROCM_IMAGE` 使用兼容 MI308X 的 ROCm PyTorch 镜像
- OSS 的模型与输出目录填桶内前缀。用 ossutil 默认配置签发限时链接，星云任务无需长期密钥。请勿公开训练包
- [ROCK 连接](rock_host.py) 依赖相邻 Harbor-RSI 仓库的转发程序。凭据可用 `ART_ROCK_KEY_FILE` 指定。独立评审由控制端请求，`ART_REWRITER_MODEL` 和 `ART_KEY_FILE` 指定评审模型与密钥文件

先从仓库根目录启动改题组。每条 `launch.py` 命令提交一个真实的双卡作业，等对应 worker 打印 `READY 2` 后再运行 `experiment.py`。在终端中输入该次提交打印的 `run` 值，将 `ART_DATA` 设为配置里的数据目录

```bash
source .venv/bin/activate
uv pip install alibabacloud-oss-v2
python -B nebula/check.py
python -B nebula/resources.py
python -Bu nebula/launch.py
read -r rewrite_run
python -Bu nebula/experiment.py "$rewrite_run"
```

再从原始权重启动原题对照组。前一组保存的改题文件只用于确定题目编号与训练后的对照评测。下例使用当前脚本产生的编号，复用历史实验时按实际文件名指定

```bash
python -Bu nebula/launch.py --fixed
read -r fixed_run
python -Bu nebula/experiment.py "$fixed_run" --fixed "$ART_DATA/results/$rewrite_run/03-revision.json"
```

每个作业上限 6,000 秒，等待新指令上限约 18 分钟，ROCK 主机最多保留 1 小时。退出时控制端收到停止回执后清除两个临时 OSS 对象。实验轨迹、题面、测试和参数变化保留在数据目录的 `results/<run>/`
