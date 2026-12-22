# 用 PyTorch 在两台或三台 Mac 上训练

[English](lulouchi-skill.md) · [完整英文手册](README.md) · [可选的 Codex Skill](#可选的-codex-skill)

**从安装、组网到训练和查看结果，只用 macOS 终端就能完成。** 你需要 PyTorch、Lulouchi 和可信的 SSH（Secure Shell）远程连接。整个过程不依赖 Codex、远程 AI 服务或额外的调度器。

假设你平时在一台 Mac Studio 上训练，还想让手边的一两台 MacBook 帮忙。Studio 做主控机，也参与计算。每台 Mac 通过 PyTorch 的 Metal Performance Shaders（MPS）后端使用自己的 GPU。各机的芯片型号和内存容量可以不同，每台都要能放下一份模型。

**无需雷雳 5（Thunderbolt 5，TB5）或远程直接内存访问（RDMA）。** 我们用过[雷雳 4 和 USB4 直连](machine-groups.md#group-b--three-mac-elasticity-group)。请检查实际的网络路由。多一台机器能否节省时间，还取决于计算量和等待梯度返回的时间。

## 第一步，先在单机跑通

在**每台 Mac** 上按照[第 1 章](01-commands.md#download-and-verify-the-release)下载并校验 [GitHub 发行件](https://github.com/bluesbeyond/lulouchi-preview/releases/tag/v0.8.1)，创建本地 Python 虚拟环境，安装相同的 wheel 和依赖。运行 `lulouchi --version` 和 `lulouchi train doctor`，确认每台都显示 `lulouchi 0.8.1 (Build 2)`，并通过 MPS 计算检查。

在**主控机**上激活该环境，进入一个不受云盘同步的新目录。逐条执行下方命令，遇到错误先停下来。入门示例会自己生成数据。如果你已经有训练脚本，可以直接看[如何接入现有代码](#第三步保留自己的-pytorch-训练循环)。

~~~sh
lulouchi train init first-run && cd first-run
lulouchi train status pool.toml
lulouchi train run --run-dir runs/single pool.toml train.py
~~~

检查 `MPS nodes:` 后是否列出一台机器，输出是否从 `step=1` 到 `step=3`。每次更新使用 17 个合成样本。保留 `pool.toml`，方便以后用单机作对照。

## 第二步，增加工作机，沿用同一份 train.py

先[核对 SSH 连接](01-commands.md#pair-a-worker-and-check-the-route)。继续在主控机的 `first-run` 目录操作。按[组网和环境检查示例](../three-mac-acceptance/README.md#1-turn-on-and-pair-the-three-macs)在当前终端设置下列变量。

| 第一台工作机 | 第二台工作机 | 填什么 |
|---|---|---|
| `WORKER1` | `WORKER2` | 工作机的 SSH 登录目标，例如 `用户名@工作机IP` |
| `SOURCE1` | `SOURCE2` | **主控机**发起这条连接时使用的源 IP 地址 |
| `PY1` | `PY2` | **工作机**虚拟环境中 Python 解释器的绝对路径 |

双机请把下面三个示例值替换成自己的实际配置。三机还要为第二台工作机设置 `WORKER2`、`SOURCE2` 和 `PY2`。

~~~sh
export WORKER1=worker@192.0.2.2
export SOURCE1=192.0.2.1
export PY1=/absolute/path/to/worker-venv/bin/python
~~~

按机器数量选择下面一组命令。`pool write` 新建资源池文件，遇到已有文件会停止。`pool list` 读取静态配置，`train status` 才会连接并检查各台机器。

### 双机

~~~sh
lulouchi pool write pair.toml --worker W1 "$WORKER1" "$SOURCE1" "$PY1"
lulouchi pool list pair.toml
lulouchi train status pair.toml
~~~

确认列表中有 `local` 和 `W1`，且两台机器都响应后，运行同一个训练脚本。

~~~sh
lulouchi train run --run-dir runs/pair pair.toml train.py
~~~

### 三机

~~~sh
lulouchi pool write three.toml \
  --worker W1 "$WORKER1" "$SOURCE1" "$PY1" \
  --worker W2 "$WORKER2" "$SOURCE2" "$PY2"
lulouchi pool list three.toml
lulouchi train status three.toml
~~~

确认列表中有 `local`、`W1` 和 `W2`，且三台机器都响应后，运行入门示例。

~~~sh
lulouchi train run --run-dir runs/three three.toml train.py
~~~

这两份新配置没有指定模型工厂，所以 `train status` 只用恒等模型检查连接。实际运行时，请看 `MPS nodes:` 是否列出了预期的机器，并确认三次更新都已完成。小例子跑通后，仍要单独核对正式任务的内存需求。重试时使用新的运行目录。

你可以继续[查看训练记录](01-commands.md#inspect-or-pause-a-run)，也可以按[三机完整教程](../three-mac-acceptance/README.md)完成数据准备、容量检查、训练和恢复。

## 第三步，保留自己的 PyTorch 训练循环

你决定怎样读数据、组织样本、计算损失和更新参数。如果模型可以逐行独立计算，就用 [`parallelize` 包装编码器](01-code.md#path-a-wrap-a-normal-model-in-a-user-owned-python-loop)。Lulouchi 分配样本，按原顺序收齐输出，再回传梯度。即使 17 个样本分到多台机器上，损失函数仍可以一次比较全部 17 个输出。入门示例已经接入这个接口，自己的脚本也需要选定合适的切分位置。

训练态批归一化（BatchNorm）使用每次实际前向调用中的样本计算统计量。若要保留整批统计，可以[只拆分支持独立计算的层](09-global-batches.md#keep-training-batchnorm-on-the-whole-batch)。保留标签、优化器参数组、尾批和原有损失分母。若启用梯度重放，重放部分还须能确定性地重复计算，且没有副作用。

## 第四步，查看正式任务的结果

下面的命令适用于[通过 prepare 准备的任务](02-inaturalist.md)。请换成已有的探针目录和两次固定机器组合的训练目录。前面的入门示例使用另一种记录格式。

~~~sh
lulouchi inspect preflight runs/pair-probe
lulouchi inspect probe --require-complete runs/pair-probe
lulouchi inspect compare-fit runs/single-fit runs/pair-fit
~~~

- **内存是否足够？** 假设工作机总内存为 80 GiB，真实空闲 27 GiB，非活跃 28 GiB。若探针占用上限为 60%，就要预留 80 × 40% = 32 GiB，还差 5 GiB。非活跃页要等系统实际释放后才计入空闲。每台机器都必须保留超过 20% 的真实空闲。自动清理磁盘缓存的请求可能被跳过或被系统拒绝。[内存规则](01-commands.md#macos-memory-and-cache-controls)
- **探针是否完整？** Build 2 的分片试测超时后，可能同时出现 `plan_qualified=true` 和 `partial=true`。结果不完整或严格检查失败时，不能采用这份候选计划。仅凭超时无法断定 SSH 断链。
- **哪次更早完成？** `compare-fit` 的计时不包含同步、环境准备和探针。把这些时间算进去，训练吞吐量更高的组合也可能更晚完成第一轮。[历史案例](rc2-build3-three-macs.md)

## 可选的 Codex Skill

如果平时使用 Codex，可以让它梳理机器分工、审阅少量代码或解释运行记录。只在使用 Codex 的那台机器上安装 Skill 即可，各工作机只需训练环境。

先查看 [GitHub 上的技能说明](../../skills/lulouchi/SKILL.md)。将下面两行一起粘贴到 **Codex 对话框**。参数分别指定仓库、要安装的版本和技能目录。

~~~text
$skill-installer 请用以下参数从 GitHub 安装 Lulouchi 技能
--repo bluesbeyond/lulouchi-preview --ref release/0.8.1 --path skills/lulouchi
~~~

**该用哪个版本？** 运行 `lulouchi --version`，核对版本号和 Build 是否与 [SKILL.md](../../skills/lulouchi/SKILL.md) 开头的 `metadata` 一致。`v0.8.1` 标签创建时还没有这项技能，所以 0.8.1 Build 2 用户请使用 `release/0.8.1` 分支。

从下一版起，`--ref` 使用与框架相同的发行标签。发行页还会提供以 `-skill.zip` 结尾的离线包。先用发行说明中的摘要核对 `SHA256SUMS`，再按清单校验压缩包。解压到空目录，将其中的 `lulouchi` 文件夹复制到 `$CODEX_HOME/skills`，默认是 `~/.codex/skills`。只有使用 Codex 的机器需要这一步。

**如何升级？** 更新 wheel 不会改动已安装的 Skill。安装器遇到同名目录会停止。先把旧目录备份到技能目录之外，再安装匹配的新版本。确认能用后再处理备份。

下一条消息中输入 `$` 选择 Lulouchi，或直接以 `$lulouchi` 开头。若暂时找不到，可按[官方说明](https://learn.chatgpt.com/docs/build-skills)重启 Codex。下面三种问法可以任选一种。

> `$lulouchi` 我有一台 Mac Studio 和两台 MacBook。请按机器列出准备工作，先不连接、不启动。

> `$lulouchi` 编码器有训练态 BatchNorm，损失要比较整批向量。只读代码，看看哪些层适合分给另一台 Mac。

> `$lulouchi` 请比较这两份脱敏摘要，看看第三台 Mac 有没有让我更早完成。不要重跑。

由你决定提供哪些材料和执行哪些命令。请隐去凭据、主机名和私有路径，避免分享原始训练记录。详见[隐私说明](../lulouchi-skill-privacy.zh-CN.md)。需要反馈时，可以在 [GitHub Issues](https://github.com/bluesbeyond/lulouchi-preview/issues) 提供能复现问题的最小脱敏示例。
