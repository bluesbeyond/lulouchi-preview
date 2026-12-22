# 在 Codex 中快速组织多台 Mac 协同训练

[English](lulouchi-skill.md) · [英文手册](README.md) · [隐私说明](../lulouchi-skill-privacy.zh-CN.md)

手头有一台正在训练的 Mac Studio，旁边还有一台闲着的 MacBook。怎么让它帮忙？**Lulouchi 技能插件**可以在 Codex 中给你一份按机器分工的操作清单，指出现有 PyTorch 代码最少改哪里，再教你判断多一台机器究竟省了多少时间。

**无需雷雳 5（Thunderbolt 5，TB5），也无需远程直接内存访问（Remote Direct Memory Access，RDMA）。** [已有的机器组合](machine-groups.md#group-b--three-mac-elasticity-group)用过雷雳 4 和 USB4 直连。主控机需要通过安全外壳协议（Secure Shell，SSH）连接到每台可信的工作机，每台 Mac 也要能放下一份完整模型。实际速度与网络、计算量和等待梯度返回的时间有关。

## 三方各做什么

| 谁 | 负责什么 |
|---|---|
| 你 | 选机器和数据，定义样本分组、损失与更新方式，决定何时连接和运行。 |
| Codex 中的技能插件 | 阅读你提供的材料，建议机器分工和最小改动，解释已有运行结果。 |
| Lulouchi 框架和 PyTorch | 执行训练、分发计算、收齐输出和梯度，按配置执行安全检查。 |

插件无需独立智能体或后台调度服务。准备完成后，可以关闭 Codex，从自己的终端启动训练。训练循环里没有 AI 调用。如果只想手动操作，直接按[标准手册](01-commands.md#download-and-verify-the-release)运行即可。

## 安装和调用

本页介绍技能插件 0.1.0，适配 [Lulouchi 0.8.1 Public Preview Build 2](https://github.com/bluesbeyond/lulouchi-preview/releases/tag/v0.8.1)。技能与训练框架分别安装。安装技能不会替你装好 PyTorch，也不会自动配置远程登录。

使用独立技能时，先查看[技能目录](../../skills/lulouchi/SKILL.md)。可以在 Codex 中对内置安装器说下面这句话。

~~~text
$skill-installer 请从 github.com/bluesbeyond/lulouchi-preview 安装技能，分支 release/0.8.1，目录 skills/lulouchi。
~~~

如有需要，新开一个会话。输入 `$` 选择 Lulouchi。独立安装时可用 `$lulouchi`。通过插件安装时，Codex CLI 可能显示 `$lulouchi:lulouchi`。两种方式选一种即可。这里介绍的是可选接入方式，公共目录上架状态以实际审核结果为准。

## 第一步，先分工，暂不连接

> $lulouchi 我有一台 Mac Studio 和两台 MacBook，分别能用雷雳 4 和 USB4。现在 PyTorch 脚本在单机能跑。请按机器列出准备工作和最小改动，先不连接、不启动。

主控机也参与计算。主控加两个工作机共有三份模型。每台 Mac 通过 PyTorch 的 Metal Performance Shaders（MPS）后端调用自己的 GPU。三台内存分别使用，不能把容量相加来放一份超大的模型。

| 机器 | 需要核对的事项 |
|---|---|
| Studio 主控机 | 现有训练脚本、每条 SSH 连接的目标、实际路由和主控机对应的源地址。 |
| MacBook W1 | 机器自己的 Python 绝对路径，匹配的 wheel 和依赖，真实空闲内存。 |
| MacBook W2 | 单独检查同样的事项。一次前向处理多少样本，可以与 W1 不同。 |

核对[连接和环境](../three-mac-acceptance/README.md)后，可以在主控机新建资源池文件。下方的 `HOST` 是经过核实的工作机登录目标，`BIND` 是主控机发起这条连接时使用的源 IP，`PY` 是工作机上的 Python 绝对路径。手册中各机本地读图的案例要求使用相同地址族的具体 IP。不要把私钥放进提示词。

~~~sh
lulouchi pool write studio.toml \
  --worker W1 "$HOST1" "$BIND1" "$PY1" \
  --worker W2 "$HOST2" "$BIND2" "$PY2"
lulouchi pool list studio.toml
~~~

预期按顺序看到 `local、W1、W2`。双机只保留 W1 参数，并去掉该行末尾的续行符。列出这个静态文件只能说明配置写对了。执行 `train status` 时才会实际连接并检查，配置了模型工厂时会运行相应代码。没有配置工厂时只检查恒等模型，无法据此判断真实训练能否装入内存。

## 第二步，保留自己的 PyTorch 循环

> $lulouchi 我的编码器里有训练态 BatchNorm，损失要比较整批向量。只读代码，找出适合交给另一台 Mac 的部分。

如果样本能独立前向，可以[包装编码器](01-code.md#path-a-wrap-a-normal-model-in-a-user-owned-python-loop)，按原顺序收齐结果后只计算一次损失。批归一化（BatchNorm）在训练时使用当前前向调用里的样本统计量。需要保留整批统计时，可以[只切分支持的独立层](09-global-batches.md#keep-training-batchnorm-on-the-whole-batch)。保留标签、优化器参数组、尾批和原始损失分母。使用梯度重放的计算段还必须可重复，没有副作用。

新项目可先用[入门示例](01-commands.md#run-on-one-mac)。已有项目保留原目录，只改确认能拆分的部分。仅换一个启动命令，无法让任意 Python 程序自动并行。

## 第三步，看多一台机器到底值不值

> $lulouchi 这里有预检记录和两份训练摘要。解释内存判断，算算这次多加一台机器有没有提前完成。不要重跑。

如果已安装可信的 Lulouchi，可以直接查看本地记录。下面三行分别查看预检、完整探针和两次固定训练。请替换成自己的目录。

~~~sh
lulouchi inspect preflight runs/pair-probe
lulouchi inspect probe --require-complete runs/pair-probe
lulouchi inspect compare-fit runs/single-fit runs/pair-fit
~~~

- **内存。** 用一个合成例子说明。工作机有 80 GiB 内存，真实空闲 27 GiB，非活跃 28 GiB。探针占用上限设为 60% 时，需保留 80 × 40% = 32 GiB，仍差 5 GiB。等系统实际释放后，下一次测量才会计入。每台机器都必须保留超过 20% 的真实空闲。默认的自动磁盘缓存请求有可能跳过或被系统拒绝。[内存规则](01-commands.md#macos-memory-and-cache-controls)
- **探针。** Build 2 的分片试测超时后，可能同时出现 `plan_qualified=true` 和 `partial=true`。结果不完整或严格检查失败时，不能用这份候选计划训练。时间预算耗尽也不能直接推断为断链。
- **耗时。** `compare-fit` 的计时不包含同步、环境准备和探针。判断首次完成时间还要看完整时间线。多一台 Mac 可能提高训练吞吐量，却让第一次任务更晚完成。[历史案例](rc2-build3-three-macs.md)

技能不会自动建立远程连接、启动作业或公开报告。需要反馈时，请自行选择是否通过 [Issues](https://github.com/bluesbeyond/lulouchi-preview/issues) 分享脱敏后的最小案例，不要上传凭据或可识别的训练记录。
