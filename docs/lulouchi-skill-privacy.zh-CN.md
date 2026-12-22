# Lulouchi 技能插件隐私说明

[English](lulouchi-skill-privacy.md) · [使用手册](manual/lulouchi-skill.zh-CN.md) · [反馈入口](https://github.com/bluesbeyond/lulouchi-preview/issues)

本说明适用于 Codex 中可选的 Lulouchi 技能插件。训练框架可以独立运行。

## 会用到哪些信息

安排训练时，技能可以根据你提供的机器分工、芯片、内存容量、已脱敏的 PyTorch 代码片段和配置给出建议。解读结果时，可以使用状态字段、计时、内存计数和样本数。文件里可能包含用户名、路径、机器名和地址。对外分享前请先删掉这些内容。

## 信息由谁处理

插件包含指引和参考文档。开发者没有为它设置接收数据的服务器、遥测、账号系统、定时任务或连接器。插件不会把报告传给 Lulouchi 维护者。维护者不会通过插件收到或留存你的提示词和训练记录。

你使用的宿主应用会依据账号和工作区设置处理提示词、提供的文件及相关工具输出。工具在本机执行时，会话内容仍可能经过在线服务处理。提供保密材料前，请查看 [OpenAI 隐私政策](https://openai.com/policies/privacy-policy/)和所在工作区的设置。

单独运行 Lulouchi 训练时，参与机器通过你配置的网络路径交换作业数据。各机器的管理者负责访问权限。训练文件、检查点和运行记录按你的保留及备份策略处理。卸载插件不会清除这些文件。

## 你可以控制什么

可以只提供合成案例，粘贴少量脱敏字段，限制文件访问，或拒绝执行命令。请勿提供凭据、私钥、敏感个人信息、私有数据集或模型权重。你可以移除技能或插件，并在宿主应用中管理历史会话和文件权限。

## 公开反馈由你决定

如果你主动在 [GitHub Issues](https://github.com/bluesbeyond/lulouchi-preview/issues) 发帖，GitHub、维护者和其他读者可以看到你的公开资料与帖文。维护者会用这些内容答复问题、改进项目。关闭问题后，帖文仍可能公开保留，直到被编辑或移除，具体以 [GitHub 的政策](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement)为准。可以自行编辑或通过 GitHub 请求移除。咨询隐私问题时，请只描述问题类型，避免在公开讨论区附带保密信息。
