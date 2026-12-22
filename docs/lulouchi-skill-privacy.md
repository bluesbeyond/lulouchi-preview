# Privacy notice for the Lulouchi skill

[简体中文](lulouchi-skill-privacy.zh-CN.md) · [User guide](manual/lulouchi-skill.md) · [Support](https://github.com/bluesbeyond/lulouchi-preview/issues)

This notice covers the optional Lulouchi skill plugin for Codex. The Lulouchi training framework can run independently of the plugin.

## What the skill uses

To plan a job, the skill can use the machine roles, chip and memory figures, sanitized snippets of PyTorch code and configuration you choose to provide. To explain a completed run, it can use selected status fields, timings, memory counters and sample counts. Local files may also contain usernames, paths, hostnames or addresses. Remove those details before sharing a report.

## Who handles the information

The plugin contains instructions and references. It has no developer-operated server, telemetry collector, account system, scheduled job or connector. The skill does not send reports to the Lulouchi maintainers. The maintainers receive and retain no prompts or training records through the plugin.

Your host application processes prompts, supplied files and relevant tool output under your account and workspace settings. Local tool execution does not guarantee that the conversation stays on your device. Review the [OpenAI privacy policy](https://openai.com/policies/privacy-policy/) and the settings for your workspace before supplying confidential information.

When you run Lulouchi training separately, the machines you configure exchange job data through the routes you choose. Their operators control access to those computers. Training files, checkpoints and reports remain subject to your own retention and backup policy. Removing the plugin does not remove these files.

## Your choices

You can start with synthetic examples, paste a few redacted fields, limit file access or decline tool execution. Do not provide credentials, private keys, sensitive personal information, private datasets or model weights. You can remove the skill or plugin and use your host application's controls to manage chat history and file permissions.

## Optional public support

If you choose to open a [GitHub issue](https://github.com/bluesbeyond/lulouchi-preview/issues), GitHub, project maintainers and other readers can see your public profile and what you post. Maintainers use this information to respond and improve the project. Issues may remain visible after closure until edited or removed, subject to [GitHub's policies](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement). Edit your post or request removal through GitHub. For a privacy question, use the issue tracker with a generic description and no confidential details.
