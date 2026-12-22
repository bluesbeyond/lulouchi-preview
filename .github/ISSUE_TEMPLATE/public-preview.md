---
name: Public Preview feedback
about: Tell us about setup, a training run or a confusing instruction
title: "[Lulouchi] "
---

### What did you try?

Include the handbook section or the smallest example you can share.

### What did you expect? What happened?

If a command failed, copy only the relevant redacted error. A partial report is useful.

### Setup

- Output of `lulouchi --version`
- For an optional skill issue, the version and build in `SKILL.md` and the installation tag or branch
- macOS, Python and PyTorch versions
- Mac chips and memory sizes, with the coordinator first
- Single Mac, fixed pool or experimental worker changes

### Optional measurements

For a comparison, mention the model, precision, effective batch and sample count.
Separate the training window from setup and the time you spent waiting.
If you saw a numerical difference, say whether the physical calls and BatchNorm mode were the same.

**Privacy check** — Remove usernames, addresses, machine names, private paths and tokens.
Do not upload raw run directories, datasets, model weights or checkpoints.
