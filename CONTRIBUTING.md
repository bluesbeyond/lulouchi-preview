# Contributing to Lulouchi

Open an issue with the release tag, macOS, Python and PyTorch versions, the topology, and concise steps to reproduce. State whether the issue occurs with one Mac, with a fixed pool, or when membership changes. Add a short redacted log or replay, and separate observed results from expected results. Keep credentials, private addresses, data and weights in your own workspace.

For an unusual backend or transport failure, add a short case under [lulouchi/misc](lulouchi/misc/README.md). Describe the affected versions, smallest synthetic input, independent reference, failure criterion, mitigation and outstanding hardware checks. Record layout metadata only. Remove host names, boot IDs, environment paths, private captures and serialized tensors before sharing.

For a patch, include the commands you used to check it. Changes to batching, transport, or recovery should show that the sample sequence and native training semantics are preserved. Documentation patches should include a working command sequence from the tagged checkout. Link the original source and retain applicable notices for any third-party material.

If a command, report field or safety rule changes, update the [optional skill](skills/lulouchi/SKILL.md) and both quick starts in the same patch. Run `python tools/release.py check` with the [release tools](docs/releasing.md) installed. The framework and skill ship together under one tag.

By submitting original work for inclusion, you agree to license it under the project's [BSD-3-Clause license](LICENSE). Only submit material you have the right to contribute. For attribution and licensing reports, see the [third-party notices](NOTICE.md#report-a-rights-or-attribution-concern).
