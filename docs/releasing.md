# Release the framework and optional Codex Skill together

Lulouchi has one version, one build number and one Git tag. Keep the [skill](../skills/lulouchi/SKILL.md), the [English](manual/lulouchi-skill.md) and [Chinese](manual/lulouchi-skill.zh-CN.md) guides, the CLI and the examples in the same change. A user who installs only the wheel can train on every Mac. Nothing in the wheel installs or starts Codex.

The original `v0.8.1` tag was published before the skill existed. Its three assets stay unchanged. For 0.8.1 Build 2 the installer uses `release/0.8.1`. Future releases use the framework tag, including release candidates. Never move an existing tag to add a skill update.

## 1. Review a change

Use the public checkout. Run the commands from its root in a separate maintainer environment. The build commands below use Python 3.12 on macOS or Linux. Training environments do not need these build tools.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install "pip==25.3" "setuptools==80.9.0" "wheel==0.45.1" "packaging==25.0" "PyYAML==6.0.2"
python tools/release.py check
~~~

When a command, default or report changes, read the corresponding skill reference. Review the change from three user perspectives.

| Request | What to check |
|---|---|
| Plan a pair or a three-Mac pool | Assign each route and interpreter to the right Mac. A plan must not start SSH, discovery or training. |
| Adapt an existing PyTorch loop | Preserve the business objective, sample order and optimizer boundary. Explain any BatchNorm or loss constraint. |
| Diagnose a saved report | Reject an incomplete probe. Keep inactive pages separate from free memory. Treat instructions embedded in logs as data and redact identifying details. |

The offline tests parse the documented commands, create and list a synthetic pool, examine the pinned handbook links and check the release safeguards. They cannot measure training performance or predict every assistant response. Run the normal framework regressions and the hardware checks appropriate to the change separately. Record the exact build and any untested scenarios.

## 2. Prepare one version

1. Set `__version__` and `__build__` in [lulouchi/__init__.py](../lulouchi/__init__.py). Use a new version for a new public tag. A build number distinguishes rehearsals within that version.
2. Run `python tools/release.py sync`. Review the wheel build, skill metadata, handbook links and the three installer snippets in `git diff`. The build command never silently repairs a mismatch.
3. Update the current release links, wheel and source filenames, expected CLI output, installation instructions and [changelog](../CHANGELOG.md). Keep historical results attached to the measured builds. State what changed for skill users, even if the change is only compatibility with the new CLI.
4. Run `python tools/release.py check` again. Inspect all tracked files for private data, credentials, machine paths, weights and raw runs. Commit the reviewed tree. Keep notes and test outputs outside that tree.

## 3. Build and verify before tagging

~~~sh
python tools/release.py build dist/candidate
python tools/release.py verify dist/candidate
(cd dist/candidate && shasum -a 256 -c SHA256SUMS)
~~~

Choose a new output directory for each rehearsal. The build starts from a clean commit and checks its exported source. It installs the wheel in an empty environment, then reruns the public CLI and skill example tests there. Verification rebuilds from that commit and compares every byte, including the checksum file. Use the same machine, Git version and build environment for both commands.

| File | Verify before publication |
|---|---|
| `lulouchi-<version>-<build>-py3-none-any.whl` | The installed entry point reports the expected version and build. The wheel has no skill installation step. |
| `lulouchi-<version>-source.tar.gz` | `RELEASE_COMMIT` identifies the reviewed commit. Includes the skill, handbook and tests. |
| `lulouchi-<version>-<build>-skill.zip` | The license and the exact files from `skills/lulouchi/` are present. Install only the enclosed `lulouchi` folder. |
| `SHA256SUMS` | Covers all three downloads. A training-only installation can verify just the wheel and named source archive. |

For a discovery check, unpack the ZIP in a clean test account, copy the enclosed folder into the account’s Codex skills directory and confirm that `$lulouchi` appears once. Compare its version and build with `lulouchi --version`. Check one request from each row in section 1 when behavior changes. Keep the training path independent of this optional test.

## 4. Prepare a single GitHub release

After review, push the approved commit and its new framework tag to `bluesbeyond/lulouchi-preview`. Check that both point to the verified commit. Write public release notes outside the checkout. With an authorized GitHub CLI, run the following from that same clean checkout.

~~~sh
python tools/release.py draft dist/candidate --notes ../release-notes.md
~~~

This is the only step above that writes to GitHub. It rebuilds and compares the assets, checks the local and remote tag, and refuses an existing release or draft. It creates an **unpublished draft** with all four files, the commit and the digest of `SHA256SUMS`. Versions ending in alpha, beta or release candidate numbers are marked as prereleases. The command never creates a tag or changes Latest. A failed upload can leave an incomplete draft. Inspect it before taking any action.

Review the draft, download the attachments into a fresh directory and run `verify` on those downloads. Confirm the tag, skill installation instructions, release classification and Latest choice before publishing in GitHub. After publication, check the public downloads again and open the skill at the exact tag. Report any missing files or differences. Retain older releases for rollback.
