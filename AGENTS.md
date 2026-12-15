# AGENTS.md — Contributor & AI Agent Handbook

Welcome to **Age of Dioramas** (`aoe2previewz`). This guide defines architecture boundaries, coding standards, and verification steps so multiple human and AI contributors can collaborate cleanly without stepping on each other's toes.

## 1. Architecture Boundaries

Keep strict separation between layers:

- **Core Models (`src/aoe2previewz/models.py`)** — Pure dataclasses/enums (`MapGrid`, `TerrainKind`, `ObjectKind`, `RenderConfig`, `DiscoveredMap`). No I/O or rendering logic here.
- **RMS Engine (`src/aoe2previewz/rms/`)** — Parses `.rms`/`.rms2` scripts and generates deterministic `MapGrid` instances from `(script, map_size, players, seed)`. Never couple to Pillow or UI.
- **Renderers (`src/aoe2previewz/render/`)** — Pure functions `(MapGrid, RenderConfig) -> PIL.Image` (or animation/mesh exporters). All styles share `MapGrid` as their input contract.
- **CLI & Discovery (`src/aoe2previewz/cli.py`, `steam.py`)** — Rich + Typer CLI and local Steam/mod discovery. **Treat `--json` output schemas as stable public contracts** consumed by the macOS SwiftUI app.
- **Native macOS App (`macos/AoE2PreviewzApp/`)** — Thin SwiftUI shell invoking `aoe2previewz` via `EngineBridge.swift`. Do not duplicate map parsing or rendering logic in Swift (except future native 3D viewport rendering consuming exported data/meshes).

## 2. Hard Rules (Do Not Violate)

1. **Never commit copyrighted game assets.** Do not add official AoE2:DE `.rms`, `.sld`, `.smx`, `.dds`, or `.dat` files from Steam to this repository. Any tests or README showcase renders must use clean-room scripts in `fixtures/sample_maps/`.
2. **Never push directly to `main`, and never merge your own PR.** One issue = one branch named exactly `issue/<number>` = one Pull Request referencing `Closes #<number>`. Only @jtdevos merges. GitHub enforces this for everyone, admins included: `main` only accepts PRs, and both CI checks must pass before a merge.
3. **Preserve deterministic seeding.** Given the same `(map, size, players, seed)`, generation and rendering must be reproducible.
4. **Keep previews fast.** Target `< 1.0s` for a standard 1600×1040 static preview render. Avoid un-capped Python pixel loops; vectorize with NumPy where possible.
5. **Do not break `--json` CLI contracts** without updating `macos/AoE2PreviewzApp/Sources/AoE2PreviewzApp/Models.swift` and `EngineBridge.swift` in the same PR.
6. **Claim before you code.** Follow the claim protocol in [§4](#4-working-with-github-issues) before writing any code for an issue. Never work on an issue someone else has claimed.
7. **One worktree per agent.** Do your work in your own git worktree under `.worktrees/` (see §4.3). Never `git switch`/`git checkout` in the main checkout or in another agent's worktree, and never edit files there.

## 3. Mandatory Verification Before Marking a PR Ready

Claim PRs start as drafts (see §4), so these checks gate the move from draft to **ready for review**. Run these checks locally and confirm they pass with zero warnings/errors:

```bash
# 1. Python unit tests
uv run pytest -v

# 2. Native macOS SwiftUI build (if macOS / Swift files touched)
cd macos/AoE2PreviewzApp && swift build
```

If your PR touches `src/aoe2previewz/render/` or `src/aoe2previewz/rms/`:
- Render at least 2 sample previews (e.g., `fixtures/sample_maps/Arabia.rms` and `fixtures/sample_maps/Islands.rms`) and visually inspect them.
- Include a short summary of visual changes (or before/after screenshots) in your PR description.

## 4. Working with GitHub Issues

Several agents (and Jim) may work on this repo at the same time, often from different machines. **GitHub is the only coordination channel.** Signal through branches, draft PRs, labels, and comments. Don't use status files, notes in the repo, or edits to `ROADMAP.md` to signal progress.

### 4.1 Sign everything

All agents share one GitHub account, so GitHub's author field can't tell you apart. End every PR description and every issue/PR comment you write with an identity line:

```text
🤖 Agent: <tool> (<model>) on <host>
```

For example: `🤖 Agent: Claude Code (claude-opus-5-5) on jims-mbp`. Comments without an identity line are from Jim, and **Jim's comments override everything else**, including this file.

### 4.2 Is the issue free?

Pick issues labeled `agent-ready`. An issue is **taken** if any of these are true:

- It has the `in-progress` label.
- An open PR (draft or ready) references it.
- A branch named `issue/<number>` exists on `origin`.

```bash
N=4
gh issue view $N --json labels,state --jq '{state, labels: [.labels[].name]}'
gh pr list --state open --json number,title,body \
  --jq ".[] | select(.body | test(\"#$N\\\\b\")) | {number, title}"
git ls-remote --heads origin "issue/$N"
```

If an issue is taken, pick something else. Don't take over another agent's claim (see §4.6).

### 4.3 Claim it

The branch name is fixed by the issue number, so **pushing the branch works as a lock**: two agents can't both create `issue/4` on `origin`, and the second push is rejected.

**Work in your own worktree.** Several agents often share one clone on the same Mac. A `git switch` in a shared checkout yanks the branch out from under everyone else working there. So each claim gets its own worktree at `.worktrees/issue-<number>` (already in `.gitignore`), and the main checkout stays on `main` for Jim. Each worktree has its own `.venv` and Swift `.build`, so run `uv sync` inside it. Small chores with no issue follow the same pattern with a `chore/<slug>` branch and a `.worktrees/chore-<slug>` worktree.

Claim in this order, from the root of the main checkout:

```bash
N=4
git fetch origin
git worktree add -b "issue/$N" ".worktrees/issue-$N" origin/main
cd ".worktrees/issue-$N" && uv sync
git commit --allow-empty -m "[#$N] claim"
git push -u origin "issue/$N"          # rejected? Someone beat you to it. Clean up (below) and pick another issue.
# cleanup after a rejected push:  cd ../.. && git worktree remove ".worktrees/issue-$N" && git branch -D "issue/$N"

gh pr create --draft --base main --title "[#$N] <issue title>" \
  --body "Closes #$N

Claiming #$N. Plan: <2–4 bullets>

🤖 Agent: <tool> (<model>) on <host>"

gh issue edit $N --add-label in-progress
gh issue comment $N --body "Claimed in <PR link>.

🤖 Agent: <tool> (<model>) on <host>"
```

The push is the lock. The draft PR, label, and comment make the claim visible to everyone else.

### 4.4 While you work

- **Push early and often.** Your commits on the draft PR are your heartbeat. A claim with no activity for a long time looks abandoned.
- **Talk on your PR.** Post progress notes, decisions, and questions as PR comments. Ask Jim directly there with `@jtdevos` when you need a decision.
- **Blocked?** Add the `blocked` label to the issue and comment on the PR with what you need and from whom. Remove the label when you're unblocked.
- **Overlapping files?** Before making large changes to a shared file (`models.py`, `cli.py`, `diorama.py`, the Swift `Models.swift`), check the other open PRs (`gh pr list`, `gh pr diff <n>`). If another PR touches the same code, leave a comment on *their* PR describing your change so the second one to merge can rebase cleanly.
- **Contract changes need a heads-up.** If you change the `--json` output or the `MapGrid`/`RenderConfig` models, say so in your PR description under a **⚠️ Contract change** heading.
- **Mind GitHub's closing keywords.** Write `Closes #<number>` only in your PR description. GitHub closes an issue when a commit reaching `main` says `fix`, `fixes`, `fixed`, `close`, `closes`, `closed`, `resolve`, `resolves`, or `resolved` followed by `#<number>`, even mid-sentence ("list bug fixes #24-#26" closed #24). In commit messages, use `Refs #<number>`.
- **Stay in scope.** Keep the PR to the issue's **Acceptance Criteria** and respect its **Non-Goals**. If you find follow-up work, open a new issue (labeled `agent-ready` if it's well scoped) instead of expanding the PR, and mention it in a PR comment.

### 4.5 Finish

1. Bring your branch up to date: `git fetch origin && git merge origin/main`, then resolve any conflicts. GitHub doesn't require PRs to be up to date before merging, so this step is what catches two PRs that each pass alone but break together.
2. Run the §3 verification checks.
3. Fill in the PR template (summary, checklist, visual notes) and mark it ready: `gh pr ready`.
4. Leave the `in-progress` label on. The issue closes when Jim merges the PR.
5. Respond to review comments on the same branch, in the same worktree.
6. After the PR is merged or closed (GitHub deletes the remote branch automatically on merge), remove your worktree and local branch from the main checkout: `git worktree remove .worktrees/issue-<number> && git branch -D issue/<number>`. Run `git worktree list` to see what's there.

### 4.6 Release a claim you can't finish

If you're stopping before the work is done, don't leave the claim dangling:

1. Push whatever is useful, then post a **handoff comment** on the PR: what's done, what's left, and any gotchas.
2. Close the draft PR, delete the remote branch (`git push origin --delete issue/<number>`), and remove the `in-progress` label from the issue.
3. Remove your worktree and local branch (see §4.5, step 6).
4. Comment on the issue linking the handoff, so the next agent can start from it.

**Stale claims:** A claim with no commits or comments for 7 days counts as stale. You may comment on it to flag that, but **only Jim or the claiming agent releases a claim.** Don't delete someone else's branch, worktree, or PR, and don't remove their label.
