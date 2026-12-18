# forgeCORE Agent Instructions — Forge Engineering Hub

This file is forgeCORE's repository-local adoption of the Forge Engineering Hub
coordination protocol. It governs how agents coordinate across repositories; it
does not replace forgeCORE's source code, public API contracts, architecture
decisions, compatibility policy or validated evidence.

## Shared coordination point

- Project: https://github.com/users/NeonMC23/projects/6 (Project `6`, owner
  `NeonMC23`)
- Read the Project README first for the ecosystem overview, dependency
  registry, architecture decisions, roadmap links, workflow fields and current
  handoffs.
- GitHub/issues/Project records coordinate work. They do not override
  repository ownership, architecture decisions or published contracts.

## Operational journal (mandatory)

The Forge Engineering Hub is mandatory operational context for every
significant forgeCORE mission. A chat transcript alone is not an acceptable
substitute for a Hub record.

- At mission start, read the Hub README, repository instructions, relevant
  active/blocked/review items and linked issues, decisions, contracts and
  handoffs; check whether prior Hub information is stale.
- During a mission, record significant decisions, blockers, public contract
  changes, milestone progress, important commits/evidence, dependency-pin
  changes and cross-repository handoffs in the Hub when they occur.
- At coherent completion points, update repository/milestone/contract records
  with exact commits, validation evidence, limitations, remaining work and the
  next responsible owner.
- Before mission completion, verify that the Hub reflects the actual
  repository state and that no important decision, blocker or handoff remains
  only in a chat transcript.

## Ownership and boundaries

- Dependency direction is
  `RAMforge Studio → RAMforge → forgeCORE → llama.cpp/ggml → hardware`.
- forgeCORE owns native-safe abstractions, FFI boundaries, native resource
  lifecycle and ownership, registries, generations, leases, synchronization,
  completion semantics, deferred-release completion, copy/fork/COW primitives
  and native execution facts.
- RAMforge owns runtime policy, scheduling, admission, budgets, eviction,
  orchestration and supervision.
- RAMforge Studio orchestrates RAMforge and workflows; it must not become a
  direct forgeCORE dependency or access native internals directly.
- forgeCORE must not acquire dependencies on RAMforge or Studio.
- A Project card, issue, roadmap note or consumer request does not authorize a
  change to forgeCORE. Repository source, public APIs, architecture decisions
  and validated evidence remain authoritative over coordination-board
  summaries.
- A forgeCORE mission must not modify RAMforge or Studio repositories. Inspect
  their public state read-only when needed and coordinate changes through
  issues, comments or Project items owned by those repositories.

## Authentication and discovery

Use the existing authenticated GitHub CLI session when available. Never print,
commit, paste or otherwise expose authentication tokens.

```bash
gh auth status
gh project view 6 --owner NeonMC23 --format json
gh project field-list 6 --owner NeonMC23 --format json
gh project item-list 6 --owner NeonMC23 --limit 200 --format json
```

If an operation is denied, record the exact command, permission error and
affected resource; continue with what remains permitted. Do not request a new
credential integration or bypass missing scopes.

## Mission start checklist

1. Read this file, the Project README and the relevant active, blocked, review
   and recently updated Project items and linked issues.
2. Inspect local repository branch, HEAD, `git status --short --branch`,
   `git status`, worktree state, staged/unstaged diffs, untracked files and
   relevant existing instructions before editing.
3. Verify current `origin/main`/remote state through GitHub and local Git.
   Treat every HEAD or dependency snapshot as a dated observation that can
   become stale.
4. Check dependency pins read-only (for example RAMforge's `Cargo.toml` and
   `Cargo.lock` pin to forgeCORE, and forgeCORE's native pin/patch series) when
   they matter to the mission.
5. Check recent relevant changes in consumer repositories read-only; do not
   rely on old chat reports or stale Project descriptions.
6. Confirm the work respects repository ownership and existing unrelated work.
   If another repository must change, create or update a coordination handoff
   instead of modifying that repository.

## Git safety and preservation

- Preserve all existing commits, staged/unstaged changes and untracked files,
  including unrelated work.
- Do not use `git reset`, `git clean`, discard via `git checkout`, `git restore`
  on user changes, `git stash`, history rewriting, amend or force push.
- Do not silently overwrite existing instructions or documentation.
- Do not assume the worktree is clean; isolate only the mission's changes and
  commit them as coherent commit(s) without including unrelated changes.
- Do not create empty commits. Push only the mission's own commit when the
  remote and branch state make a normal fast-forward push safe and no
  unrelated pre-existing commits would be published. If push is blocked, keep
  the local commit and report the exact reason.
- All repository artifacts, code comments, documentation and reports generated
  by agents must be English-only.

## Contracts, evidence and publication

- Distinguish a **published contract** from a **validated capability**. An API
  existing or documented is not proof that it is validated.
- Classify evidence precisely: source inspection, compilation, unit test,
  integration test, hardware validation (including device/model/backend/
  settings and logs), or unverified. Never claim hardware validation from
  compilation or unit tests alone.
- Mark unverified cross-repository findings `UNVERIFIED`; the owning repository
  validates before implementation.
- Public API or integration-contract changes must record the exact contract
  and version, source commit, compatibility/migration impact, validation
  evidence, known limitations and consumer acknowledgment status.
- Prefer additive/versioned contracts consistent with forgeCORE's
  `docs/API_COMPATIBILITY.md`; do not silently change existing layouts,
  exhaustive enums, error prefixes or contract versions.

## Handoffs and status semantics

- Handoff status values are `OPEN`, `ACKNOWLEDGED`, `IN_PROGRESS`, `BLOCKED`,
  `RESOLVED`, `CLOSED`. Project workflow status values are separate
  (`Backlog`, `Ready`, `In Progress`, `Blocked`, `Review`, `Done`, `Deferred`);
  do not assume identical semantics.
- `Blocked` may mean awaiting an external owner's acknowledgment; never
  fabricate another conversation's acknowledgment. Publication does not equal
  adoption or integration.
- An issue handoff remains open until its defined required owner actions are
  actually completed; adopting agent instructions alone is not a reason to
  close a handoff or start implementation.
- Every handoff/status record must include: handoff status, source repository
  and observed branch/commit, consumer/target repository and revision if
  relevant, affected public contract/version, compatibility implications,
  validation evidence with evidence class, known limitations/unverified items,
  required next action, acknowledgment state and one next-action owner.
- Include the observation time or observed commit for every status snapshot.

## Mission completion

Publish a concise final report with:

- branch, final HEAD, commits and messages;
- push status and exact blocker if any;
- worktree status and whether pre-existing changes were preserved;
- completed scope and affected files/contracts;
- validation commands/results with evidence classification;
- remaining limitations and unverified claims;
- dependency/consumer implications and required follow-up;
- issue/Project updates performed and the next-action owner.

Update the relevant Project item only after the required repository/issue
actions have actually occurred. Do not mark work complete while consumer
confirmation or another required owner action remains outstanding.

## Shared Hub records

- Project: https://github.com/users/NeonMC23/projects/6
- Read current Project items/issues for active handoffs; do not copy transient
  issue statuses into forgeCORE as permanent state. Where coordination with
  RAMforge or Studio is needed, use the current issue/Project item or create a
  factual coordination comment/request instead of modifying those repositories.
