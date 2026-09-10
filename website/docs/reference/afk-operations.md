---
sidebar_position: 12
title: "AFK Operations"
description: "Operate, verify, and roll back the durable machine-global AFK state"
---

# AFK Operations

AFK records that the person who owns this Hermes installation is away from the keyboard. It is availability only. It never grants approval or widens an agent's authority.

## Supported command forms

AFK is a messaging-gateway command. It is not an interactive CLI or TUI command.

| Command | Result |
|---------|--------|
| `/afk` | Mark AFK if not already AFK. |
| `/afk on` | Mark AFK. |
| `/afk on [reason]` | Mark AFK and store an optional bounded reason for status replies. |
| `/afk status` | Read the current durable state without changing it. |
| `/afk off` | Mark available. |
| `/afk back` | Same as `/afk off`. |
| `/afk return` | Same as `/afk off`. |

Commands are case-insensitive and ignore leading, trailing, and repeated whitespace. Extra arguments outside this grammar return the usage text and do not change state. AFK remains dispatchable while an agent turn is busy.

Slack blocks native slash commands inside threads. Use the equivalent bang forms there: `!afk`, `!afk on [reason]`, `!afk status`, `!afk off`, `!afk back`, and `!afk return`. Outside threads, `/hermes afk ...` reaches the same handler. Other messaging gateways use `/afk ...`.

## Required administrator access

AFK changes one machine-global record, so gateway use always requires an explicit administrator for the current scope. The backward-compatible unrestricted slash-command mode does not bypass this rule, and adding `afk` to `user_allowed_commands` does not grant access.

For Slack, configure the caller's Member ID under the correct scope:

```yaml
gateway:
  platforms:
    slack:
      extra:
        allow_admin_from:
          - "U01ABC2DEF3"       # DMs
        group_allow_admin_from:
          - "U01ABC2DEF3"       # channels, group DMs, and threads
```

DM and group scope are separate. Use `/whoami` in the exact target to verify which policy applies.

## Persisted-state semantics

The authoritative record is `get_default_hermes_root()/afk.json`, not the active profile's home. On a standard Unix install this is `~/.hermes/afk.json`. Native Windows uses the default Hermes root under `%LOCALAPPDATA%`.

The version 1 record stores `schema_version`, `is_afk`, `transitioned_at`, and an optional sanitized `message`. It also carries legacy aliases so an AFK record remains readable during a rolling update. Marking available writes and verifies an explicit available transition instead of deleting unrelated state.

Each transition holds one cross-process lock across the atomic write and exact read-back. A success reply is built only from the value read back after the write. The state therefore survives new sessions, profile changes, gateway restarts, and fresh process instances.

On Linux and macOS the state file is written with mode `0600` and verified after replacement. State and lock symlink leaves are rejected. Native Windows does not provide the same POSIX mode guarantee, so Hermes relies on the per-user state location and makes no owner-only ACL claim.

## Visibility to other profiles, including Jelly

Every normal agent turn on the machine reads the same record at the turn boundary. This includes turns handled by another named profile such as Jelly, plus API, TUI/Desktop, ACP, cron, CLI, and gateway sessions.

Only status and the verified transition time enter the API-bound turn sidecar. The optional reason is never sent to the model. The sidecar does not alter the system prompt, cached prompt prefix, authored history, tool list, role, profile, scope, or permissions. Jelly receives availability context only. Jelly receives no AFK write handle and no added authority.

## Approval and failure behavior

While AFK, approval requests are denied before any interactive prompt or notification is presented. Engaging AFK also denies pending approval requests. Every provisional once, session, or always grant is checked again against AFK before it can be used or persisted. Each request is bound to the durable availability transition timestamp observed when it is presented, so even a brief cross-process AFK-on/AFK-off interval invalidates that request. Returning from AFK does not revive an older request; the operation must submit a new request.

Failures are fail-closed:

- A root-resolution, write, permission, or committed-read-back failure returns an unknown-status message, never a success claim. A failed permission check restores the exact prior record when one existed.
- An existing record that cannot be read, plus an empty, truncated, malformed, or undecodable record, is treated as AFK with unknown metadata. Bad bytes or an unreadable leaf cannot silently turn an away state into availability.
- If the machine-global root or status cannot otherwise be resolved at an approval boundary, the request is denied and no approval prompt is sent.
- Invalid command grammar returns usage and changes nothing.

## Activation and restart expectations

A command transition itself needs no restart. The next status query and the next agent turn read the new durable state.

Code deployment is different. Gateway command modules load when the gateway process starts. After installing a commit that adds, changes, reverts, or removes AFK support, restart the gateway once from an authorized messaging target:

```text
/restart
```

The restart drains active runs before replacing the process. When operating from a control session that would be terminated with the gateway, use an external service supervisor instead. Do not claim activation until the new gateway process is healthy and a separate `!afk status` or `/afk status` query returns the expected persisted state.

Adding AFK through `/hermes afk ...` does not require a Slack app-manifest change because `/hermes` is the existing compatibility command. A separately registered native `/afk` would require manifest regeneration and app update, but that is not the supported form documented here.

## Exact rollback procedure

Use the commit that introduced AFK on the deployed branch as `<AFK-release-commit>` and the actual deployment remote and branch as `<remote>` and `<deployed-branch>`.

1. Before reverting, query `!afk status` or `/afk status` and capture the exact state path while the AFK module is still available:

   ```bash
   AFK_STATE="$(python3 -c 'from agent.afk import state_path; print(state_path())')"
   printf '%s\n' "$AFK_STATE"
   ```

2. Revert only the AFK release commit, review the staged result, and push the revert:

   ```bash
   git revert <AFK-release-commit>
   git diff HEAD^ --check
   git push <remote> HEAD:<deployed-branch>
   ```

3. Deploy that reverted branch through the same checkout or installer used for the release, then issue `/restart` from an authorized gateway target. Read back the new process health and command availability.

4. Retain `afk.json` by default. A build with no AFK feature ignores it, and retaining the dedicated record avoids deleting unrelated Hermes data. There is no SQLite, session, config, credential, or client-data migration to reverse.

5. If and only if rolling back to a legacy AFK build that treats any `afk.json` presence as away, and the pre-revert status query proved the operator was available, move only this dedicated file to a timestamped sibling before restarting the legacy build:

   ```bash
   AFK_BACKUP="${AFK_STATE}.rollback-$(date -u +%Y%m%dT%H%M%SZ)"
   mv "$AFK_STATE" "$AFK_BACKUP"
   printf '%s\n' "$AFK_BACKUP"
   ```

   Do not remove `state.db`, `config.yaml`, profile directories, or any other Hermes data. If the pre-revert status was AFK, leave the record in place so the legacy build preserves the safer away state.

The release task or change record must replace the placeholders with the exact commit hash, remote, branch, deployment step, and read-back evidence used for that installation.
