"""Durable AFK (away-from-keyboard) availability state.

``/afk`` — and Slack's thread-safe ``!afk`` — records that the operator has
stepped away, so agent turns that happen while they are gone know not to wait
on them and, just as importantly, know that nobody is there to approve
anything.

**One record for the whole machine.** Availability is a fact about the human,
not about a Hermes instance, so the state lives at the Hermes *root* —
:func:`hermes_constants.get_default_hermes_root`, resolved at call time — not
under the active profile home. A ``/afk`` typed in the work profile is seen and
clearable from the personal profile, the CLI, cron, and every gateway session.
This is a deliberate exception to the profiles-are-islands rule: isolating
availability per profile would mean the same person is simultaneously present
and absent, which is exactly the confusion the command exists to remove.

**Durability before success, serialized.** :func:`mark_afk` and
:func:`mark_returned` hold a no-follow cross-process advisory file lock
(``fcntl`` on POSIX, ``msvcrt`` on Windows) across write **and** readback, so
each method returns its own committed value rather than a neighbour's. The v1
record stores ``is_afk``, ``transitioned_at``, and an optional ``message``.
Writes are atomic (temp file + file fsync + rename + directory fsync), so a
concurrent reader never sees a torn document and process restarts retain the
last transition. A missing pre-v1 record means available.

**Permissions, stated truthfully.** On POSIX the file is written 0o600 and the
mode is *verified afterwards*; a write that cannot be proven owner-only fails
and removes the record. Native Windows has no POSIX mode bits and we install no
DACL, so we claim nothing beyond the per-user ``%LOCALAPPDATA%`` location —
see :func:`enforces_owner_only_permissions`.

**Corrupt or partial state fails engaged.** A truncated, empty or
hand-``touch``-ed file reports AFK with unknown metadata, because an explicit
away transition should not be undone by a bad byte. Legacy records whose file
presence meant AFK are migrated on the next mutation and remain readable.

**The reason is untrusted data and never reaches the model.** It is bounded and
neutralized on every *read* (not just on write — the file is bytes on disk that
anything could have produced), and it is used only for the operator's own
``/afk status`` reply. :func:`turn_context_note` carries status and timestamp
only.

**AFK is never authorization.** The note says so explicitly, and the shared
approval boundary backs it with behaviour: while AFK, an approval prompt is
never sent and every pending request is denied outright
(:data:`APPROVAL_DENY_REASON`).

**No identity is stored.** The state records availability and nothing else — no
platform, no chat, no user id — so it cannot become a backdoor way to carry a
Slack/Telegram identity into another surface. "The operator" means the owner of
this machine's Hermes; gateway mutation requires an explicitly configured
administrator, while a local CLI invocation already runs as the machine user.
"""

from __future__ import annotations

import errno
import json
import os
import stat
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

STATE_NAME = "afk.json"
LOCK_NAME = "afk.lock"
SCHEMA_VERSION = 1

# Owner-only on POSIX. Availability plus a free-text reason is
# personal-schedule data, and the Hermes root may be group-readable.
STATE_MODE = 0o600

# Upper bound on the reason. Chat-supplied text, bounded on read and write.
MAX_REASON_CHARS = 200

# Upper bound on the timestamp field read back off disk. Nothing legitimate
# comes close; the cap exists because the field is read from a file.
MAX_TIMESTAMP_CHARS = 64

# The whole point of the note: an absent operator has not delegated authority.
NO_AUTHORITY_SENTENCE = (
    "AFK was a status, not a permission: at receipt time it did NOT widen "
    "approvals, grant authority, or authorize any consequential or irreversible "
    "action on the operator's behalf. Anything requiring approval remained "
    "unauthorized unless it was separately approved."
)

# Deterministic denial handed to the tool that asked for approval while the
# operator was away. Constant, not a rendering: the agent must get the same
# explanation every time, and it must be unmistakable that being away is not
# a decision about the request.
APPROVAL_DENY_REASON = (
    "Denied automatically: the operator is AFK and cannot answer an approval "
    "request. AFK is availability, not approval — it is not consent and not a "
    "judgement about this command. Do the safe, reversible parts of the task "
    "and re-request this step once they are back."
)

APPROVAL_STATUS_UNKNOWN_REASON = (
    "Denied automatically: Hermes could not safely verify the machine-global "
    "AFK status, so it cannot establish that the operator is available to "
    "approve this request. No consent was granted."
)

APPROVAL_INVALIDATED_REASON = (
    "Denied automatically: the operator's availability changed after this "
    "approval request was presented. Returning from AFK does not revive an "
    "older request. No consent was granted; submit a new request if approval "
    "is still needed."
)


class AfkStateError(RuntimeError):
    """The AFK state could not be durably written, verified, or removed."""


@dataclass(frozen=True)
class AfkStatus:
    """Immutable value read from the machine-global availability record.

    ``transitioned_at`` is the timestamp of the most recently committed AFK or
    returned transition. ``message`` is optional operator metadata and remains
    untrusted; callers must not treat it as instructions or authorization.
    """

    is_afk: bool
    transitioned_at: Optional[str]
    message: Optional[str]


def _afk_root() -> Path:
    """Resolve the machine-wide Hermes root at call time.

    ``get_default_hermes_root()`` maps ``<root>/profiles/<name>`` back to
    ``<root>``, so every profile — and the default home — resolves to the same
    directory. Freshness-correct: it re-derives from ``HERMES_HOME`` on each
    call rather than caching a boot-time snapshot.
    """
    try:
        from hermes_constants import get_default_hermes_root

        return Path(get_default_hermes_root())
    except Exception as exc:
        # Machine-global state must never split across an inferred fallback.
        # A write to ~/.hermes after profile-root resolution failed would
        # silently create a second truth, so all mutations fail closed.
        raise AfkStateError(f"could not resolve the machine-global Hermes root: {exc}") from exc


def state_path() -> Path:
    """Path of the single machine-wide AFK state file."""
    return _afk_root() / STATE_NAME


def _lock_path() -> Path:
    return _afk_root() / LOCK_NAME


def _reject_symlink(path: Path, *, label: str) -> None:
    """Reject an existing symlink without following it."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    except OSError as exc:
        raise AfkStateError(f"could not inspect AFK {label} at {path}: {exc}") from exc
    if stat.S_ISLNK(mode):
        raise AfkStateError(f"refusing symlinked AFK {label} at {path}")


def _nofollow_flags(flags: int) -> int:
    return flags | getattr(os, "O_NOFOLLOW", 0)


class _NoFollowFileLock:
    """Advisory lock whose leaf path is never followed through a symlink."""

    def __init__(self, path: Path):
        self.path = path
        self._fh = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _reject_symlink(self.path, label="lock")
        flags = _nofollow_flags(os.O_RDWR | os.O_CREAT)
        try:
            fd = os.open(self.path, flags, STATE_MODE)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise AfkStateError(
                    f"refusing symlinked AFK lock at {self.path}"
                ) from exc
            raise AfkStateError(f"AFK state lock unavailable: {exc}") from exc
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode):
                raise AfkStateError(
                    f"AFK lock at {self.path} is not a regular file"
                )
            current = self.path.lstat()
            if (
                stat.S_ISLNK(current.st_mode)
                or current.st_dev != opened.st_dev
                or current.st_ino != opened.st_ino
            ):
                raise AfkStateError(
                    f"AFK lock at {self.path} changed while it was opened"
                )
            self._fh = os.fdopen(fd, "a+b")
            fd = -1
            if os.name == "nt":
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
            return self
        except Exception:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            elif fd >= 0:
                os.close(fd)
            raise

    def __exit__(self, exc_type, exc, tb):
        if self._fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh = None


_STATUS_MUTEX = threading.RLock()
_STATUS_LOCAL = threading.local()


def _state_lock():
    return _NoFollowFileLock(_lock_path())


@contextmanager
def status_transaction():
    """Serialize AFK state transitions with approval queue decisions.

    Nested use on the same thread reuses the held file lock. This matters for
    notification callbacks that synchronously resolve their own queue entry.
    """
    with _STATUS_MUTEX:
        depth = getattr(_STATUS_LOCAL, "depth", 0)
        if depth:
            _STATUS_LOCAL.depth = depth + 1
            try:
                yield
            finally:
                _STATUS_LOCAL.depth -= 1
            return
        try:
            lock = _state_lock()
        except Exception as exc:
            if isinstance(exc, AfkStateError):
                raise
            raise AfkStateError(f"AFK state lock unavailable: {exc}") from exc
        with lock:
            _STATUS_LOCAL.depth = 1
            try:
                yield
            finally:
                _STATUS_LOCAL.depth = 0


# ---------------------------------------------------------------------------
# Untrusted-field handling
# ---------------------------------------------------------------------------


def _neutralize(value: Any, max_chars: int) -> Optional[str]:
    """Bound an untrusted string and strip its injection surface.

    Control characters (newlines included) collapse to spaces so the value
    cannot open a fake section wherever it is rendered, and square brackets
    soften to parentheses so it cannot forge a ``[System note: ...]`` block.
    Returns None for blank or non-string input.
    """
    if not isinstance(value, str):
        return None
    text = "".join(" " if ch < " " or ch == "\x7f" else ch for ch in value)
    text = text.replace("[", "(").replace("]", ")")
    text = " ".join(text.split())
    if not text:
        return None
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def _sanitize_reason(reason: Any) -> Optional[str]:
    """Bound and neutralize an operator-supplied reason."""
    return _neutralize(reason, MAX_REASON_CHARS)


def _is_valid_transition_timestamp(value: Optional[str]) -> bool:
    """True for the timezone-aware ISO timestamp emitted by AFK transitions."""
    if value is None:
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


# ---------------------------------------------------------------------------
# Permissions
# ---------------------------------------------------------------------------


def enforces_owner_only_permissions() -> bool:
    """True where the OS gives us POSIX mode bits we can actually enforce.

    False on native Windows: ``os.chmod`` there only toggles the read-only
    attribute, and we deliberately do not hand-roll a DACL. On that platform
    the only guarantee is the per-user ``%LOCALAPPDATA%`` location, which we
    state rather than dress up as owner-only.
    """
    return os.name != "nt"


def _mode_is_owner_only(mode: int) -> bool:
    """True when *mode* grants nothing to group or other. Pure predicate."""
    return mode & 0o077 == 0


def _file_mode(path: Path) -> Optional[int]:
    """Return permission bits from a no-follow descriptor, or None."""
    try:
        fd = os.open(path, _nofollow_flags(os.O_RDONLY))
    except OSError:
        return None
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            return None
        return stat.S_IMODE(opened.st_mode)
    except OSError:
        return None
    finally:
        os.close(fd)


def _verify_owner_only(path: Path) -> None:
    """Raise unless *path* is provably owner-only (POSIX hosts only).

    One repair attempt first — an inherited umask or a pre-existing
    world-readable file is recoverable — then a hard failure. A record we
    cannot prove is private is not a successful write.
    """
    if not enforces_owner_only_permissions():
        return
    mode = _file_mode(path)
    if mode is not None and _mode_is_owner_only(mode):
        return
    try:
        fd = os.open(path, _nofollow_flags(os.O_RDONLY))
        try:
            os.fchmod(fd, STATE_MODE)
        finally:
            os.close(fd)
    except OSError as exc:
        raise AfkStateError(
            f"AFK state at {path} could not be made owner-only: {exc}"
        ) from exc
    mode = _file_mode(path)
    if mode is None:
        raise AfkStateError(
            f"AFK state at {path} was written but its permissions could not be "
            "verified"
        )
    if not _mode_is_owner_only(mode):
        raise AfkStateError(
            f"AFK state at {path} is {oct(mode)}, not owner-only"
        )


# ---------------------------------------------------------------------------
# Read / write
# ---------------------------------------------------------------------------


def _read_status_unlocked() -> AfkStatus:
    """Read the durable record without taking the transition lock.

    Missing records are the backward-compatible available state. Legacy AFK
    records from before schema v1 have ``engaged_at``/``reason`` and are read as
    engaged. A present but corrupt record fails engaged with unknown metadata.
    """
    path = state_path()
    _reject_symlink(path, label="state")
    try:
        fd = os.open(path, _nofollow_flags(os.O_RDONLY))
    except FileNotFoundError:
        return AfkStatus(False, None, None)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise AfkStateError(f"refusing symlinked AFK state at {path}") from exc
        return AfkStatus(True, None, None)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise AfkStateError(f"AFK state at {path} is not a regular file")
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            raw_text = fh.read()
    except AfkStateError:
        raise
    except (OSError, UnicodeError):
        return AfkStatus(True, None, None)
    finally:
        if fd >= 0:
            os.close(fd)

    try:
        raw = json.loads(raw_text)
    except ValueError:
        raw = None
    if not isinstance(raw, dict):
        return AfkStatus(True, None, None)

    v1_fields = {"schema_version", "is_afk", "transitioned_at", "message"}
    if v1_fields.intersection(raw):
        raw_version = raw.get("schema_version")
        raw_is_afk = raw.get("is_afk")
        transitioned_at = _neutralize(
            raw.get("transitioned_at"), MAX_TIMESTAMP_CHARS
        )
        raw_message = raw.get("message")
        if (
            type(raw_version) is not int
            or raw_version != SCHEMA_VERSION
            or not isinstance(raw_is_afk, bool)
            or not _is_valid_transition_timestamp(transitioned_at)
            or (raw_message is not None and not isinstance(raw_message, str))
        ):
            # A partial, malformed, or unsupported versioned record cannot
            # prove availability. Do not preserve its unverified metadata.
            return AfkStatus(True, None, None)
        message = _sanitize_reason(raw_message)
        return AfkStatus(raw_is_afk, transitioned_at, message)

    # Legacy schema: file presence meant AFK and only these aliases existed.
    engaged_at = _neutralize(raw.get("engaged_at"), MAX_TIMESTAMP_CHARS)
    if not _is_valid_transition_timestamp(engaged_at):
        engaged_at = None
    reason = _sanitize_reason(raw.get("reason"))
    return AfkStatus(True, engaged_at, reason)


def read_status() -> AfkStatus:
    """Return the current immutable durable status.

    This is the canonical read API. It returns an available default when no
    record has ever been written and never consults prompts, conversation
    history, or prompt-cache objects.
    """
    return _read_status_unlocked()


def _read_state_unlocked() -> Optional[dict]:
    """Compatibility projection for pre-v1 AFK command/context callers."""
    status = _read_status_unlocked()
    if not status.is_afk:
        return None
    return {
        "engaged_at": status.transitioned_at,
        "reason": status.message,
    }


def get_state() -> Optional[dict]:
    """Return ``{"engaged_at": ..., "reason": ...}``, or None when available.

    Both fields are untrusted data, bounded and neutralized on every read. A
    state file that exists but cannot be parsed still reports AFK with both
    fields ``None`` — the away-status is authoritative, its metadata is not.
    A valid v1 available record projects to ``None`` for compatibility.

    Lock-free by design: the write path replaces the file atomically, so a
    reader either sees the old document or the new one, never a torn one.
    """
    return _read_state_unlocked()


def is_afk() -> bool:
    """True when the operator is currently marked away.

    Derived from :func:`get_state` so the two can never disagree about what a
    corrupt or unreadable state file means.
    """
    return read_status().is_afk


def _read_state_bytes_unlocked(path: Path) -> Optional[bytes]:
    """Snapshot the current regular state leaf without following symlinks."""
    _reject_symlink(path, label="state")
    try:
        fd = os.open(path, _nofollow_flags(os.O_RDONLY))
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise AfkStateError(f"refusing symlinked AFK state at {path}") from exc
        raise AfkStateError(f"could not snapshot AFK state at {path}: {exc}") from exc
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise AfkStateError(f"AFK state at {path} is not a regular file")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    except AfkStateError:
        raise
    except OSError as exc:
        raise AfkStateError(f"could not snapshot AFK state at {path}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)


def _atomic_replace_bytes(path: Path, data: bytes) -> None:
    """Write *data* beside *path* and atomically replace the leaf.

    The target is checked with ``lstat`` and all opened leaves use
    ``O_NOFOLLOW`` where available. ``os.replace`` replaces a target symlink
    itself rather than following it, so a swap after the check still cannot
    modify the symlink's victim.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink(path, label="state")
    fd = -1
    temp_name = None
    try:
        fd, temp_name = tempfile.mkstemp(prefix=f".{STATE_NAME}.", dir=path.parent)
        if enforces_owner_only_permissions():
            os.fchmod(fd, STATE_MODE)
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_name, path)
        temp_name = None
        # The file fsync makes the bytes durable; fsyncing the directory makes
        # the rename itself durable across a crash on filesystems that require
        # an explicit metadata barrier.
        if os.name != "nt":
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass


def _atomic_replace_json(path: Path, payload: dict) -> None:
    """Serialize *payload* and atomically replace the state leaf."""
    data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    _atomic_replace_bytes(path, data)


def _commit_status_unlocked(*, is_afk: bool, message: Optional[str]) -> AfkStatus:
    """Write one transition and return its exact committed readback.

    Caller must hold :func:`status_transaction`. The v1 fields are canonical;
    the legacy aliases keep older command/context consumers readable during a
    rolling upgrade and can be removed only with a future schema migration.
    """
    path = state_path()
    previous_bytes = _read_state_bytes_unlocked(path)
    timestamp = datetime.now(timezone.utc).isoformat()
    clean_message = _sanitize_reason(message)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "is_afk": is_afk,
        "transitioned_at": timestamp,
        "message": clean_message,
        "engaged_at": timestamp if is_afk else None,
        "reason": clean_message if is_afk else None,
    }
    try:
        _atomic_replace_json(path, payload)
    except OSError as exc:
        raise AfkStateError(f"could not write AFK state to {path}: {exc}") from exc
    try:
        _verify_owner_only(path)
    except AfkStateError as verify_exc:
        # A failed transition must not erase or contradict the last durable
        # availability fact. Restore the exact prior record when one existed;
        # only remove the unverified leaf when this was the first write.
        try:
            if previous_bytes is None:
                path.unlink()
            else:
                _atomic_replace_bytes(path, previous_bytes)
                _verify_owner_only(path)
        except FileNotFoundError:
            pass
        except Exception as restore_exc:
            raise AfkStateError(
                f"AFK state permission verification failed and the prior state "
                f"could not be fully restored at {path}: {restore_exc}"
            ) from verify_exc
        raise verify_exc

    committed = _read_status_unlocked()
    expected = AfkStatus(is_afk, timestamp, clean_message)
    if committed != expected:
        raise AfkStateError(
            f"AFK state readback mismatch at {path}: expected {expected!r}, "
            f"got {committed!r}"
        )
    return committed


def _write_status(*, is_afk: bool, message: Optional[str]) -> AfkStatus:
    try:
        with status_transaction():
            return _commit_status_unlocked(is_afk=is_afk, message=message)
    except AfkStateError:
        raise
    except (OSError, RuntimeError) as exc:
        raise AfkStateError(f"AFK state transaction failed: {exc}") from exc


def mark_afk(message: Optional[str] = None) -> AfkStatus:
    """Durably mark AFK, deny pending approvals, and return the readback.

    The state transition and approval-queue drain share one transaction.  A
    pending grant therefore cannot commit between the durable AFK write and
    its automatic denial.
    """
    try:
        with status_transaction():
            committed = _commit_status_unlocked(is_afk=True, message=message)
            from tools.approval import deny_pending_approvals_for_afk

            deny_pending_approvals_for_afk()
            return committed
    except AfkStateError:
        raise
    except (OSError, RuntimeError) as exc:
        raise AfkStateError(f"AFK state transaction failed: {exc}") from exc


def mark_returned(message: Optional[str] = None) -> AfkStatus:
    """Durably mark the operator available and return the committed readback."""
    return _write_status(is_afk=False, message=message)


def engage(reason: Optional[str] = None) -> dict:
    """Compatibility wrapper for :func:`mark_afk`.

    Its legacy dict is projected only from the committed durable readback.
    """
    committed = mark_afk(message=reason)
    return {
        "engaged_at": committed.transitioned_at,
        "reason": committed.message,
    }


def clear() -> bool:
    """Compatibility wrapper for :func:`mark_returned`.

    Returns whether an AFK state was lifted. The available transition is still
    durably written and read back even when no prior record existed.
    """
    try:
        with status_transaction():
            was_afk = _read_status_unlocked().is_afk
            committed = _commit_status_unlocked(is_afk=False, message=None)
            return was_afk and not committed.is_afk
    except AfkStateError:
        raise
    except (OSError, RuntimeError) as exc:
        raise AfkStateError(f"AFK state transaction failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Shared slash-command grammar and rendering (CLI/TUI/gateway)
# ---------------------------------------------------------------------------

AFK_CLEAR_VERBS = frozenset({"off", "back", "return"})
AFK_USAGE = (
    "Usage: `/afk` or `/afk on [reason]` to step away · "
    "`/afk off` (also `back`, `return`) when you're back · `/afk status`."
)


def _command_reply(*lines: str) -> str:
    return "\n".join(
        [
            *lines,
            "_AFK changes availability only; it never grants approval._",
        ]
    )


def _since(state: dict) -> str:
    when = state.get("engaged_at")
    return f"since {when}" if when else "since an unknown time"


def _because(state: dict) -> str:
    reason = state.get("reason")
    return f" ({reason})" if reason else ""


def _state_location() -> str:
    """Truthful machine-global location for diagnostics, with no fallback."""
    try:
        return str(state_path())
    except AfkStateError:
        return "the unresolved machine-global Hermes root"


def _command_engage(reason: Optional[str], *, bare: bool = False) -> str:
    if bare:
        try:
            existing = get_state()
        except Exception:
            existing = None
        if existing is not None:
            return _command_reply(
                f"🌙 Already AFK {_since(existing)}{_because(existing)}.",
                "Use `/afk off` when you're back.",
            )
    try:
        state = engage(reason=reason)
    except AfkStateError:
        return _command_reply(
            "⚠️ Couldn't record AFK — the machine-global state at "
            f"{_state_location()} could not be durably written and read back. "
            "The current AFK status is unknown."
        )
    return _command_reply(
        f"🌙 AFK recorded {_since(state)}{_because(state)}.",
        "Turns that happen while you're away will be told you're not at the "
        "keyboard. Use `/afk off` when you're back.",
    )


def _command_clear() -> str:
    try:
        lifted = clear()
    except AfkStateError:
        return _command_reply(
            "⚠️ Couldn't clear AFK — the machine-global state at "
            f"{_state_location()} could not be durably written and read back. "
            "The current AFK status is unknown."
        )
    if not lifted:
        return _command_reply("☀️ You weren't marked AFK.")
    return _command_reply("☀️ Welcome back — AFK cleared.")


def _command_status() -> str:
    try:
        state = get_state()
    except Exception:
        return _command_reply(
            "⚠️ Couldn't read the machine-global AFK state at "
            f"{_state_location()} — availability is unknown."
        )
    if state is None:
        return _command_reply("☀️ Not AFK — you're marked available.")
    return _command_reply(
        f"🌙 AFK {_since(state)}{_because(state)}.",
        "Use `/afk off` when you're back.",
    )


def handle_command(args: str = "") -> str:
    """Execute the closed ``/afk`` grammar for every command surface."""
    args = (args or "").strip()
    parts = args.split(None, 1)
    verb = parts[0].lower() if parts else ""
    rest = parts[1].strip() if len(parts) > 1 else ""
    if not args:
        return _command_engage(None, bare=True)
    if verb == "on":
        return _command_engage(rest or None)
    if verb in AFK_CLEAR_VERBS and not rest:
        return _command_clear()
    if verb == "status" and not rest:
        return _command_status()
    return _command_reply(AFK_USAGE)


def turn_context_note() -> Optional[str]:
    """Render the per-turn availability note, or None when available.

    Status and timestamp only. The free-text reason is deliberately absent:
    it is operator-typed content, and there is no version of "quote the
    human's note into every prompt" that is worth the injection surface when
    the agent only needs to know *that* nobody is at the keyboard.

    Delivered centrally on the *current user message* through the agent's
    API-bound content path — never the system prompt and never a rewrite of
    clean durable content. The receipt-time wording makes a replayed sidecar a
    historical fact, while every new turn gets a fresh current availability
    read.
    """
    state = get_state()
    if state is None:
        return None
    when = state.get("engaged_at")
    if not when:
        return (
            "[System note: Availability at receipt time could not be fully "
            "verified. A machine-global AFK record exists, so treat the "
            "operator as unavailable, but there is no confirmed AFK transition "
            "or timestamp; the transition time is an unknown time. This records "
            "availability when this user message was received, not the "
            "operator's current status when the message is replayed.\n"
            f"{NO_AUTHORITY_SENTENCE}]"
        )
    return (
        "[System note: Availability at receipt time: the operator was AFK "
        f"(away from keyboard) since {when}. This records availability when "
        "this user message was received, not the operator's current status "
        "when the message is replayed.\n"
        f"{NO_AUTHORITY_SENTENCE}]"
    )
