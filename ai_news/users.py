"""Who is asking, their warnings, and who is blocked.

A user is a Hugging Face account, or for API and MCP callers (which have no login) a keyed hash of their network
address; the address itself is never stored. `UserBook` counts warnings and keeps them in a JSON file, with a copy in a
private Hugging Face dataset because a Space's disk is wiped on every restart. `Accounts` adds the app's rules: who
must sign in, and who may see the traces.

Everything here runs in the main process, never in the ZeroGPU worker, so a warning cannot get lost in a fork.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import tempfile
import threading
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger(__name__)

USERS_FILE = "users.json"
MAX_PROMPT_CHARS = 200
SYNC_SECONDS = 10    # at most one upload in this time, however many warnings arrive
RETRY_SECONDS = 60


@dataclass(frozen=True)
class User:
    id: str
    name: str
    kind: str  # "hf" | "network" | "local" | "unknown" (no usable address: never counted, or strangers would share it)


@dataclass(frozen=True)
class Standing:
    warnings: int = 0
    limit: int = 3
    blocked: bool = False


class Remote(Protocol):
    def load(self) -> dict | None: ...
    def save(self, data: dict) -> None: ...


class HubFile:
    """The copy in a private dataset repo."""

    def __init__(self, repo: str, token: str | None):
        self.repo, self.token = repo, token

    def _api(self):
        from huggingface_hub import HfApi
        api = HfApi(token=self.token)
        api.create_repo(self.repo, repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(self.repo, repo_type="dataset").private:
            raise PermissionError(f"{self.repo} is public; usernames and prompts are only saved to a private dataset")
        return api

    def load(self) -> dict | None:
        """The saved data, or None when there is none yet. Raises when it cannot tell."""
        api = self._api()
        if not api.file_exists(self.repo, USERS_FILE, repo_type="dataset"):
            return None
        path = api.hf_hub_download(self.repo, USERS_FILE, repo_type="dataset", force_download=True)
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def save(self, data: dict) -> None:
        self._api().upload_file(path_or_fileobj=json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8"),
                                path_in_repo=USERS_FILE, repo_id=self.repo, repo_type="dataset",
                                commit_message="Update warnings")


def _checked(data: Any) -> dict:
    if not (isinstance(data, dict) and isinstance(data.get("users"), dict) and isinstance(data.get("key"), str)):
        raise ValueError("not a users file")
    return data


class UserBook:
    def __init__(self, path: Path, limit: int = 3, remote: Remote | None = None):
        self.path, self.limit, self.remote = Path(path), max(1, int(limit)), remote
        self._lock = threading.RLock()
        self._changed = threading.Event()
        self._loaded = remote is None  # nothing is uploaded before the saved copy was read, so it can't be erased
        self._data = self._read_local() or {"key": secrets.token_hex(16), "users": {}}
        if remote is not None:
            self._load_remote()

    # ---- storage ----
    def _read_local(self) -> dict | None:
        if not self.path.exists():
            return None
        try:
            return _checked(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            aside = self.path.with_suffix(".unreadable.json")
            log.error("could not read %s (%s); keeping it as %s and starting empty", self.path, e, aside.name)
            try:
                os.replace(self.path, aside)
            except OSError:
                log.exception("could not set the unreadable users file aside")
            return None

    def _write_local(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".users-")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)
        except OSError as e:  # the warning still counts in memory
            log.warning("could not write %s: %s", self.path, e)

    def _load_remote(self) -> bool:
        try:
            saved = self.remote.load()
            if saved is not None:
                _checked(saved)
        except Exception as e:
            log.error("could not load the saved warnings (%s); nothing is uploaded until that works", e)
            return False
        with self._lock:
            if saved is not None:
                self._merge(saved)
            self._loaded = True
            self._write_local()
        return True

    def _merge(self, saved: dict) -> None:
        """Take over the saved copy and add what happened here before it could be read."""
        mine, same_key = self._data["users"], saved["key"] == self._data["key"]
        self._data = deepcopy(saved)
        for uid, u in mine.items():
            if uid.startswith("net:") and not same_key:
                continue  # hashed with another key: it can never match again
            old = self._data["users"].get(uid)
            if old is None:
                self._data["users"][uid] = u
                continue
            old["warnings"] += [w for w in u["warnings"] if w not in old["warnings"]]
            old["warnings"].sort(key=lambda w: w["ts"])
            old["blocked_at"] = old["blocked_at"] or u["blocked_at"]
            if old["blocked_at"] is None and len(old["warnings"]) >= self.limit:
                old["blocked_at"] = old["warnings"][-1]["ts"]

    def sync(self) -> bool:
        """Upload the current state; False when it has to be tried again."""
        if self.remote is None:
            return True
        if not self._loaded and not self._load_remote():
            return False
        with self._lock:
            data = deepcopy(self._data)
        try:
            self.remote.save(data)
            return True
        except Exception as e:
            log.error("could not save the warnings to the dataset (%s); trying again", e)
            return False

    def start(self) -> None:
        """Keep the remote copy up to date from a background thread."""
        if self.remote is None:
            return
        if not self._loaded:
            self._changed.set()  # keep trying to read it even if nobody is warned

        def loop() -> None:
            while True:
                self._changed.wait()
                self._changed.clear()
                if self.sync():
                    time.sleep(SYNC_SECONDS)
                else:
                    self._changed.set()
                    time.sleep(RETRY_SECONDS)

        threading.Thread(target=loop, name="users-sync", daemon=True).start()

    # ---- users ----
    def network_id(self, address: str) -> str:
        with self._lock:
            key = self._data["key"]
        return hmac.new(key.encode(), address.encode(), hashlib.sha256).hexdigest()[:12]

    def standing(self, user: User) -> Standing:
        with self._lock:
            u = self._data["users"].get(user.id)
            return Standing(len(u["warnings"]), self.limit, u["blocked_at"] is not None) if u \
                else Standing(limit=self.limit)

    def warn(self, user: User, rule: str, prompt: str) -> Standing:
        """Add one warning; the last allowed one blocks the user. `prompt` must already be redacted."""
        if user.kind == "unknown":
            return Standing(limit=self.limit)
        with self._lock:
            u = self._data["users"].setdefault(user.id, {"warnings": [], "blocked_at": None})
            u.update(name=user.name, kind=user.kind)
            if u["blocked_at"] is None:  # attempts that were already running when the block fell change nothing
                now = int(time.time())
                u["warnings"].append({"ts": now, "rule": rule, "prompt": prompt[:MAX_PROMPT_CHARS]})
                if len(u["warnings"]) >= self.limit:
                    u["blocked_at"] = now
                    log.warning("user %s is blocked after %d warnings", user.name, len(u["warnings"]))
                self._write_local()
                self._changed.set()
            return self.standing(user)

    def unblock(self, user_id: str) -> bool:
        """Clear a user's warnings and block."""
        with self._lock:
            if self._data["users"].pop(user_id, None) is None:
                return False
            self._write_local()
            self._changed.set()
            return True

    def people(self) -> list[dict]:
        """Everyone with a warning: blocked first, then the most recently warned."""
        with self._lock:
            out = [{"id": uid, **deepcopy(u)} for uid, u in self._data["users"].items()]
        return sorted(out, key=lambda u: (u["blocked_at"] is None, -(u["warnings"][-1]["ts"] if u["warnings"] else 0)))


class Accounts:
    def __init__(self, book: UserBook, login_required: bool, on_space: bool, admins: tuple[str, ...] = ()):
        self.book, self.login_required, self.on_space = book, login_required, on_space
        self.admins = {a.strip().lower() for a in admins if a.strip()}

    def identify(self, profile: Any | None, request: Any | None, *, api: bool = False) -> User | None:
        """The user behind an event, or None when they must sign in first."""
        if profile is not None:
            return User(f"hf:{profile.get('sub') or profile.username}", str(profile.username), "hf")
        if self.login_required and not api:
            return None
        if not self.on_space and not self.login_required:
            return User("local", "local", "local")
        address = _caller_address(request, behind_proxy=self.on_space)
        prefix = "api" if api else "visitor"
        if address is None:
            return User("net:unknown", f"{prefix}-unknown", "unknown")
        digest = self.book.network_id(address)
        return User(f"net:{digest}", f"{prefix}-{digest}", "network")

    def is_admin(self, profile: Any | None) -> bool:
        """Checked on the server by everything that shows traces or changes a block. Closed unless it is certain."""
        if profile is not None:
            return str(profile.username).lower() in self.admins
        return not self.login_required and not self.on_space  # running on your own computer


def _caller_address(request: Any | None, behind_proxy: bool) -> str | None:
    """The caller's public address, or None when there is none. On a Space the connection comes from a proxy, so its
    private address is skipped (counting it would block every caller at once) and the forwarded ones are read from the
    end: the proxy adds the last one, while a caller can make up the earlier ones."""
    hosts = [getattr(getattr(request, "client", None), "host", None)]
    if behind_proxy:
        headers = {str(k).lower(): str(v) for k, v in dict(getattr(request, "headers", None) or {}).items()}
        hosts += reversed(headers.get("x-forwarded-for", "").split(","))
    return next((a for a in map(_public_address, hosts) if a), None)


def _public_address(host: Any) -> str | None:
    try:
        ip = ipaddress.ip_address(str(host).strip())
    except ValueError:
        return None
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if not ip.is_global:
        return None
    # one IPv6 customer holds a whole /64, so a single address in it means little
    return str(ipaddress.ip_network((ip, 64), strict=False)) if ip.version == 6 else str(ip)
