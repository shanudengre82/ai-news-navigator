"""Who may run admin actions, such as collecting new papers on demand."""

from __future__ import annotations


def parse_admins(*names: str | None) -> frozenset[str]:
    """Hugging Face usernames, each argument one name or a comma-separated list. Case does not matter on the Hub."""
    return frozenset(n.strip().lower() for part in names for n in (part or "").split(",") if n.strip())


def is_admin(username: str | None, admins: frozenset[str] | None) -> bool:
    """`admins=None` means the app runs without sign-in (on your own machine), where everyone is the admin.
    An empty set means nobody is."""
    if admins is None:
        return True
    return bool(username) and username.strip().lower() in admins
