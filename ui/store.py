"""Where rig profiles are kept.

On your own computer they are files in ``profiles/``. Online, one server is
shared by every visitor, so each visitor's profiles stay in their own session.
"""

from __future__ import annotations

from urllib.parse import urlparse

import streamlit as st

from core import profiles

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_local() -> bool:
    """Whether the app is open on the computer it runs on.

    Anything else, including an unknown address, counts as online.
    """
    return urlparse(st.context.url or "").hostname in _LOCAL_HOSTS


def load_profiles() -> dict[str, profiles.RigProfile]:
    """Profiles this visitor may use, by name."""
    return profiles.load_all() if is_local() else dict(st.session_state.get("_session_profiles", {}))


def save_profile(profile: profiles.RigProfile) -> None:
    """Keep a profile, replacing one with the same name."""
    if is_local():
        profiles.save(profile)
    else:
        st.session_state["_session_profiles"] = load_profiles() | {profile.name: profile}
