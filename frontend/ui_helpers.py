"""Shared Streamlit UI helpers for safe API error handling."""

import streamlit as st
from frontend.api_client import ApiClientError


def safe_api_call(fn, *args, action_label: str = "API request", **kwargs):
    """Execute a BackendClient call, rendering st.error with status + detail on failure."""
    try:
        return fn(*args, **kwargs)
    except ApiClientError as exc:
        st.error(f"{action_label} failed ({exc.status_code}): {exc.detail}")
    except Exception as exc:
        st.error(f"{action_label} failed: {exc}")
    return None
