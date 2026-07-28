import os
import re
import requests
import streamlit as st
from typing import Tuple, Optional

GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_ENDPOINT = "https://www.googleapis.com/oauth2/v2/userinfo"


def init_auth_session_state():
    """Initializes Streamlit session state for authentication."""
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "user_email" not in st.session_state:
        st.session_state.user_email = None
    if "user_name" not in st.session_state:
        st.session_state.user_name = None
    if "user_picture" not in st.session_state:
        st.session_state.user_picture = None
    if "auth_error" not in st.session_state:
        st.session_state.auth_error = None


def is_valid_gmail(email: str) -> bool:
    """
    Validates if an email address is a valid email string.
    Accepts standard Gmail addresses (@gmail.com) or Google Workspace emails.
    """
    if not email or not isinstance(email, str):
        return False
    email_regex = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(email_regex, email.strip()))


def login_with_email(email: str, name: Optional[str] = None) -> bool:
    """
    Logs in a user directly with a Google email address.

    Args:
        email: Google / Gmail email address string.
        name: Optional display name.

    Returns:
        True if login succeeded, False otherwise.
    """
    clean_email = email.strip().lower()
    if not is_valid_gmail(clean_email):
        st.session_state.auth_error = "Please enter a valid Google email address (e.g. user@gmail.com)."
        return False

    display_name = name if name else clean_email.split('@')[0].replace('.', ' ').title()
    avatar_url = f"https://api.dicebear.com/7.x/initials/svg?seed={display_name}"

    st.session_state.authenticated = True
    st.session_state.user_email = clean_email
    st.session_state.user_name = display_name
    st.session_state.user_picture = avatar_url
    st.session_state.auth_error = None
    return True


def get_google_auth_url(client_id: str, redirect_uri: str) -> str:
    """
    Generates official Google OAuth 2.0 Authorization Consent URL.
    """
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "https://www.googleapis.com/auth/userinfo.email https://www.googleapis.com/auth/userinfo.profile",
        "access_type": "offline",
        "prompt": "consent"
    }
    req = requests.Request("GET", GOOGLE_AUTH_ENDPOINT, params=params)
    return req.prepare().url


def handle_google_oauth_callback(client_id: str, client_secret: str, redirect_uri: str) -> bool:
    """
    Checks URL query parameters for Google OAuth authorization code and fetches user profile.
    """
    query_params = st.query_params
    if "code" in query_params and not st.session_state.authenticated:
        code = query_params["code"]
        try:
            # Exchange auth code for access token
            token_response = requests.post(
                GOOGLE_TOKEN_ENDPOINT,
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "code": code,
                    "grant_type": "authorization_code",
                    "redirect_uri": redirect_uri
                },
                timeout=10
            )
            token_json = token_response.json()
            access_token = token_json.get("access_token")

            if access_token:
                # Fetch user info using access token
                user_info_resp = requests.get(
                    GOOGLE_USERINFO_ENDPOINT,
                    headers={"Authorization": f"Bearer {access_token}"},
                    timeout=10
                )
                user_data = user_info_resp.json()
                
                email = user_data.get("email")
                name = user_data.get("name")
                picture = user_data.get("picture")

                if email:
                    st.session_state.authenticated = True
                    st.session_state.user_email = email
                    st.session_state.user_name = name or email.split('@')[0].title()
                    st.session_state.user_picture = picture or f"https://api.dicebear.com/7.x/initials/svg?seed={email}"
                    st.session_state.auth_error = None
                    # Clear query params after successful OAuth callback
                    st.query_params.clear()
                    return True
            else:
                st.session_state.auth_error = "Failed to obtain access token from Google."
        except Exception as e:
            st.session_state.auth_error = f"Google OAuth Authentication error: {str(e)}"
    return False


def logout():
    """Logs out the current user and clears session state."""
    st.session_state.authenticated = False
    st.session_state.user_email = None
    st.session_state.user_name = None
    st.session_state.user_picture = None
    st.session_state.auth_error = None
