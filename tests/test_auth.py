import sys
import os

# Add parent directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.auth import is_valid_email_format, get_google_auth_url

def test_auth_module():
    print("1. Testing email validation...")
    assert is_valid_email_format("user@gmail.com") == True, "Valid gmail rejected"
    assert is_valid_email_format("alex.developer@company.org") == True, "Valid corporate email rejected"
    assert is_valid_email_format("invalid-email-format") == False, "Invalid email accepted"
    assert is_valid_email_format("") == False, "Empty email accepted"
    print("   Email validation functions passed.")

    print("2. Testing Google OAuth URL generation...")
    url = get_google_auth_url("dummy_client_id", "http://localhost:8501")
    assert "accounts.google.com" in url, "Google auth URL missing endpoint"
    assert "dummy_client_id" in url, "Google auth URL missing client_id"
    print("   Google OAuth URL generator passed.")

    print("[SUCCESS] All auth unit tests passed cleanly!")

if __name__ == "__main__":
    test_auth_module()
