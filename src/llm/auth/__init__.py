"""可选的本地凭据库、Google OAuth 和 Antigravity 支持。"""

from .antigravity import AntigravityAuthResolver, AntigravityCredentials
from .manager import AuthManager, AuthStoreError
from .quota import QuotaBucket, retrieve_user_quota_summary
from .schema import ApiKeyCredential, AuthStore, Credential, CredentialType, OAuthCredential

__all__ = [
    "AntigravityAuthResolver", "AntigravityCredentials", "ApiKeyCredential", "AuthManager",
    "AuthStore", "AuthStoreError", "Credential", "CredentialType", "OAuthCredential",
    "QuotaBucket", "retrieve_user_quota_summary",
]
