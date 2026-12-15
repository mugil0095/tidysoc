"""Makes a login token. Uses TRIAGECREW_JWT_KEY, or asks for it (hidden); never prints the key.

  python -m triagecrew.api.token_cli --sub alice --role approver
"""

import argparse
import getpass
import os

from triagecrew.api.auth import ROLES, issue_token

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sub", required=True)
    p.add_argument("--role", required=True, choices=ROLES)
    p.add_argument("--ttl-minutes", type=int, default=480)
    a = p.parse_args()
    key = os.environ.get("TRIAGECREW_JWT_KEY") or getpass.getpass("Paste the login key (hidden), then Enter: ").strip()
    print(issue_token(a.sub, a.role, a.ttl_minutes, key))
