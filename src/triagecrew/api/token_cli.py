"""Dev helper: print a token. Reads the key from TRIAGECREW_JWT_KEY; never prints the key."""

import argparse
import os

from triagecrew.api.auth import ROLES, issue_token

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sub", required=True)
    p.add_argument("--role", required=True, choices=ROLES)
    p.add_argument("--ttl-minutes", type=int, default=480)
    a = p.parse_args()
    print(issue_token(a.sub, a.role, a.ttl_minutes, os.environ.get("TRIAGECREW_JWT_KEY")))
