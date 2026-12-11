#!/bin/sh
# Nightly pg_dump of the case database; keeps the newest 7 dumps.
set -eu
while true; do
  f="/backups/triagecrew-$(date +%Y%m%d-%H%M%S).sql.gz"
  pg_dump -h postgres -U triagecrew -d triagecrew | gzip > "$f.part" && mv "$f.part" "$f" && echo "backup $f"
  ls -1t /backups/triagecrew-*.sql.gz | tail -n +8 | xargs -r rm -f
  sleep 86400
done
