#!/usr/bin/env bash
# Start / stop the Graphiti Neo4j container (graph data persists in neo4j/data).
# Usage: scripts/neo4j.sh start|stop|status
set -euo pipefail
NAME=graphdb-neo4j

case "${1:?start|stop|status}" in
  start)
    docker start "$NAME" >/dev/null
    for _ in $(seq 1 60); do
      if docker exec "$NAME" cypher-shell -u neo4j -p graphdb-lme "RETURN 1" >/dev/null 2>&1; then
        echo "Neo4j ready: http://127.0.0.1:7474  bolt://127.0.0.1:7687  (neo4j / graphdb-lme)"
        exit 0
      fi
      sleep 2
    done
    echo "Neo4j did not become ready in 120 s; see: docker logs $NAME" >&2; exit 1
    ;;
  stop)
    docker stop -t 120 "$NAME" >/dev/null && echo "Neo4j stopped"
    ;;
  status)
    docker ps -a --filter "name=^${NAME}$" --format '{{.Names}}: {{.Status}}'
    ;;
  *) echo "usage: $0 start|stop|status" >&2; exit 2 ;;
esac
