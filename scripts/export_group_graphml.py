"""Export one LongMemEval question's Graphiti graph from Neo4j to GraphML (for Gephi etc.).

Neo4j Browser renders at most 1,000 nodes, while a single question graph is ~2,000
(≈500 Episodic + ≈1,400 Entity). This writes the whole group: Episodic and Entity nodes,
MENTIONS (episode → entity) and RELATES_TO (entity → entity fact) edges with their
temporal fields.

Usage:
  python scripts/export_group_graphml.py e47becba            # → exports/lme_s_e47becba.graphml
  python scripts/export_group_graphml.py e47becba --no-episodes   # entity/fact layer only
"""

import argparse
import os
from pathlib import Path

import networkx as nx
from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent


def text(value) -> str:
    return '' if value is None else str(value)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('question_id')
    p.add_argument('--no-episodes', action='store_true', help='omit Episodic nodes and MENTIONS edges')
    p.add_argument('--out', default=None)
    p.add_argument('--neo4j-uri', default=os.getenv('NEO4J_URI', 'bolt://127.0.0.1:7687'))
    p.add_argument('--neo4j-password', default=os.getenv('NEO4J_PASSWORD', 'graphdb-lme'))
    args = p.parse_args()

    group_id = f'lme_s_{args.question_id}'
    out = Path(args.out) if args.out else ROOT / 'exports' / f'{group_id}{"_entities" if args.no_episodes else ""}.graphml'
    out.parent.mkdir(parents=True, exist_ok=True)

    g = nx.MultiDiGraph(group_id=group_id)
    with GraphDatabase.driver(args.neo4j_uri, auth=('neo4j', args.neo4j_password)) as driver:
        entities, _, _ = driver.execute_query(
            'MATCH (n:Entity {group_id: $g}) RETURN n.uuid AS id, n.name AS name, n.summary AS summary',
            g=group_id,
        )
        for r in entities:
            g.add_node(r['id'], kind='Entity', label=text(r['name']), summary=text(r['summary']))

        facts, _, _ = driver.execute_query(
            'MATCH (a:Entity {group_id: $g})-[r:RELATES_TO]->(b:Entity) '
            'RETURN a.uuid AS s, b.uuid AS t, r.uuid AS id, r.name AS name, r.fact AS fact, '
            'r.valid_at AS valid_at, r.invalid_at AS invalid_at, r.expired_at AS expired_at',
            g=group_id,
        )
        for r in facts:
            g.add_edge(
                r['s'], r['t'], key=r['id'], kind='RELATES_TO', label=text(r['name']), fact=text(r['fact']),
                valid_at=text(r['valid_at']), invalid_at=text(r['invalid_at']), expired_at=text(r['expired_at']),
            )

        if not args.no_episodes:
            episodes, _, _ = driver.execute_query(
                'MATCH (e:Episodic {group_id: $g}) RETURN e.uuid AS id, e.name AS name, '
                'e.content AS content, e.valid_at AS valid_at',
                g=group_id,
            )
            for r in episodes:
                g.add_node(
                    r['id'], kind='Episodic', label=text(r['name']), content=text(r['content']),
                    valid_at=text(r['valid_at']),
                )
            mentions, _, _ = driver.execute_query(
                'MATCH (e:Episodic {group_id: $g})-[m:MENTIONS]->(n:Entity) RETURN e.uuid AS s, n.uuid AS t',
                g=group_id,
            )
            for r in mentions:
                g.add_edge(r['s'], r['t'], kind='MENTIONS', label='MENTIONS')

    nx.write_graphml(g, out)
    kinds = [d['kind'] for _, d in g.nodes(data=True)]
    print(
        f'{out}: {kinds.count("Entity")} Entity + {kinds.count("Episodic")} Episodic nodes, '
        f'{len(facts)} RELATES_TO + {g.number_of_edges() - len(facts)} MENTIONS edges'
    )


if __name__ == '__main__':
    main()
