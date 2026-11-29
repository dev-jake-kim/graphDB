"""Does information that CONNECTS the retrieved seeds help more than the same amount of
non-connecting information?  (Graphiti graphs built in this repo: LongMemEval_s or MuSiQue.)

Per question the seed information is fixed in every condition:
  fixed  = top-10 facts + top-20 entities from Graphiti hybrid search (BM25 + cosine,
           BGE cross-encoder rerank, no BFS). Seed nodes S = endpoints of the fixed facts
           plus the fixed entities.
Only the K extra facts differ:
  fixed_only   no extra facts
  connect      facts on <=3-hop paths (undirected, in this question's graph) that merge seed
               components; shortest paths first, ties by mean question-fact cosine. If every
               reachable merge is done, remaining slots take facts between already-connected
               nodes (still connecting information).
  nonconnect   facts with exactly one endpoint in S and the other endpoint a fresh node used
               by only one seed component, so no two components get joined. Chosen to match
               the connect facts' question-cosine one-to-one (nearest neighbour), so the
               amount and relevance of added information is the same; only connectivity differs.
  relevance    reranked facts 11-20 of the same search (standard Graphiti top-20 without BFS).
connect and nonconnect always add the same number of facts (k_eff <= K).

Benchmarks (--benchmark):
  lme      LongMemEval_s, groups lme_s_<id>, LongMemEval's facts prompt with Current Date
  musique  MuSiQue-Ans subset (data/musique_subset.json, scripts/build_musique_graph.py),
           groups musique_<id>, document-facts prompt; gold = answer + aliases

Outputs (resumable):
  results/conn_<benchmark>_contexts.jsonl  one line per question: condition contexts + graph stats
  results/conn_<benchmark>_answers.csv     one row per (question, condition): Qwen2.5-14B answer
Writes results/.conn_<benchmark>_done when every question has all conditions answered.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
from openai import AsyncOpenAI

from graphiti_core import Graphiti
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.search.search_config import (
    EdgeReranker, EdgeSearchConfig, EdgeSearchMethod,
    NodeReranker, NodeSearchConfig, NodeSearchMethod, SearchConfig,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_lme import PROMPT_FACTS, ZEP_CONTEXT, SerializedBGEReranker, fmt_date  # noqa: E402
from build_lme_graph import parse_questions  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'results'
CONDITIONS = ['fixed_only', 'connect', 'nonconnect', 'relevance']
PROMPT_DOC_FACTS = (
    'I will give you several facts extracted from documents. Please answer the question based on '
    'the relevant facts. Answer with a short phrase.\n\n\nFacts:\n\n{}\n\nQuestion: {}\nAnswer:'
)
BENCHMARKS = {'lme': 'lme_s_', 'musique': 'musique_'}


def load_items(benchmark: str) -> list[dict]:
    if benchmark == 'lme':
        return json.loads((ROOT / 'data/longmemeval_s.json').read_text())
    items = []
    for x in json.loads((ROOT / 'data/musique_subset.json').read_text()):
        gold = x['answer'] + (f' (also accepted: {"; ".join(x["answer_aliases"])})' if x['answer_aliases'] else '')
        items.append({'question_id': x['id'], 'question': x['question'], 'answer': gold,
                      'question_type': x['id'].split('__')[0], 'question_date': ''})
    return items


def answer_prompt(benchmark: str, context: str, item: dict) -> str:
    if benchmark == 'lme':
        return PROMPT_FACTS.format(context, item['question_date'], item['question'])
    return PROMPT_DOC_FACTS.format(context, item['question'])


HUBS = {'user', 'assistant'}
logger = logging.getLogger('connectivity_experiment')

ANSWER_FIELDS = ['question_id', 'question_type', 'is_abstention', 'question', 'question_date',
                 'gold_answer', 'condition', 'k_added', 'answer', 'context_facts', 'seed_components',
                 'disconnected_seed_pairs', 'added_mean_cosine', 'prompt_tokens', 'completion_tokens']


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def seed_stats(seeds: set[str], edges: list[tuple[str, str]]) -> dict:
    g = nx.Graph()
    g.add_nodes_from(seeds)
    g.add_edges_from(edges)
    sizes = [len(c & seeds) for c in map(set, nx.connected_components(g)) if c & seeds]
    total = math.comb(len(seeds), 2)
    return {'seed_components': len(sizes),
            'disconnected_seed_pairs': total - sum(math.comb(n, 2) for n in sizes)}


def select_connect(G: nx.MultiGraph, seeds: set[str], fixed: set[str], ecos: dict, k: int):
    """Greedy shortest-path merging of seed components (<=3 hops), then internal fill."""
    H = nx.Graph()
    H.add_nodes_from(seeds)
    for _, _, d in G.edges(data=True):
        if d['uuid'] in fixed:
            H.add_edge(d['s'], d['t'])
    chosen: list[str] = []
    used = set(fixed)

    def best_edge(u, v):
        cands = [d for d in G.get_edge_data(u, v).values() if d['uuid'] not in used]
        return max(cands, key=lambda d: ecos[d['uuid']]) if cands else None

    while len(chosen) < k:
        comps = [c for c in nx.connected_components(H) if c & seeds]
        if len(comps) < 2:
            break
        label = {n: i for i, c in enumerate(comps) for n in c}
        best = None  # (length, -mean_cos, path)
        for i, comp in enumerate(comps):
            dist, paths = nx.multi_source_dijkstra(G, comp, cutoff=3)
            for node, length in dist.items():
                j = label.get(node)
                if j is None or j <= i or length == 0 or length > k - len(chosen):
                    continue
                p = paths[node]
                es = [best_edge(a, b) for a, b in zip(p, p[1:])]
                if any(e is None for e in es):
                    continue
                score = (length, -float(np.mean([ecos[e['uuid']] for e in es])))
                if best is None or score < best[:2]:
                    best = (*score, p, es)
        if best is None:
            break
        for (a, b), e in zip(zip(best[2], best[2][1:]), best[3]):
            H.add_edge(a, b)
            used.add(e['uuid'])
            chosen.append(e['uuid'])
    if len(chosen) < k:  # internal edges among already-connected context nodes
        nodes = set(H.nodes)
        internal = sorted((d for _, _, d in G.edges(data=True)
                           if d['uuid'] not in used and d['s'] in nodes and d['t'] in nodes
                           and d['s'] != d['t']), key=lambda d: -ecos[d['uuid']])
        for d in internal[:k - len(chosen)]:
            chosen.append(d['uuid'])
            used.add(d['uuid'])
    return chosen


def select_nonconnect(G: nx.MultiGraph, seeds: set[str], fixed: set[str], ecos: dict,
                      targets: list[float], exclude: set[str]):
    """Dangling facts (one seed endpoint, one fresh endpoint), cosine-matched to targets.
    `exclude` (the connect facts) keeps the two added sets disjoint."""
    H = nx.Graph()
    H.add_nodes_from(seeds)
    for _, _, d in G.edges(data=True):
        if d['uuid'] in fixed:
            H.add_edge(d['s'], d['t'])
    comp_of = {n: i for i, c in enumerate(nx.connected_components(H)) for n in c}
    cands = []
    for _, _, d in G.edges(data=True):
        if d['uuid'] in fixed or d['uuid'] in exclude or (d['s'] in seeds) == (d['t'] in seeds):
            continue
        seed, fresh = (d['s'], d['t']) if d['s'] in seeds else (d['t'], d['s'])
        if fresh in comp_of:  # fresh node already part of the seed graph
            continue
        cands.append((ecos[d['uuid']], d['uuid'], comp_of[seed], fresh))
    fresh_owner: dict[str, int] = {}
    chosen, taken = [], set()
    for t in sorted(targets, reverse=True):
        best = None
        for c, uid, comp, fresh in cands:
            if uid in taken or fresh_owner.get(fresh, comp) != comp:
                continue
            if best is None or abs(c - t) < abs(best[0] - t):
                best = (c, uid, comp, fresh)
        if best is None:
            break
        taken.add(best[1])
        fresh_owner[best[3]] = best[2]
        chosen.append(best[1])
    return chosen


async def build_context(graphiti: Graphiti, embedder: OpenAIEmbedder, cfg: SearchConfig,
                        item: dict, k: int, prefix: str) -> dict:
    qid = item['question_id']
    gid = f'{prefix}{qid}'
    res = await graphiti.search_(item['question'], config=cfg, group_ids=[gid])
    fixed_edges, rel_edges, nodes = res.edges[:10], res.edges[10:20], res.nodes[:20]
    records, _, _ = await graphiti.driver.execute_query(
        'MATCH (a:Entity {group_id: $g})-[r:RELATES_TO]->(b:Entity) '
        'RETURN a.uuid AS s, b.uuid AS t, a.name AS sn, b.name AS tn, r.uuid AS uuid, r.fact AS fact, '
        'r.valid_at AS valid_at, r.invalid_at AS invalid_at, r.fact_embedding AS emb', g=gid)
    qv = np.asarray(await embedder.create(item['question']), dtype=np.float32)
    G = nx.MultiGraph()
    info, ecos, names = {}, {}, {}
    for r in records:
        if r['s'] == r['t']:
            continue
        G.add_edge(r['s'], r['t'], key=r['uuid'], uuid=r['uuid'], s=r['s'], t=r['t'])
        info[r['uuid']] = r
        names[r['s']], names[r['t']] = r['sn'], r['tn']
        ecos[r['uuid']] = cos(qv, np.asarray(r['emb'], dtype=np.float32)) if r['emb'] else 0.0
    fixed = {e.uuid for e in fixed_edges}
    seeds = {e.source_node_uuid for e in fixed_edges} | {e.target_node_uuid for e in fixed_edges} \
        | {n.uuid for n in nodes}
    G.add_nodes_from(seeds)
    connect = select_connect(G, seeds, fixed, ecos, k)
    nonconnect = select_nonconnect(G, seeds, fixed, ecos, [ecos[u] for u in connect], set(connect))
    k_eff = min(len(connect), len(nonconnect))
    connect = sorted(connect, key=lambda u: -ecos[u])[:k_eff] if k_eff < len(connect) else connect
    nonconnect = nonconnect[:k_eff]

    def fact_line(uid=None, edge=None):
        if edge is not None:
            return f'{edge.fact} (Date range: {fmt_date(edge.valid_at)} - {fmt_date(edge.invalid_at)})'
        r = info[uid]
        va = r['valid_at'].to_native().isoformat() if r['valid_at'] else 'present'
        ia = r['invalid_at'].to_native().isoformat() if r['invalid_at'] else 'present'
        return f'{r["fact"]} (Date range: {va} - {ia})'

    entities = '\n'.join(f'{n.name}: {n.summary}' for n in nodes)
    fixed_lines = [fact_line(edge=e) for e in fixed_edges]
    fixed_pairs = [(e.source_node_uuid, e.target_node_uuid) for e in fixed_edges]
    out = {'question_id': qid, 'k_eff': k_eff, 'seeds': len(seeds), 'conditions': {}}
    added = {
        'fixed_only': [],
        'connect': connect,
        'nonconnect': nonconnect,
        'relevance': [e.uuid for e in rel_edges],
    }
    for cond, uids in added.items():
        if cond == 'relevance':
            lines = fixed_lines + [fact_line(edge=e) for e in rel_edges]
            pairs = fixed_pairs + [(e.source_node_uuid, e.target_node_uuid) for e in rel_edges]
            cvals = [ecos.get(e.uuid, 0.0) for e in rel_edges]
        else:
            ordered = sorted(uids, key=lambda u: -ecos[u])  # same ordering rule for both
            lines = fixed_lines + [fact_line(uid=u) for u in ordered]
            pairs = fixed_pairs + [(info[u]['s'], info[u]['t']) for u in ordered]
            cvals = [ecos[u] for u in ordered]
        stats = seed_stats(seeds, pairs)
        out['conditions'][cond] = {
            'added_uuids': uids,
            'k_added': len(uids),
            'added_mean_cosine': float(np.mean(cvals)) if cvals else None,
            'via_hub': sum(1 for u in uids if u in info and
                           ({names.get(info[u]['s'], '').lower(), names.get(info[u]['t'], '').lower()} & HUBS)),
            **stats,
            'context': ZEP_CONTEXT.format(facts='\n'.join(lines), entities=entities),
        }
    return out


def done_pairs(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    with path.open(newline='') as f:
        return {(r['question_id'], r['condition']) for r in csv.DictReader(f)}


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmark', choices=sorted(BENCHMARKS), default='lme')
    p.add_argument('--questions', default='all')
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--concurrency', type=int, default=16)
    p.add_argument('--llm-url', default='http://127.0.0.1:8000/v1')
    p.add_argument('--llm-model', default='qwen2.5-14b-instruct')
    p.add_argument('--embed-url', default='http://127.0.0.1:8001/v1')
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    for name in ('neo4j', 'httpx', 'httpx2', 'sentence_transformers', 'transformers'):
        logging.getLogger(name).setLevel(logging.WARNING)
    done_marker = RESULTS / f'.conn_{args.benchmark}_done'
    done_marker.unlink(missing_ok=True)

    data = load_items(args.benchmark)
    items = [data[i] for i in parse_questions(args.questions, len(data))]
    ctx_path = RESULTS / f'conn_{args.benchmark}_contexts.jsonl'
    ans_path = RESULTS / f'conn_{args.benchmark}_answers.csv'
    contexts = {}
    if ctx_path.exists():
        for line in ctx_path.read_text().splitlines():
            c = json.loads(line)
            contexts[c['question_id']] = c

    embedder = OpenAIEmbedder(config=OpenAIEmbedderConfig(
        api_key='EMPTY', embedding_model='bge-m3', embedding_dim=1024, base_url=args.embed_url))
    cfg_llm = LLMConfig(api_key='EMPTY', model=args.llm_model, small_model=args.llm_model, base_url=args.llm_url)
    graphiti = Graphiti(graph_driver=Neo4jDriver('bolt://127.0.0.1:7687', 'neo4j', 'graphdb-lme'),
                        llm_client=OpenAIGenericClient(config=cfg_llm), embedder=embedder,
                        cross_encoder=SerializedBGEReranker())
    search_cfg = SearchConfig(
        edge_config=EdgeSearchConfig(search_methods=[EdgeSearchMethod.bm25, EdgeSearchMethod.cosine_similarity],
                                     reranker=EdgeReranker.cross_encoder),
        node_config=NodeSearchConfig(search_methods=[NodeSearchMethod.bm25, NodeSearchMethod.cosine_similarity],
                                     reranker=NodeReranker.cross_encoder),
        limit=20)
    llm = AsyncOpenAI(api_key='EMPTY', base_url=args.llm_url, timeout=1800)
    sem = asyncio.Semaphore(args.concurrency)
    ctx_lock, ans_lock = asyncio.Lock(), asyncio.Lock()
    have = done_pairs(ans_path)
    new_file = not ans_path.exists()
    ans_f = ans_path.open('a', newline='')
    writer = csv.DictWriter(ans_f, fieldnames=ANSWER_FIELDS)
    if new_file:
        writer.writeheader()
    failures: list[str] = []
    progress = {'n': 0}

    async def run(item: dict) -> None:
        qid = item['question_id']
        if all((qid, c) in have for c in CONDITIONS):
            return
        async with sem:
            try:
                if qid not in contexts:
                    c = await build_context(graphiti, embedder, search_cfg, item, args.k,
                                            BENCHMARKS[args.benchmark])
                    async with ctx_lock:
                        with ctx_path.open('a') as f:
                            f.write(json.dumps(c) + '\n')
                    contexts[qid] = c
                c = contexts[qid]
                for cond in CONDITIONS:
                    if (qid, cond) in have:
                        continue
                    cc = c['conditions'][cond]
                    resp = await llm.chat.completions.create(
                        model=args.llm_model, temperature=0, max_tokens=1024,
                        messages=[{'role': 'user', 'content': answer_prompt(args.benchmark, cc['context'], item)}])
                    row = {'question_id': qid, 'question_type': item['question_type'],
                           'is_abstention': qid.endswith('_abs'), 'question': item['question'],
                           'question_date': item['question_date'], 'gold_answer': str(item['answer']),
                           'condition': cond, 'k_added': cc['k_added'],
                           'answer': (resp.choices[0].message.content or '').strip(),
                           'context_facts': 10 + cc['k_added'], 'seed_components': cc['seed_components'],
                           'disconnected_seed_pairs': cc['disconnected_seed_pairs'],
                           'added_mean_cosine': cc['added_mean_cosine'],
                           'prompt_tokens': resp.usage.prompt_tokens,
                           'completion_tokens': resp.usage.completion_tokens}
                    async with ans_lock:
                        writer.writerow(row)
                        ans_f.flush()
                progress['n'] += 1
                if progress['n'] % 5 == 0:
                    logger.info('questions finished this run: %d', progress['n'])
            except Exception:
                logger.exception('%s failed', qid)
                failures.append(qid)

    try:
        await asyncio.gather(*(run(it) for it in items))
    finally:
        ans_f.close()
        await graphiti.close()
    if failures:
        logger.error('%d failures: %s', len(failures), ' '.join(failures[:20]))
        sys.exit(1)
    if len(done_pairs(ans_path)) >= len(data) * len(CONDITIONS):
        done_marker.write_text(datetime.now().isoformat())
        logger.info('all questions x conditions answered')


if __name__ == '__main__':
    asyncio.run(main())
