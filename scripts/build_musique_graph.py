"""Build Graphiti graphs for a MuSiQue-Ans dev subset (multi-hop QA over 20 paragraphs/question).

Why MuSiQue: every answer needs a chain of 2-4 facts from different paragraphs joined by bridge
entities (question_decomposition uses #1/#2 references), and the dataset was built so single-hop
shortcuts fail. If connecting information matters anywhere, it should matter here.

Subset: --per-hop questions for each hop count (2, 3, 4), sampled with a fixed seed.
Each question gets its own group `musique_<id>`; each of its 20 paragraphs is one `text`
episode "<title>\n<paragraph>" (supporting and distractor paragraphs alike, shuffled order as
given by the dataset). Same LLM/embedder/settings as build_lme_graph.py. Resumable.
Writes data/musique_subset.json (the sampled questions) and logs/.musique_build_done.
"""

import argparse
import asyncio
import json
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_lme_graph import cap_episode_indices, done_episode_names, make_graphiti  # noqa: E402
from graphiti_core.nodes import EpisodeType  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REF_TIME = datetime(2024, 1, 1, tzinfo=timezone.utc)  # paragraphs carry no timestamps
logger = logging.getLogger('build_musique_graph')


def sample(path: Path, per_hop: int, seed: int) -> list[dict]:
    data = [json.loads(line) for line in path.read_text().splitlines()]
    rnd = random.Random(seed)
    out = []
    for hops in ('2hop', '3hop', '4hop'):
        pool = [x for x in data if x['id'].startswith(hops)]
        out += rnd.sample(pool, per_hop)
    return out


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--per-hop', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--concurrency', type=int, default=96)
    p.add_argument('--max-coroutines', type=int, default=16)
    p.add_argument('--max-tokens', type=int, default=16384)
    p.add_argument('--llm-timeout', type=float, default=3600)
    p.add_argument('--llm-url', default='http://127.0.0.1:8000/v1')
    p.add_argument('--llm-model', default='qwen2.5-14b-instruct')
    p.add_argument('--embed-url', default='http://127.0.0.1:8001/v1')
    p.add_argument('--embed-model', default='bge-m3')
    p.add_argument('--neo4j-uri', default='bolt://127.0.0.1:7687')
    p.add_argument('--neo4j-user', default='neo4j')
    p.add_argument('--neo4j-password', default='graphdb-lme')
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    for name in ('neo4j', 'httpx', 'httpx2'):
        logging.getLogger(name).setLevel(logging.WARNING)
    marker = ROOT / 'logs/.musique_build_done'
    marker.unlink(missing_ok=True)

    subset_path = ROOT / 'data/musique_subset.json'
    if subset_path.exists():
        items = json.loads(subset_path.read_text())
    else:
        items = sample(ROOT / 'data/musique_ans_v1.0_dev.jsonl', args.per_hop, args.seed)
        subset_path.write_text(json.dumps(items))

    cap_episode_indices()
    graphiti = make_graphiti(args, temperature=0.0, llm_url=args.llm_url)
    fallback = make_graphiti(args, temperature=0.7, llm_url=args.llm_url)
    sem = asyncio.Semaphore(args.concurrency)
    failures = []
    finished = {'n': 0}

    async def build(item: dict) -> None:
        gid = f'musique_{item["id"]}'
        async with sem:
            try:
                done = await done_episode_names(graphiti, gid)
                for para in item['paragraphs']:
                    name = f'p{para["idx"]}'
                    if name in done:
                        continue
                    kwargs = dict(name=name, episode_body=f'{para["title"]}\n{para["paragraph_text"]}',
                                  source_description=f'MuSiQue paragraph: {para["title"]}',
                                  reference_time=REF_TIME, source=EpisodeType.text, group_id=gid)
                    try:
                        await graphiti.add_episode(**kwargs)
                    except Exception:
                        logger.warning('%s %s failed greedy, retrying sampled', gid, name, exc_info=True)
                        await fallback.add_episode(**kwargs)
                finished['n'] += 1
                logger.info('built %d/%d groups (%s)', finished['n'], len(items), gid)
            except Exception:
                logger.exception('%s failed; re-run to resume', gid)
                failures.append(gid)

    try:
        await graphiti.build_indices_and_constraints()
        await asyncio.gather(*(build(it) for it in items))
    finally:
        await graphiti.close()
        await fallback.close()
    if failures:
        logger.error('%d groups failed', len(failures))
        sys.exit(1)
    marker.write_text(datetime.now().isoformat())


if __name__ == '__main__':
    asyncio.run(main())
