"""Build Graphiti (getzep/graphiti) temporal knowledge graphs from LongMemEval_s into Neo4j.

Follows the official ingestion pattern in graphiti/tests/evals/eval_e2e_graph_building.py:
one `message` episode per chat turn, body "<role>: <content>", reference_time = the
session's haystack date, one group_id per LongMemEval question (each question has its own
~50-session haystack). All LLM / embedding calls go to local vLLM servers
(scripts/serve_vllm.sh).

Resumable: episodes already stored for a group (matched by episode name) are skipped, so
the script can be re-run after an interruption. Episodes of one group are ingested strictly
in chronological order; different groups are ingested concurrently.

Usage:
  python scripts/build_lme_graph.py --questions 0          # one question
  python scripts/build_lme_graph.py --questions 0-9,42     # ranges / lists
  python scripts/build_lme_graph.py --questions all --concurrency 16
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from annotated_types import MaxLen
from graphiti_core import Graphiti
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.nodes import EpisodeType
from graphiti_core.prompts import extract_edges, extract_nodes, extract_nodes_and_edges
import openai
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent
DATE_FORMAT = '%Y/%m/%d (%a) %H:%M'

logger = logging.getLogger('build_lme_graph')

# Greedy Qwen2.5-14B sometimes counts `episode_indices` upward (0, 1, 2, ... 826, ...) until
# max_tokens, so the JSON is truncated and Graphiti's same-temperature retries repeat it.
# add_episode extracts from exactly one episode and Graphiti drops indices >= len(episodes),
# so only [0] is ever used; a maxItems bound (enforced by vLLM's xgrammar) loses nothing.
MAX_EPISODE_INDICES = 16


def cap_episode_indices() -> None:
    for item_model, container in (
        (extract_nodes.ExtractedEntity, extract_nodes.ExtractedEntities),
        (extract_edges.Edge, extract_edges.ExtractedEdges),
        (extract_nodes_and_edges.CombinedFact, extract_nodes_and_edges.CombinedExtraction),
    ):
        item_model.model_fields['episode_indices'].metadata.append(MaxLen(MAX_EPISODE_INDICES))
        item_model.model_rebuild(force=True)
        container.model_rebuild(force=True)


def parse_questions(spec: str, n: int) -> list[int]:
    if spec == 'all':
        return list(range(n))
    out: list[int] = []
    for part in spec.split(','):
        if '-' in part:
            lo, hi = part.split('-')
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    bad = [i for i in out if not 0 <= i < n]
    if bad:
        raise SystemExit(f'question index out of range [0,{n}): {bad}')
    return out


def episodes_for(item: dict) -> list[dict]:
    """Flatten a question's haystack into chronologically ordered message episodes."""
    sessions = sorted(
        zip(item['haystack_dates'], item['haystack_session_ids'], item['haystack_sessions'], strict=True),
        key=lambda s: datetime.strptime(s[0], DATE_FORMAT),
    )
    episodes = []
    for date, session_id, turns in sessions:
        ref_time = datetime.strptime(date, DATE_FORMAT).replace(tzinfo=timezone.utc)
        for turn_idx, msg in enumerate(turns):
            episodes.append(
                {
                    'name': f'{session_id}#{turn_idx}',
                    'body': f'{msg["role"]}: {msg["content"]}',
                    'reference_time': ref_time,
                    'source_description': f'LongMemEval_s chat session {session_id}',
                }
            )
    return episodes


def make_graphiti(args, temperature: float, llm_url: str, max_tokens: int | None = None) -> Graphiti:
    llm_config = LLMConfig(
        api_key='EMPTY',
        model=args.llm_model,
        small_model=args.llm_model,
        base_url=llm_url,
        temperature=temperature,
    )
    # Graphiti's edge extraction requests up to 16K output tokens; at ~8 tok/s per sequence under
    # full batching that exceeds the OpenAI SDK's 600 s default timeout, so raise it.
    llm_client = OpenAIGenericClient(
        config=llm_config,
        max_tokens=max_tokens or args.max_tokens,
        client=AsyncOpenAI(api_key='EMPTY', base_url=llm_url, timeout=args.llm_timeout),
    )
    embedder = OpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            api_key='EMPTY',
            embedding_model=args.embed_model,
            embedding_dim=1024,
            base_url=args.embed_url,
        )
    )
    driver = Neo4jDriver(uri=args.neo4j_uri, user=args.neo4j_user, password=args.neo4j_password)
    return Graphiti(
        graph_driver=driver,
        llm_client=llm_client,
        embedder=embedder,
        cross_encoder=OpenAIRerankerClient(client=llm_client, config=llm_config),
        max_coroutines=args.max_coroutines,
    )


async def done_episode_names(graphiti: Graphiti, group_id: str) -> set[str]:
    records, _, _ = await graphiti.driver.execute_query(
        'MATCH (e:Episodic {group_id: $group_id}) RETURN e.name AS name', group_id=group_id
    )
    return {r['name'] for r in records}


def is_context_overflow(exc: BaseException) -> bool:
    """True if a vLLM 400 'maximum context length' error is anywhere in the exception chain."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, openai.BadRequestError) and 'maximum context length' in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


async def build_group(
    graphiti: Graphiti,
    fallback: Graphiti,
    long_context: Graphiti | None,
    item: dict,
    prefix: str,
    progress: Path,
) -> None:
    group_id = f'{prefix}_{item["question_id"]}'
    episodes = episodes_for(item)
    done = await done_episode_names(graphiti, group_id)
    todo = [ep for ep in episodes if ep['name'] not in done]
    if not todo:
        return  # already complete (and recorded in build_progress.jsonl)
    logger.info('%s: %d episodes (%d already stored)', group_id, len(episodes), len(done))
    t0 = time.monotonic()
    for i, ep in enumerate(todo, 1):
        kwargs = dict(
            name=ep['name'],
            episode_body=ep['body'],
            source_description=ep['source_description'],
            reference_time=ep['reference_time'],
            source=EpisodeType.message,
            group_id=group_id,
        )
        try:
            await graphiti.add_episode(**kwargs)
        except Exception as exc:
            if long_context is not None and is_context_overflow(exc):
                # A few huge list messages make Graphiti prompts exceed the 32K native window.
                # Retry only that episode on the 128K (YaRN) server; static YaRN degrades short
                # prompts, so it is never used for episodes that fit in 32K.
                logger.warning('%s: %s overflowed 32K, retrying on 128K server', group_id, ep['name'])
                await long_context.add_episode(**kwargs)
                record = progress.with_name('long_context_episodes.jsonl')
            else:
                # Greedy decoding can loop deterministically (e.g. thousands of JSON whitespace
                # tokens until max_tokens), so Graphiti's own same-temperature retries repeat the
                # failure. Re-run the episode once with sampling.
                logger.warning('%s: %s failed greedy, retrying sampled', group_id, ep['name'], exc_info=True)
                try:
                    await fallback.add_episode(**kwargs)
                    record = progress.with_name('sampled_episodes.jsonl')
                except Exception:
                    if long_context is None:
                        raise
                    # Huge list messages (e.g. ~100 pasted paper titles) yield entity-resolution
                    # JSON longer than the 16K output cap; only the 128K server has room for more.
                    logger.warning('%s: %s failed sampled, retrying on 128K server with %d output tokens',
                                   group_id, ep['name'], args.long_context_max_tokens, exc_info=True)
                    await long_context.add_episode(**kwargs)
                    record = progress.with_name('long_context_episodes.jsonl')
            with record.open('a') as f:
                f.write(json.dumps({'group_id': group_id, 'episode': ep['name']}) + '\n')
        if i % 25 == 0 or i == len(todo):
            rate = i / (time.monotonic() - t0)
            logger.info('%s: %d/%d new episodes (%.2f ep/s)', group_id, i, len(todo), rate)
    with progress.open('a') as f:
        f.write(
            json.dumps(
                {
                    'group_id': group_id,
                    'question_id': item['question_id'],
                    'question_type': item['question_type'],
                    'episodes': len(episodes),
                    'seconds': round(time.monotonic() - t0, 1),
                    'finished_at': datetime.now(timezone.utc).isoformat(),
                }
            )
            + '\n'
        )


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default=str(ROOT / 'data/longmemeval_s.json'))
    p.add_argument('--questions', default='0', help="'all', or indices like 0-9,42")
    p.add_argument('--concurrency', type=int, default=8, help='question graphs built in parallel')
    p.add_argument('--group-prefix', default='lme_s')
    p.add_argument('--max-coroutines', type=int, default=16)
    p.add_argument('--max-tokens', type=int, default=16384,
                   help="default output cap (OpenAIGenericClient's upstream default); long list messages need >4K")
    p.add_argument('--llm-timeout', type=float, default=3600, help='per-request LLM timeout, seconds')
    p.add_argument('--llm-url', default='http://127.0.0.1:8000/v1')
    p.add_argument('--long-context-llm-url', default=None,
                   help='128K YaRN server (serve_vllm.sh llm-yarn, :8002) for episodes overflowing 32K '
                        'or whose output exceeds --max-tokens')
    p.add_argument('--long-context-max-tokens', type=int, default=65536,
                   help='output cap on the 128K server')
    p.add_argument('--llm-model', default='qwen2.5-14b-instruct')
    p.add_argument('--embed-url', default='http://127.0.0.1:8001/v1')
    p.add_argument('--embed-model', default='bge-m3')
    p.add_argument('--neo4j-uri', default=os.getenv('NEO4J_URI', 'bolt://127.0.0.1:7687'))
    p.add_argument('--neo4j-user', default=os.getenv('NEO4J_USER', 'neo4j'))
    p.add_argument('--neo4j-password', default=os.getenv('NEO4J_PASSWORD', 'graphdb-lme'))
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    logging.getLogger('neo4j').setLevel(logging.WARNING)
    logging.getLogger('httpx').setLevel(logging.WARNING)

    data = json.loads(Path(args.dataset).read_text())
    items = [data[i] for i in parse_questions(args.questions, len(data))]
    progress = ROOT / 'logs/build_progress.jsonl'

    cap_episode_indices()
    graphiti = make_graphiti(args, temperature=0.0, llm_url=args.llm_url)
    # Qwen2.5-Instruct's own generation_config temperature; used only for episodes that fail greedy.
    fallback = make_graphiti(args, temperature=0.7, llm_url=args.llm_url)
    long_context = (
        make_graphiti(args, temperature=0.0, llm_url=args.long_context_llm_url,
                      max_tokens=args.long_context_max_tokens)
        if args.long_context_llm_url
        else None
    )
    try:
        await graphiti.build_indices_and_constraints()
        sem = asyncio.Semaphore(args.concurrency)

        async def run(item: dict) -> None:
            async with sem:
                try:
                    await build_group(graphiti, fallback, long_context, item, args.group_prefix, progress)
                except Exception:
                    logger.exception('%s failed; re-run to resume', item['question_id'])

        await asyncio.gather(*(run(it) for it in items))
    finally:
        await graphiti.close()
        await fallback.close()
        if long_context is not None:
            await long_context.close()


if __name__ == '__main__':
    asyncio.run(main())
