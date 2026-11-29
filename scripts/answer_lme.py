"""Answer LongMemEval_s questions with two memory back-ends and save the answers as CSV.

  dpr      Dense Passage Retrieval (facebook/dpr-*-single-nq-base). Following LongMemEval's
           official `flat-turn` RAG baseline (src/retrieval/run_retrieval.py), every user turn of
           a question's haystack is one passage; the vectors live in Qdrant (collection
           `lme_s_dpr_turn`, filtered by question_id). Top-k turns are expanded to rounds
           (user turn + following assistant turn) and formatted exactly like
           src/generation/run_generation.py (json history, sessions sorted by date).
  graphiti Zep paper §3/§4: hybrid search (BM25 + cosine + BFS) over this question's Graphiti
           graph (group_id lme_s_<question_id>), BGE cross-encoder reranking, top-20 facts and
           top-20 entities rendered with the paper's context template.

Both use LongMemEval's official direct-answer prompt (with "Current Date: <question_date>") and
the same reader: Qwen2.5-14B-Instruct on the local vLLM server, temperature 0.

Resumable: each finished (method, question) is appended to results/answers_<method>.csv and
skipped on re-run. When every question has an answer for every method it writes
results/answers_compare.csv (side by side) and the marker results/.done.

Usage:
  python scripts/answer_lme.py                      # all 500 questions, both methods
  python scripts/answer_lme.py --questions 0-4      # pilot
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient, models
from transformers import (
    AutoTokenizer,
    DPRContextEncoder,
    DPRContextEncoderTokenizerFast,
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizerFast,
)

from graphiti_core import Graphiti
from graphiti_core.cross_encoder.bge_reranker_client import BGERerankerClient
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.search.search_config import (
    EdgeReranker,
    EdgeSearchConfig,
    EdgeSearchMethod,
    NodeReranker,
    NodeSearchConfig,
    NodeSearchMethod,
    SearchConfig,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_lme_graph import parse_questions  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'results'
DATE_FORMAT = '%Y/%m/%d (%a) %H:%M'
COLLECTION = 'lme_s_dpr_turn'
logger = logging.getLogger('answer_lme')

# LongMemEval src/generation/run_generation.py, retriever != no-retrieval, cot=false.
# 'none' variant: raw history chats (DPR); 'replace' variant: extracted facts (Graphiti).
PROMPT_HISTORY = (
    'I will give you several history chats between you and a user. Please answer the question '
    'based on the relevant chat history.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer:'
)
PROMPT_FACTS = (
    'I will give you several facts extracted from history chats between you and a user. Please '
    'answer the question based on the relevant facts.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\n'
    'Question: {}\nAnswer:'
)
# Zep paper §3 "Sample context string template".
ZEP_CONTEXT = """FACTS and ENTITIES represent relevant context to the current conversation.
These are the most relevant facts and their valid date ranges. If the fact is about an event, the event takes place during this time.
format: FACT (Date range: from - to)
<FACTS>
{facts}
</FACTS>
These are the most relevant entities
ENTITY_NAME: entity summary
<ENTITIES>
{entities}
</ENTITIES>"""

FIELDS = [
    'question_id', 'question_type', 'is_abstention', 'question', 'question_date', 'gold_answer',
    'method', 'answer', 'retrieved_ids', 'context', 'context_tokens', 'prompt_tokens',
    'completion_tokens', 'retrieval_seconds', 'generation_seconds',
]


# ---------------------------------------------------------------- DPR / Qdrant

def user_turns(items: list[dict]):
    """Deterministic passage list: (point_id, payload, text) for every user turn."""
    pid = 0
    for item in items:
        for date, sid, session in zip(item['haystack_dates'], item['haystack_session_ids'],
                                      item['haystack_sessions'], strict=True):
            for t, turn in enumerate(session):
                if turn['role'] != 'user':
                    continue
                yield pid, {'question_id': item['question_id'], 'session_id': sid, 'turn': t,
                            'date': date}, turn['content']
                pid += 1


@torch.inference_mode()
def encode(model, tokenizer, texts: list[str], batch: int = 256) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), batch):
        enc = tokenizer(texts[i:i + batch], truncation=True, max_length=512, padding=True,
                        return_tensors='pt').to('cuda')
        with torch.autocast('cuda', dtype=torch.float16):
            out.extend(model(**enc).pooler_output.float().cpu().tolist())
    return out


async def ensure_dpr_index(qdrant: AsyncQdrantClient, data: list[dict], args) -> None:
    passages = list(user_turns(data))
    if await qdrant.collection_exists(COLLECTION):
        n = (await qdrant.count(COLLECTION, exact=True)).count
        if n == len(passages):
            logger.info('DPR index complete (%d user turns)', n)
            return
        logger.info('DPR index partial (%d/%d); re-indexing', n, len(passages))
    else:
        await qdrant.create_collection(
            COLLECTION, vectors_config=models.VectorParams(size=768, distance=models.Distance.DOT))
        await qdrant.create_payload_index(COLLECTION, 'question_id', models.PayloadSchemaType.KEYWORD)
    tok = DPRContextEncoderTokenizerFast.from_pretrained(args.dpr_ctx)
    enc = DPRContextEncoder.from_pretrained(args.dpr_ctx).cuda().eval()
    t0 = time.monotonic()
    chunk = 8192
    for i in range(0, len(passages), chunk):
        part = passages[i:i + chunk]
        vecs = encode(enc, tok, [p[2] for p in part])
        points = [models.PointStruct(id=pid, vector=v, payload=payload)
                  for (pid, payload, _), v in zip(part, vecs, strict=True)]
        for j in range(0, len(points), 1024):  # Qdrant REST payload limit is 32 MB (~15 KB/point)
            await qdrant.upsert(COLLECTION, points=points[j:j + 1024])
        logger.info('DPR indexed %d/%d (%.0fs)', min(i + chunk, len(passages)), len(passages),
                    time.monotonic() - t0)
    del enc
    torch.cuda.empty_cache()


def dpr_context(item: dict, hits) -> tuple[str, list[str]]:
    sessions = dict(zip(item['haystack_session_ids'], item['haystack_sessions'], strict=True))
    chunks, ids = [], []
    for h in hits:
        sid, t, date = h.payload['session_id'], h.payload['turn'], h.payload['date']
        session = sessions[sid]
        rnd = [{'role': x['role'], 'content': x['content']} for x in session[t:t + 2]]
        chunks.append((datetime.strptime(date, DATE_FORMAT), date, rnd))
        ids.append(f'{sid}_{t + 1}')
    chunks.sort(key=lambda c: c[0])
    history = ''.join(
        '\n### Session {}:\nSession Date: {}\nSession Content:\n{}\n'.format(i + 1, date, '\n' + json.dumps(rnd))
        for i, (_, date, rnd) in enumerate(chunks))
    return history, ids


# ---------------------------------------------------------------- Graphiti

class SerializedBGEReranker(BGERerankerClient):
    """BGE cross-encoder on one GPU model; serialize predict calls across concurrent searches."""

    def __init__(self):
        super().__init__()
        self._lock = asyncio.Lock()

    async def rank(self, query, passages):
        async with self._lock:
            return await super().rank(query, passages)


def graphiti_search_config(limit: int) -> SearchConfig:
    methods_e = [EdgeSearchMethod.bm25, EdgeSearchMethod.cosine_similarity, EdgeSearchMethod.bfs]
    methods_n = [NodeSearchMethod.bm25, NodeSearchMethod.cosine_similarity, NodeSearchMethod.bfs]
    return SearchConfig(
        edge_config=EdgeSearchConfig(search_methods=methods_e, reranker=EdgeReranker.cross_encoder),
        node_config=NodeSearchConfig(search_methods=methods_n, reranker=NodeReranker.cross_encoder),
        limit=limit,
    )


def fmt_date(d) -> str:
    return d.isoformat() if d else 'present'


def zep_context(results) -> tuple[str, list[str]]:
    facts = '\n'.join(f'{e.fact} (Date range: {fmt_date(e.valid_at)} - {fmt_date(e.invalid_at)})'
                      for e in results.edges)
    entities = '\n'.join(f'{n.name}: {n.summary}' for n in results.nodes)
    ids = [f'edge:{e.uuid}' for e in results.edges] + [f'node:{n.uuid}' for n in results.nodes]
    return ZEP_CONTEXT.format(facts=facts, entities=entities), ids


# ---------------------------------------------------------------- main loop

def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline='') as f:
        return {r['question_id'] for r in csv.DictReader(f)}


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default=str(ROOT / 'data/longmemeval_s.json'))
    p.add_argument('--questions', default='all')
    p.add_argument('--methods', default='dpr,graphiti')
    p.add_argument('--concurrency', type=int, default=32)
    p.add_argument('--dpr-topk', type=int, default=10, help='retrieved user turns (expanded to rounds)')
    p.add_argument('--graphiti-limit', type=int, default=20, help='facts and entities each (paper: 20)')
    p.add_argument('--max-history-tokens', type=int, default=24000, help='truncate retrieved history')
    p.add_argument('--answer-max-tokens', type=int, default=1024)
    p.add_argument('--dpr-question', default='facebook/dpr-question_encoder-single-nq-base')
    p.add_argument('--dpr-ctx', default='facebook/dpr-ctx_encoder-single-nq-base')
    p.add_argument('--llm-url', default='http://127.0.0.1:8000/v1')
    p.add_argument('--llm-model', default='qwen2.5-14b-instruct')
    p.add_argument('--embed-url', default='http://127.0.0.1:8001/v1')
    p.add_argument('--qdrant-url', default='http://127.0.0.1:6333')
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    for name in ('neo4j', 'httpx', 'httpx2', 'sentence_transformers', 'transformers'):
        logging.getLogger(name).setLevel(logging.WARNING)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / '.done').unlink(missing_ok=True)

    data = json.loads(Path(args.dataset).read_text())
    items = [data[i] for i in parse_questions(args.questions, len(data))]
    methods = args.methods.split(',')
    reader_tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-14B-Instruct')
    llm = AsyncOpenAI(api_key='EMPTY', base_url=args.llm_url, timeout=1800)
    qdrant = AsyncQdrantClient(url=args.qdrant_url, timeout=120)

    def truncate(text: str) -> tuple[str, int]:
        ids = reader_tok(text, add_special_tokens=False)['input_ids']
        if len(ids) > args.max_history_tokens:
            ids = ids[:args.max_history_tokens]
            text = reader_tok.decode(ids)
        return text, len(ids)

    qvec = {}
    if 'dpr' in methods:
        await ensure_dpr_index(qdrant, data, args)
        qtok = DPRQuestionEncoderTokenizerFast.from_pretrained(args.dpr_question)
        qenc = DPRQuestionEncoder.from_pretrained(args.dpr_question).cuda().eval()
        qvec = dict(zip([x['question_id'] for x in items], encode(qenc, qtok, [x['question'] for x in items]),
                        strict=True))
        del qenc
        torch.cuda.empty_cache()

    graphiti = None
    if 'graphiti' in methods:
        cfg = LLMConfig(api_key='EMPTY', model=args.llm_model, small_model=args.llm_model, base_url=args.llm_url)
        graphiti = Graphiti(
            graph_driver=Neo4jDriver('bolt://127.0.0.1:7687', 'neo4j', 'graphdb-lme'),
            llm_client=OpenAIGenericClient(config=cfg),
            embedder=OpenAIEmbedder(config=OpenAIEmbedderConfig(
                api_key='EMPTY', embedding_model='bge-m3', embedding_dim=1024, base_url=args.embed_url)),
            cross_encoder=SerializedBGEReranker(),
        )
    search_cfg = graphiti_search_config(args.graphiti_limit)

    writers, locks = {}, {}
    todo = []
    for m in methods:
        path = RESULTS / f'answers_{m}.csv'
        new = not path.exists()
        f = path.open('a', newline='')
        writers[m] = (f, csv.DictWriter(f, fieldnames=FIELDS))
        if new:
            writers[m][1].writeheader()
        locks[m] = asyncio.Lock()
        have = done_ids(path)
        todo += [(m, it) for it in items if it['question_id'] not in have]
    logger.info('%d (method, question) pairs to answer', len(todo))

    sem = asyncio.Semaphore(args.concurrency)
    failures: list[str] = []

    async def answer(method: str, item: dict) -> None:
        async with sem:
            qid = item['question_id']
            try:
                t0 = time.monotonic()
                if method == 'dpr':
                    res = await qdrant.query_points(
                        COLLECTION, query=qvec[qid], limit=args.dpr_topk,
                        query_filter=models.Filter(must=[models.FieldCondition(
                            key='question_id', match=models.MatchValue(value=qid))]))
                    history, ids = dpr_context(item, res.points)
                    template = PROMPT_HISTORY
                else:
                    res = await graphiti.search_(item['question'], config=search_cfg,
                                                 group_ids=[f'lme_s_{qid}'])
                    history, ids = zep_context(res)
                    template = PROMPT_FACTS
                history, ctx_tokens = truncate(history)
                t1 = time.monotonic()
                resp = await llm.chat.completions.create(
                    model=args.llm_model, temperature=0, max_tokens=args.answer_max_tokens,
                    messages=[{'role': 'user', 'content': template.format(history, item['question_date'],
                                                                          item['question'])}])
                t2 = time.monotonic()
                row = {
                    'question_id': qid, 'question_type': item['question_type'],
                    'is_abstention': qid.endswith('_abs'), 'question': item['question'],
                    'question_date': item['question_date'], 'gold_answer': str(item['answer']),
                    'method': method, 'answer': (resp.choices[0].message.content or '').strip(),
                    'retrieved_ids': ' '.join(ids), 'context': history, 'context_tokens': ctx_tokens,
                    'prompt_tokens': resp.usage.prompt_tokens, 'completion_tokens': resp.usage.completion_tokens,
                    'retrieval_seconds': round(t1 - t0, 3), 'generation_seconds': round(t2 - t1, 3),
                }
                async with locks[method]:
                    writers[method][1].writerow(row)
                    writers[method][0].flush()
            except Exception:
                logger.exception('%s %s failed', method, qid)
                failures.append(f'{method}:{qid}')

    t_start = time.monotonic()
    tasks = [asyncio.create_task(answer(m, it)) for m, it in todo]
    for i, t in enumerate(asyncio.as_completed(tasks), 1):
        await t
        if i % 5 == 0 or i == len(tasks):  # also the watchdog's liveness signal (log mtime)
            logger.info('answered %d/%d (%.1f/min)', i, len(tasks), i / (time.monotonic() - t_start) * 60)

    for f, _ in writers.values():
        f.close()
    if graphiti is not None:
        await graphiti.close()
    await qdrant.close()
    if failures:
        logger.error('%d failures (re-run to retry): %s', len(failures), ' '.join(failures[:20]))
        sys.exit(1)

    # every requested question answered by every method → side-by-side file + done marker
    rows = {}
    for m in methods:
        with (RESULTS / f'answers_{m}.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                rows.setdefault(r['question_id'], {})[m] = r
    order = [x['question_id'] for x in data if x['question_id'] in rows]
    with (RESULTS / 'answers_compare.csv').open('w', newline='') as f:
        cols = ['question_id', 'question_type', 'is_abstention', 'question', 'question_date', 'gold_answer']
        w = csv.DictWriter(f, fieldnames=cols + [f'{m}_answer' for m in methods])
        w.writeheader()
        for qid in order:
            first = next(iter(rows[qid].values()))
            w.writerow({**{c: first[c] for c in cols}, **{f'{m}_answer': rows[qid].get(m, {}).get('answer', '')
                                                         for m in methods}})
    if all(len(done_ids(RESULTS / f'answers_{m}.csv')) >= len(data) for m in methods):
        (RESULTS / '.done').write_text(datetime.now().isoformat())
        logger.info('all %d questions answered by %s', len(data), methods)


if __name__ == '__main__':
    asyncio.run(main())
