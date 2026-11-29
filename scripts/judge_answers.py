"""Grade answer CSVs with LongMemEval's official answer-check prompts.

Prompts and the yes/no rule come unchanged from LongMemEval/src/evaluation/evaluate_qa.py
(get_anscheck_prompt; label = 'yes' in the lower-cased reply; temperature 0, max_tokens 10).
The grader is the local vLLM judge (scripts/serve_vllm.sh judge), not the answering model.

Every input row needs question_id and answer (+ question_type, question, gold_answer). Rows are
keyed by question_id plus the optional `method` / `condition` column. Output keeps all input
columns and adds judge_response, correct. Resumable; writes <output>.done when complete.

Usage:
  python scripts/judge_answers.py results/conn_lme_answers.csv results/judged_conn_lme_answers.csv
  # non-LongMemEval data (question_type is e.g. a hop label): grade with a fixed template
  python scripts/judge_answers.py IN.csv OUT.csv --task-override multi-session
"""

import argparse
import asyncio
import csv
import logging
import sys
from pathlib import Path

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'LongMemEval/src/evaluation'))
from evaluate_qa import get_anscheck_prompt  # noqa: E402

logger = logging.getLogger('judge_answers')


def key(r: dict) -> tuple:
    return (r['question_id'], r.get('method', ''), r.get('condition', ''))


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--judge-url', default='http://127.0.0.1:8003/v1')
    p.add_argument('--judge-model', default='qwen3-30b-a3b-judge')
    p.add_argument('--concurrency', type=int, default=64)
    p.add_argument('--task-override', default=None,
                   help="LongMemEval template to use for every row (e.g. 'multi-session' = generic "
                        "'response contains the correct answer'); default: the row's question_type")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    logging.getLogger('httpx').setLevel(logging.WARNING)

    inp, out = Path(args.input), Path(args.output)
    done_marker = out.with_suffix(out.suffix + '.done')
    done_marker.unlink(missing_ok=True)
    with inp.open(newline='') as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames) + ['judge_response', 'correct']
        rows = list(reader)
    have = set()
    if out.exists():
        with out.open(newline='') as f:
            have = {key(r) for r in csv.DictReader(f)}
    todo = [r for r in rows if key(r) not in have]
    logger.info('%d rows, %d to judge', len(rows), len(todo))

    client = AsyncOpenAI(api_key='EMPTY', base_url=args.judge_url, timeout=600)
    sem, lock = asyncio.Semaphore(args.concurrency), asyncio.Lock()
    new = not out.exists()
    f = out.open('a', newline='')
    w = csv.DictWriter(f, fieldnames=fields)
    if new:
        w.writeheader()
    failures, n = [], 0

    async def grade(r: dict) -> None:
        nonlocal n
        async with sem:
            try:
                prompt = get_anscheck_prompt(args.task_override or r['question_type'], r['question'],
                                             r['gold_answer'], r['answer'],
                                             abstention='_abs' in r['question_id'])
                resp = await client.chat.completions.create(
                    model=args.judge_model, temperature=0, max_tokens=10, n=1,
                    messages=[{'role': 'user', 'content': prompt}])
                text = (resp.choices[0].message.content or '').strip()
                async with lock:
                    w.writerow({**r, 'judge_response': text, 'correct': int('yes' in text.lower())})
                    f.flush()
                    n += 1
                    if n % 100 == 0:
                        logger.info('judged %d/%d', n, len(todo))
            except Exception:
                logger.exception('judge failed for %s', key(r))
                failures.append(key(r))

    try:
        await asyncio.gather(*(grade(r) for r in todo))
    finally:
        f.close()
    if failures:
        logger.error('%d failures; re-run to retry', len(failures))
        sys.exit(1)
    with out.open(newline='') as fh:
        if len({key(r) for r in csv.DictReader(fh)}) >= len({key(r) for r in rows}):
            done_marker.write_text('ok')
            logger.info('all %d rows judged -> %s', len(rows), out)


if __name__ == '__main__':
    asyncio.run(main())
