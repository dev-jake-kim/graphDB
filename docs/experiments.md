# Experiments: Graphiti on LongMemEval_s & seed 연결 정보 실험

infolab2 `~/VscodeProjects/GraphDB`에서 수행한 실험 기록. Graph 구조와 기호는 `overview.md`, 연구 동기는 `method.md` 참고.

## 0. 요약

- getzep/graphiti 공식 구현으로 LongMemEval_s 500문항 전체를 Neo4j graph로 구축했다(질문당 graph 1개).
- 같은 reader(Qwen2.5-14B)로 답변을 생성·채점하면 DPR 57.2%, Graphiti(BFS 포함) 55.2%였다.
- Graphiti search의 seed는 서로 거의 연결되어 있지 않다. 검색 후보 subgraph에서 seed 쌍의 89.0%가 미연결이고, 3-hop 경로를 제한 없이 합쳐도 43.1%가 미연결이다.
- **같은 양의 정보를 추가할 때, seed를 연결하는 fact가 연결하지 않는 fact보다 정확도를 유의하게 높이지 않았다.**
  - LongMemEval_s: 연결형 − 비연결형 = −2.4%p (p=0.088).
  - MuSiQue(multi-hop QA): +1.3%p (p=0.58). 4-hop에서만 +5%p였지만 유의하지 않다(p=0.23).

## 1. 환경

| 항목 | 값 |
|---|---|
| 서버 | infolab2, NVIDIA RTX PRO 6000 Blackwell (96GB) |
| Graphiti | getzep/graphiti main `fb60e59` (v0.31.2), repo `uv.lock` 고정 버전으로 설치 |
| Graph DB | Neo4j 5.26.2 (docker `graphdb-neo4j`, 데이터 `neo4j/data`, 약 9.9GB) |
| Vector DB | Qdrant 1.20.0 (docker `graphdb-qdrant`, 데이터 `qdrant/storage`) |
| Graph 구축·답변 LLM | Qwen2.5-14B-Instruct, vLLM, online FP8 weight + FP8 KV cache, 32K context |
| 128K fallback LLM | 같은 모델 + static YaRN ×4 (32K를 넘는 episode에만 사용) |
| Embedding | BAAI/bge-m3 (1024-d, paper §4.1과 동일) |
| Reranker | BAAI/bge-reranker-v2-m3 cross-encoder |
| 채점 LLM | Qwen3-30B-A3B-Instruct-2507-FP8 (reader와 다른 모델) |

**gpt-4o-mini 대체 모델 선정.** paper는 graph 구축에 gpt-4o-mini를 썼다. Qwen2.5 technical report Table 7에서 4o-mini와 점수 차이가 가장 작은 Qwen2.5-14B-Instruct를 골랐다.

| Benchmark | GPT-4o-mini | Qwen2.5-14B | Qwen2.5-32B |
|---|---|---|---|
| MMLU-Pro | 63.1 | 63.7 | 69.0 |
| MMLU-redux | 81.5 | 80.0 | 83.9 |
| GPQA | 40.2 | 45.5 | 49.5 |
| IFEval | 80.4 | 81.0 | 79.5 |
| Arena-Hard | 74.9 | 68.3 | 74.5 |

- 12개 항목의 평균 절대 차이는 14B가 3.3점, 32B가 4.5점이다.
- Graphiti는 structured JSON 출력이 핵심이라 IFEval 차이(81.0 vs 80.4)를 중요하게 봤다.
- 처음 검토한 Qwen3-30B-A3B-2507은 GPT-4o급이라 graph 구축에는 쓰지 않고 채점 모델로만 썼다.

## 2. Graph 구축 (LongMemEval_s)

공식 `tests/evals/eval_e2e_graph_building.py`와 같은 방식으로 넣었다.

- message 1개를 `message` episode 1개로 넣는다. body는 `"<role>: <content>"`이다.
- `reference_time`은 해당 session의 haystack date다.
- `group_id`는 `lme_s_<question_id>`이다(질문마다 haystack이 다르므로).
- 질문 211개는 `haystack_dates`가 시간순이 아니다. edge invalidation 순서가 맞도록 session을 날짜순으로 정렬해서 넣었다.
- community는 만들지 않았다(`update_communities=False`, 공식 eval과 동일).

### 결과

| 항목 | 값 |
|---|---|
| 완료 그룹 | 500 / 500 |
| Episodic node | 246,911 / 246,930 |
| Entity node | 715,603 |
| `RELATES_TO` (fact) | 845,253 (이 중 `invalid_at` 있음 8,524) |
| `MENTIONS` | 1,271,992 |
| 그룹당 entity | 671 ~ 1,882 (중앙값 1,422) |
| 그룹당 fact | 697 ~ 2,156 (중앙값 1,675) |

- **빠진 19개 message:** 질문 3개(`18bc8abd`, `c7dc5443`, `1d4da289`)의 원본에 같은 session이 날짜만 바뀌어 두 번 들어 있다. 스크립트가 episode 이름으로 중복을 판단하므로 두 번째 복사본을 건너뛰었다. 세 session 모두 answer session은 아니다.
- 32K를 넘어 128K 서버로 처리한 episode는 2개다(`logs/long_context_episodes.jsonl`).
- greedy decoding 실패 후 temperature 0.7로 재시도한 episode는 20개다(`logs/sampled_episodes.jsonl`).

### 구축 중 해결한 문제

| 증상 | 원인 | 조치 |
|---|---|---|
| 그룹 428개가 중간에 중단 | 동시 처리 96개에서 요청당 약 8 tok/s라, 출력이 긴 요청이 OpenAI SDK 기본 timeout(600s)을 넘김 | timeout을 3600s로 늘림 |
| JSON truncation | greedy decoding에서 JSON 안에 공백 수천 개 또는 `episode_indices`를 0,1,2,…826처럼 끝없이 생성 | xgrammar 연속 공백을 32자로 제한(`scripts/vllm_site/sitecustomize.py`), `episode_indices`에 maxItems 16 |
| 긴 목록 message에서 entity 목록이 잘림 | 출력 한도를 4,096으로 낮춰 둠 | Graphiti 기본값 16,384로 복구 |
| prompt가 32,769 토큰 | 키워드·논문 목록을 통째로 붙여 넣은 message | 해당 episode만 128K(YaRN) 서버로 재시도 |
| 처리 속도 | BF16에서 0.51 episode/s | FP8 weight + FP8 KV로 0.97 episode/s (FlashInfer JIT용 conda `cuda-nvcc` 설치) |

- `disable_any_whitespace`(공백 완전 금지)도 시도했지만 추출 품질이 떨어졌다(`"Seoul"`→`"Sheoul"`, `Acme` 누락). 그래서 공백 개수 제한 방식을 택했다.
- static YaRN은 짧은 입력 품질을 떨어뜨렸다(entity 목록에 `"PERSON"` 같은 type label을 섞음). 그래서 32K를 넘는 episode에만 썼다.

### 관찰된 추출 품질 문제

- 질문 `e47becba`("What degree did I graduate with?", 정답 Business Administration)의 근거 message에서 추출된 fact는 `Business Administration –HELPS_ORGANIZE→ paperwork` 하나뿐이다. "user가 Business Administration으로 졸업"이라는 fact는 없다.
- 질문 99개에서 `user`와 별도로 `I` entity가 남았다. entity resolution 단계에서 합쳐지지 않았다.
- `valid_at`보다 앞선 `invalid_at`이 붙은 fact가 있다(예: `PLANS_TO_REPLACE`).

## 3. 답변 생성: DPR vs Graphiti (500문항)

| | DPR | Graphiti |
|---|---|---|
| 검색 단위 | user turn (LongMemEval 공식 `flat-turn`) | 질문별 graph |
| 저장·검색 | `facebook/dpr-*-single-nq-base`, Qdrant `lme_s_dpr_turn`(122,506 vectors), question_id로 필터해 top-10 | BM25 + cosine + BFS(depth 3), cross-encoder rerank |
| context | 검색된 turn + 다음 assistant turn, 날짜순 (공식 json 형식) | fact 20개(validity range 포함) + entity 20개, paper §3 template |
| context 토큰 중앙값 | 5,652 | 1,863 (paper 약 1.6K) |
| prompt | LongMemEval 공식 prompt (history chats 버전, `Current Date` 포함) | LongMemEval 공식 prompt (extracted facts 버전) |

- reader는 둘 다 Qwen2.5-14B, temperature 0이다.
- 채점은 LongMemEval 공식 `get_anscheck_prompt`(질문 유형별 template, `'yes' in response`)로 했고, 채점 모델은 Qwen3-30B-A3B다.

| 질문 유형 (n) | DPR | Graphiti |
|---|---|---|
| **전체 (500)** | **57.2%** | **55.2%** |
| single-session-user (70) | 85.7 | 70.0 |
| single-session-assistant (56) | 75.0 | 64.3 |
| single-session-preference (30) | 33.3 | 66.7 |
| multi-session (133) | 49.6 | 35.3 |
| knowledge-update (78) | 70.5 | 65.4 |
| temporal-reasoning (133) | 39.8 | 54.9 |

- 채점 모델이 paper(GPT-4o)와 다르므로 절대 수치는 paper Table 2·3과 직접 비교할 수 없다.
- **BFS 비용:** 같은 질문을 단독으로 실행했을 때 BFS 없이 0.6s, BFS 포함 138s였다. `user`·`assistant`처럼 degree가 수백인 hub node에서 3-hop을 펼치느라 Neo4j CPU가 포화된다. 이 질문에서는 BFS 유무와 관계없이 top-1 fact가 같았다.

### paper가 사용한 질문 집합 (역산)

paper 본문에는 문항 수가 없다. 그래서 Table 2·3의 퍼센트를 문항 수로 역산했다.

- abstention(`_abs`) 30개를 포함한 문항 수(70, 78, 30, 500)일 때는 모든 수치가 정확히 나온다.
- abstention을 제외한 문항 수(64, 72, 470 등)일 때는 대부분 맞지 않는다.
- 따라서 **500문항 전체를 사용**한 것으로 추정한다.
- 표 안에서 맞지 않는 값도 있다. 예를 들어 single-session-assistant의 81.8%는 56문항으로 나올 수 없다. 유형별 가중 평균도 Table 2보다 0.5~1.0점 낮다.

## 4. BFS seed 분석

### 4.1 seed 수

`search_`의 BFS seed를 재현해 측정했다. 설정은 limit=20(method당 후보 40), BFS 직전 seed를 capture했다.

- edge BFS seed: BM25·cosine으로 찾은 fact들의 source node
- node BFS seed: BM25·cosine으로 찾은 entity

| seed 수 (질문당) | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|
| node BFS (unique) | 51 | 70 | 73 | 76 | 80 |
| edge BFS (unique) | 5 | 18 | 22 | 27 | 48 |
| 합집합 | 57 | 78 | 84 | 89.25 | 114 |

edge BFS seed가 적은 이유는 많은 fact가 같은 `user`·`assistant`에서 출발하기 때문이다.

### 4.2 seed 간 연결성

- 연결요소는 방향을 무시한 weakly connected component로 세었고, 고립된 seed도 포함했다.
- 미연결 seed 쌍 수는 $\binom{|S|}{2}-\sum_i \binom{|S\cap C_i|}{2}$ 로 계산했다.

| 지표 (질문당) | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|
| 검색 후보 subgraph의 연결요소 | 27 | 48 | 57 | 67 | 103 |
| 그중 seed를 포함한 연결요소 | 24 | 42 | 49 | 55 | 78 |
| 3-hop 경로 합집합의 연결요소 | 4 | 13.75 | 16 | 21 | 44 |
| 미연결 seed 쌍: 검색 후보 | 1,254 | 2,643.25 | 3,092.5 | 3,641.75 | 6,296 |
| 미연결 seed 쌍: 3-hop 합집합 | 216 | 1,095.5 | 1,461 | 1,879.25 | 4,082 |

- **검색 후보 subgraph:** BM25·cosine·BFS가 실제로 반환한 관계만으로 만든 그래프다. 미연결 seed 쌍은 전체의 **88.96%**다. BFS 결과가 method당 40개로 잘리고 `ORDER BY`가 없어서, 중간 연결이 빠질 수 있다.
- **3-hop 합집합:** 같은 seed에서 outgoing 방향 최대 3-hop 경로를 제한 없이 합친 그래프다. 미연결 seed 쌍은 **43.13%**다. 500문항 모두 연결요소가 2개 이상이다.
- **최종 context(top-20 fact + top-20 entity):** 연결요소 중앙값 17개, 미연결 쌍 82.8%다.

검색 후보만 보고 판단한 미연결은 underlying graph에서도 경로가 없다는 뜻이 아니다. 3-hop 합집합에서 미연결로 나온 경우도 3-hop 범위 안에서 끊겼다는 뜻일 뿐이다.

## 5. 연결 정보 개입 실험

**질문:** 같은 양의 정보를 추가할 때, seed를 연결하는 정보가 더 도움이 되는가? seed는 고정하고, 추가하는 정보만 바꿨다.

### 5.1 설계 (`scripts/connectivity_experiment.py`)

**고정(모든 조건 공통).** Graphiti hybrid search(BM25 + cosine, BFS 없음, cross-encoder rerank)의 top-10 fact와 top-20 entity를 쓴다.
- seed $S$ = fixed fact의 양 끝 node ∪ fixed entity

**추가 fact $k$=10.** 조건마다 이 10개만 다르다.

| 조건 | 추가하는 fact |
|---|---|
| `fixed_only` | 없음 |
| `connect` | 3-hop 이내 경로 위에서 서로 다른 seed component를 합치는 fact. 짧은 경로를 먼저 고르고, 길이가 같으면 질문 cosine 평균이 높은 경로를 고른다. 합칠 component가 더 없으면 이미 연결된 node 사이의 fact로 채운다. |
| `nonconnect` | 한쪽 끝만 seed이고 다른 끝은 새 node인 dangling fact. 새 node 하나는 한 component에만 쓰여 component를 합치지 않는다. `connect` fact와 질문 cosine을 1:1 nearest-neighbor로 맞춘다. `connect`와 겹치지 않는다. |
| `relevance` | rerank 순위 11~20위 fact (BFS 없는 표준 top-20) |

- `connect`와 `nonconnect`는 항상 같은 개수 $k_{eff}$($\le 10$)를 추가한다.
- reader는 Qwen2.5-14B(temperature 0)다.
- 채점은 LongMemEval 공식 template과 Qwen3-30B-A3B로 했다. MuSiQue는 `multi-session` template(정답 포함 여부)으로 채점했다.
- 검정은 짝지은 McNemar exact test와 bootstrap 95% CI(10,000회)다.

**조작 확인.** `connect`만 seed component를 실제로 줄였고, 추가 fact의 질문 관련도는 두 조건이 같다.

| | seed component (median): fixed / connect / nonconnect | 추가 fact 질문 cosine (mean): connect / nonconnect |
|---|---|---|
| LongMemEval_s | 18 / **9** / 18 | 0.462 / 0.459 |
| MuSiQue | 17 / **11** / 17 | 0.385 / 0.377 |

### 5.2 LongMemEval_s (500문항)

| 조건 | 정확도 |
|---|---|
| fixed_only | 54.4% |
| connect | 53.8% |
| nonconnect | 56.2% |
| relevance | 55.8% |

- **connect − nonconnect = −2.4%p**, 95% CI [−5.0, 0.0], McNemar p=0.088 (connect만 정답 15개 vs nonconnect만 정답 27개).
- 질문 유형별로 봐도 connect가 유의하게 앞선 유형은 없다. multi-session은 −4.5%p다.
- connect로 추가한 fact 10개 중 평균 7.2개가 `user`·`assistant` hub에 붙어 있다. 대화 memory graph에서는 seed 간 연결이 대부분 hub를 통해 생기므로, 의미 있는 추론 사슬이 되기 어렵다고 본다.

### 5.3 연결이 유리할 벤치마크: MuSiQue

**선정 이유.** MuSiQue-Ans는 정답을 내려면 서로 다른 paragraph의 fact 2~4개를 bridge entity로 이어야 한다(question decomposition에 `#1`·`#2` 참조가 있다). single-hop 지름길로 풀리는 질문은 걸러서 만든 데이터라, 연결 정보가 필요한 조건이 가장 분명하다.

**구축 (`scripts/build_musique_graph.py`).**
- dev 세트에서 2-hop·3-hop·4-hop을 각 100문항씩 뽑았다(seed 0).
- 질문마다 paragraph 약 20개(supporting + distractor, 총 5,997개)를 `text` episode로 넣었다. group은 `musique_<id>`다.
- Graphiti 설정은 LongMemEval과 같다.
- 그룹당 fact는 47 ~ 185개(중앙값 89)다.

| 질문 | fixed_only | connect | nonconnect | relevance | connect − nonconnect |
|---|---|---|---|---|---|
| **전체 (300)** | 44.0% | 45.7% | 44.3% | 46.3% | **+1.3%p**, 95% CI [−2.3, 5.0], p=0.58 |
| 2-hop (100) | 46 | 46 | 47 | 48 | −1 (5:6, p=1.0) |
| 3-hop (100) | 45 | 44 | 44 | 46 | 0 (4:4, p=1.0) |
| 4-hop (100) | 41 | **47** | 42 | 45 | **+5** (8:3, p=0.23) |

- hop 수가 늘수록 connect가 유리해지는 경향이 있다. 다만 4-hop에서도 한쪽 조건만 맞힌 질문이 8개 대 3개뿐이라 결론을 낼 수 없다.

### 5.4 한계

- **처리 강도.** MuSiQue는 graph가 작아 300문항 중 133문항에서 $k_{eff}<10$이었다(LongMemEval은 500문항 중 1문항).
- **연결 경로의 질.** connect는 최단 경로 기준으로 골랐기 때문에 정답 근거 사슬이 아닌 경로가 섞였을 수 있다. connect fact가 MuSiQue supporting paragraph에서 나왔는지는 아직 분석하지 않았다.
- **채점 모델.** 조건 간 상대 비교는 같은 채점 모델을 썼으므로 유효하다. 절대 정확도는 paper(GPT-4o 채점)와 비교할 수 없다.
- **모델 규모.** reader가 14B라서 연결된 정보를 활용해 multi-hop 추론을 하는 능력 자체가 제한적일 수 있다.

### 5.5 다음 단계 제안

1. MuSiQue 4-hop 표본을 늘린다(dev에 4-hop이 405문항 있다).
2. connect fact가 supporting paragraph에서 나왔는지 표시해 따로 분석한다. 이렇게 하면 "정답 사슬을 잇는 연결"과 "아무 연결"을 구분할 수 있다.
3. hub(`user`·`assistant`)를 경유하지 않는 연결만 허용하는 조건을 추가한다.

## 6. 파일

### 스크립트 (`scripts/`)

| 파일 | 역할 |
|---|---|
| `serve_vllm.sh` | vLLM 서버 실행: `llm`(:8000), `llm-yarn`(:8002), `embed`(:8001), `judge`(:8003) |
| `vllm_site/sitecustomize.py` | xgrammar 연속 공백 32자 제한 (llm 서버에만 적용) |
| `build_lme_graph.py` | LongMemEval_s graph 구축 (resumable, 128K·sampling fallback) |
| `build_musique_graph.py` | MuSiQue subset graph 구축 |
| `answer_lme.py` | DPR(Qdrant) / Graphiti 답변 생성 |
| `connectivity_experiment.py` | 연결 정보 개입 실험 (`--benchmark lme|musique`) |
| `judge_answers.py` | LongMemEval 공식 채점 prompt로 채점 |
| `analyze_connectivity.py` | 조건별 정확도, McNemar, bootstrap CI |
| `export_group_graphml.py` | 질문 하나의 graph를 GraphML로 export (Gephi용) |
| `gpu_watchdog.sh` | GPU idle 감시: 완료(`DONE`)·종료(`CRASHED`)·멈춤(`STALLED`)을 판정하고 자동 재시작 |
| `neo4j.sh` | Neo4j `start` / `stop` / `status` |

### 결과 (`results/`, Mac 복사본 `~/Downloads/graphdb/results/`)

| 파일 | 내용 |
|---|---|
| `answers_{dpr,graphiti,compare}.csv` | DPR / Graphiti 답변 |
| `judged_answers_{dpr,graphiti}.csv` | 위 답변의 채점 결과 |
| `bfs_seed_counts.csv` | 질문별 BFS seed 수 |
| `bfs_connectivity.csv` | 질문별 연결요소·미연결 seed 쌍 |
| `conn_{lme,musique}_contexts.jsonl` | 개입 실험의 조건별 context와 graph 통계 |
| `judged_conn_{lme,musique}_answers.csv` | 개입 실험 답변과 채점 결과 |
| `conn_{lme,musique}_summary.csv` | 유형별 정확도와 검정 결과 |

로그는 `logs/`에 있고, watchdog 이벤트는 `logs/watchdog_events.log`에 기록된다.

## 7. 서버 상태 (2026-11-18 기준)

- **GPU 사용 금지.** vLLM 서버는 모두 종료했다(GPU 메모리 10 MiB, 사용률 0%).
- Neo4j는 정지 상태다. Qdrant 컨테이너는 실행 중이다(GPU 미사용).
- 재실행 명령(GPU 사용 허가 후에만):

```bash
cd ~/VscodeProjects/GraphDB
scripts/neo4j.sh start
tmux new -d -s vllm-llm   "GPU_UTIL=0.40 scripts/serve_vllm.sh llm"
tmux new -d -s vllm-embed "scripts/serve_vllm.sh embed"
tmux new -d -s vllm-judge "scripts/serve_vllm.sh judge"
```
