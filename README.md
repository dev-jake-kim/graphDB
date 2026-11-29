# Graphiti 검색 정보의 단절과 연결 정보의 효과

Graphiti(Zep) 메모리 검색이 가져오는 정보 조각(seed)이 서로 거의 연결되어 있지 않다는 문제를 측정했다. 그리고 같은 양의 정보라면 **seed를 이어 주는 정보**가 그렇지 않은 정보보다 답변을 더 잘 만들게 하는지 통제 실험으로 확인했다.

## 요약

| | 내용 |
|---|---|
| **문제** | Graphiti 검색 후보 subgraph에서 seed 쌍의 **89.0%가 서로 연결되어 있지 않다**. LLM은 끊긴 사실 조각들을 받는다. |
| **방법** | seed는 고정하고, 같은 개수(10개)이면서 질문 관련도가 같은 fact를 **연결형(connect)** 또는 **비연결형(nonconnect)** 으로 덧붙여 정확도를 비교했다. |
| **성과** | 4단계 추론이 필요한 MuSiQue **4-hop 질문에서 연결형 47% vs 비연결형 42% (+5%p)**. hop 수가 늘수록 차이가 커진다(2-hop −1, 3-hop 0, 4-hop +5). |
| **상태** | **탐색적 결과다.** 두 조건의 정답 여부가 갈린 문항이 11개(8:3)뿐이라 McNemar p=0.23, 95% CI [−1, +12]로 통계적으로 유의하지 않다. 확증하려면 4-hop 약 340문항이 필요하다(§5). |

## 1. 지적하는 문제

Zep/Graphiti 검색은 $f(\alpha)=\chi(\rho(\varphi(\alpha)))$로 구성된다([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956)).

- $\varphi$: 후보를 모으는 search. BM25, cosine, BFS를 함께 쓴다.
- $\rho$: reranker.
- $\chi$: 후보를 LLM 입력 문자열로 바꾸는 context constructor.

BFS($\varphi_{bfs}$)는 BM25·cosine이 찾은 노드(seed)에서 최대 3-hop을 펼친다. 결과는 정렬 없이 40개에서 자르고, reranker가 그중 20개를 고른다. 이 과정에는 **seed끼리 이어지는지를 고려하는 단계가 없다**.

LongMemEval_s 500문항으로 만든 Graphiti graph에서 이를 측정했다.

| 질문당 | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|
| seed 수 (node·edge BFS 합집합) | 57 | 78 | 84 | 89.25 | 114 |
| 검색 후보 subgraph의 연결요소 수 | 27 | 48 | **57** | 67 | 103 |
| 3-hop 경로 전체를 합친 연결요소 수 | 4 | 13.75 | 16 | 21 | 44 |

- 실제 검색 후보에서는 seed 쌍의 **88.96%** 가 미연결이다.
- 3-hop 경로를 제한 없이 모두 합쳐도 **43.13%** 가 미연결이다. 이 경우에도 500문항 모두 연결요소가 2개 이상이다.
- 최종 context(fact 20 + entity 20)에서도 연결요소 중앙값이 17개다.

여러 사실을 이어야 답할 수 있는 질문(multi-hop)이라면, 이렇게 끊긴 조각만으로는 추론 사슬을 만들기 어렵다는 것이 문제의식이다.

## 2. 가설

> 같은 양의 정보를 추가한다면, 서로 떨어진 seed를 이어 주는 정보가 그렇지 않은 정보보다 정확도를 더 높인다. 이 효과는 이어야 할 단계(hop)가 많을수록 커진다.

## 3. 방법

### 3.1 Graph 구축

| 데이터 | 규모 | 방식 |
|---|---|---|
| [LongMemEval_s](https://github.com/xiaowu0162/LongMemEval) | 500문항, message 246,911개 → entity 715,603개, fact 845,253개 | 공식 Graphiti eval과 같은 방식. message 1개 = episode 1개, 질문 1개 = graph 1개(`lme_s_<id>`) |
| [MuSiQue-Ans](https://github.com/StonyBrookNLP/musique) dev | 2·3·4-hop 각 100문항(seed 0), paragraph 5,997개 | paragraph 1개 = text episode 1개, 질문 1개 = graph 1개(`musique_<id>`) |

| 역할 | 모델 |
|---|---|
| graph 구축·답변 | Qwen2.5-14B-Instruct (vLLM, FP8). paper의 gpt-4o-mini와 benchmark 차이가 가장 작은 공개 모델 |
| embedding / rerank | BAAI/bge-m3 / BAAI/bge-reranker-v2-m3 |
| 채점 | Qwen3-30B-A3B-Instruct-2507 + LongMemEval 공식 채점 prompt (답변 모델과 다른 모델) |

Graphiti는 [getzep/graphiti](https://github.com/getzep/graphiti) `fb60e59`을 그대로 썼다. 구축 과정에서 겪은 문제와 해결 방법은 [`docs/experiments.md`](docs/experiments.md) §2에 있다.

### 3.2 연결 정보 개입 실험

모든 조건에서 **seed 정보는 같다**: Graphiti hybrid search(BM25 + cosine, BFS 없음, rerank)의 top-10 fact와 top-20 entity다. 조건마다 **덧붙이는 fact 10개만** 다르다.

| 조건 | 역할 | 덧붙이는 fact 10개 |
|---|---|---|
| `fixed_only` | 기본 상태 | 없음 |
| `connect` | **실험 조건** | 3-hop 이내 경로 위에서 서로 다른 seed 묶음을 잇는 fact (짧은 경로 우선) |
| `nonconnect` | **주 대조군** | seed 한쪽에만 붙어 묶음을 잇지 않는 fact. `connect`와 질문 유사도를 1:1로 맞추고 겹치지 않게 골랐다 |
| `relevance` | 참고 | 검색 순위 11~20위 fact |

핵심 비교는 **`connect − nonconnect`** 이다. 정보의 양과 관련도를 맞췄으므로 두 조건의 차이는 연결 여부뿐이다.

| 조작 확인 (MuSiQue) | fixed_only | connect | nonconnect |
|---|---|---|---|
| seed 묶음 수 (median) | 17 | **11** | 17 |
| 덧붙인 fact의 질문 cosine (mean) | — | 0.385 | 0.377 |

통계 검정은 짝지은 exact McNemar test와 bootstrap 95% CI(10,000회)로 했다.

## 4. 결과

### 4.1 MuSiQue: hop 수에 따른 효과

| 질문 | n | fixed_only | connect | nonconnect | relevance | **connect − nonconnect** | 결과가 갈린 문항 (connect만:nonconnect만) | p |
|---|---|---|---|---|---|---|---|---|
| 2-hop | 100 | 46% | 46% | 47% | 48% | −1%p [−8, +5] | 5 : 6 | 1.00 |
| 3-hop | 100 | 45% | 44% | 44% | 46% | 0%p [−6, +5] | 4 : 4 | 1.00 |
| **4-hop** | 100 | 41% | **47%** | 42% | 45% | **+5%p [−1, +12]** | **8 : 3** | 0.23 |
| 전체 | 300 | 44.0% | 45.7% | 44.3% | 46.3% | +1.3%p [−2.3, +5.0] | 17 : 13 | 0.58 |

- **4-hop에서 연결형이 비연결형보다 5%p 높고, 아무것도 덧붙이지 않은 기본 상태보다 6%p 높다.**
- 2-hop에서는 효과가 없고, hop이 늘수록 연결형이 유리해진다. 여러 단계를 이어야 하는 질문일수록 연결 정보가 쓸모 있다는 가설의 방향과 일치한다.
- context에 정답 문자열이 들어간 문항 수(4-hop)는 fixed_only 36, **connect 44**, nonconnect 42다. 연결형이 정답에 닿는 정보를 조금 더 끌어왔다.

### 4.2 LongMemEval_s: 대화 기억에서는 효과 없음

| n | fixed_only | connect | nonconnect | relevance | connect − nonconnect | p |
|---|---|---|---|---|---|---|
| 500 | 54.4% | 53.8% | 56.2% | 55.8% | −2.4%p [−5.0, 0.0] | 0.088 |

대화 기억 graph에서는 연결형 fact 10개 중 평균 **7.2개가 `user`·`assistant` 노드**를 지난다. 이런 연결은 "둘 다 사용자 이야기"라는 정보만 줄 뿐 추론 사슬이 되지 않는다고 본다.

### 4.3 참고: DPR vs Graphiti (LongMemEval_s 500문항)

같은 답변·채점 모델 기준으로 DPR(user turn 단위, Qdrant) **57.2%**, Graphiti(BM25 + cosine + BFS, fact 20 + entity 20) **55.2%** 였다. 질문 유형별 결과는 [`docs/experiments.md`](docs/experiments.md) §3에 있다.

## 5. 한계와 다음 단계

**한계**
- **통계적으로 유의하지 않다.** 4-hop의 8:3은 우연으로도 나올 수 있다(p=0.23). 2·3·4-hop 중 효과가 보인 한 집단을 고른 셈이므로 다중 비교 문제도 있다.
- **처리 강도가 약했다.** MuSiQue graph는 작아서(질문당 fact 중앙값 89개), 133/300문항에서 조건을 만족하는 fact가 10개에 못 미쳤다.
- **정답이 context에 있느냐가 더 크게 작용했다.** 기본 상태 기준으로 정답이 context에 있으면 71.5%, 없으면 20.9%다. 연결 효과는 이보다 훨씬 작다.
- **절대 수치는 paper와 비교할 수 없다.** 채점 모델이 paper(GPT-4o)와 다르다. 조건 간 상대 비교는 유효하다.

**다음 단계**
1. **확증 실험:** MuSiQue dev의 4-hop 405문항 전체로, `connect − nonconnect` 하나만 사전에 주 결과로 정하고 검정한다. 지금 수준의 효과(결과가 갈리는 비율 약 11%, 차이 5%p)라면 약 340문항이 필요하다.
2. 연결형 fact가 정답 근거 paragraph(supporting paragraph)에서 나왔는지 표시해, 정답 사슬을 잇는 연결과 아무 연결을 구분한다.
3. 위 결과를 바탕으로 BFS 대신 "이 방향으로 가면 정답 근거가 있는가"를 예측하는 탐색으로 바꾼다([`docs/method.md`](docs/method.md)).

## 6. 재현

GPU 약 96GB(RTX PRO 6000 Blackwell 1장)에서 실행했다. LongMemEval_s graph 구축은 재시작 포함 약 5일, MuSiQue 300문항 구축은 약 1.7시간이 걸렸다.

```bash
# 1) 환경
git clone https://github.com/getzep/graphiti.git && git -C graphiti checkout fb60e59
git clone --depth 1 https://github.com/xiaowu0162/LongMemEval.git        # 공식 채점 prompt
conda create -n graphdb python=3.12 && conda activate graphdb
(cd graphiti && uv export --frozen --no-dev --no-emit-project --no-hashes > ../reqs.txt)
uv pip install -r reqs.txt && uv pip install -e graphiti --no-deps
uv pip install torch transformers sentence-transformers qdrant-client networkx pandas backoff tqdm
conda create -n graphdb-vllm python=3.12 && conda activate graphdb-vllm
uv pip install vllm --torch-backend=auto
conda install -c nvidia cuda-nvcc=13.2 cuda-driver-dev=13.2   # FlashInfer JIT(FP8 KV)용

# 2) 데이터 (data/)
curl -L -o data/longmemeval_s.json https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/main/longmemeval_s
curl -L -o data/musique_ans_v1.0_dev.jsonl https://huggingface.co/datasets/bdsaglam/musique/resolve/main/musique_ans_v1.0_dev.jsonl

# 3) 서버
docker run -d --name graphdb-neo4j -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
  -v $PWD/neo4j/data:/data -e NEO4J_AUTH=neo4j/<password> -e NEO4J_PLUGINS='["apoc"]' neo4j:5.26.2
tmux new -d -s vllm-llm   "GPU_UTIL=0.40 scripts/serve_vllm.sh llm"     # :8000
tmux new -d -s vllm-embed "scripts/serve_vllm.sh embed"                 # :8001
tmux new -d -s vllm-judge "scripts/serve_vllm.sh judge"                 # :8003

# 4) MuSiQue 4-hop 결과 재현
python scripts/build_musique_graph.py
python scripts/connectivity_experiment.py --benchmark musique
python scripts/judge_answers.py results/conn_musique_answers.csv results/judged_conn_musique_answers.csv --task-override multi-session
python scripts/analyze_connectivity.py results/judged_conn_musique_answers.csv --out results/conn_musique_summary.csv
```

- 스크립트의 Neo4j 비밀번호 기본값은 `graphdb-lme`이다. `--neo4j-password` 또는 `NEO4J_PASSWORD`로 바꿀 수 있다.
- 오래 걸리는 작업은 `scripts/gpu_watchdog.sh <세션> <완료표시파일> '<명령>'`으로 감싸 실행하면 된다. 멈추거나 비정상 종료되면 자동으로 이어서 다시 실행한다.

## 7. 저장소 구성

| 경로 | 내용 |
|---|---|
| `scripts/build_lme_graph.py`, `build_musique_graph.py` | Graphiti graph 구축 (중단 후 재실행하면 이어서 진행, 32K 초과 시 128K 서버로 재시도) |
| `scripts/answer_lme.py` | DPR(Qdrant) / Graphiti 답변 생성 |
| `scripts/connectivity_experiment.py` | 연결 정보 개입 실험 (`--benchmark lme\|musique`) |
| `scripts/judge_answers.py`, `analyze_connectivity.py` | 채점, McNemar·bootstrap 검정 |
| `scripts/serve_vllm.sh`, `vllm_site/`, `neo4j.sh`, `gpu_watchdog.sh` | 서버 실행·감시 |
| `scripts/export_group_graphml.py` | 질문 하나의 graph를 GraphML로 export (Gephi용) |
| `results/judged_conn_{lme,musique}_answers.csv` | 질문 × 조건별 답변과 채점 결과 |
| `results/conn_{lme,musique}_summary.csv` | 조건·유형·hop별 정확도와 검정 결과 |
| `results/bfs_seed_counts.csv`, `bfs_connectivity.csv` | 질문별 seed 수와 연결성 |
| `docs/overview.md`, `method.md`, `experiments.md` | Graphiti 구조, 제안 방법, 실험 전체 기록 |

## 데이터·코드 출처

- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (MIT): 데이터와 채점 prompt.
- [MuSiQue](https://github.com/StonyBrookNLP/musique) (CC BY 4.0): 데이터.
- [Graphiti](https://github.com/getzep/graphiti) (Apache-2.0): graph 구축·검색.
- `results/`의 CSV에는 위 데이터셋의 질문과 정답 문장이 포함되어 있다.
