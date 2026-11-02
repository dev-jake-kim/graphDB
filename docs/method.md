# [Spec] Graphiti BFS search를 query-conditioned value-guided expansion으로 대체

## 요약

Graphiti graph search의 BFS 단계 $\varphi_{bfs}$는 seed node에서 고정 depth $N$까지 모든 방향을 expand한 뒤, 결과를 정렬 없이 20개로 자른다. 그래서 depth를 키우면 무엇이 남을지가 임의가 되고, $N$-hop 밖의 evidence는 찾지 못한다.

- $\varphi_{bfs}$: seed node에서 graph를 breadth-first로 따라가며 candidate를 모으는 Graphiti search method.
- $N$: BFS max depth(hop 수). Graphiti default는 3.
- seed node: 탐색을 시작하는 node. $\varphi_{cos}$·$\varphi_{bm25}$가 찾은 entity 등.
- node expansion (expand): DB에서 그 node에 붙은 edge를 모두 조회해 수집하고, edge 반대쪽 node들을 다음 expansion candidate로 올리는 것. 한 번 expand하면 그 방향으로 1 hop 나아간다.
- evidence: query에 답하는 데 필요한 fact(edge).

이 문서는 BFS를 **query-conditioned value function $V_\theta(q, v)$가 priority를 정하는 budget-constrained best-first expansion**으로 바꾸는 것을 제안한다. evidence가 있는 방향만 깊게 들어가므로 search depth가 방향마다 달라진다.

- $q$: query.
- $v$: expansion candidate node.
- $V_\theta(q, v)$: "$v$ 방향으로 몇 hop 가면 아직 못 모은 evidence가 있는가"를 예측하는 learned model.
- $\theta$: $V_\theta$의 learnable parameter.
- best-first expansion: candidate 중 score가 가장 높은 node부터 expand하는 search.
- budget-constrained: query 하나에 expand할 수 있는 node 수에 상한(budget)을 둔다는 뜻.

Graphiti search pipeline의 나머지 단계인 $\rho$와 $\chi$는 바꾸지 않는다.

- $\rho$: reranker. candidate 순서를 다시 매긴다.
- $\chi$: context constructor. candidate를 LLM input string으로 바꾼다.

## 1. Background: Graphiti BFS search

Graphiti search는 세 function의 합성 $f(\alpha) = \chi(\rho(\varphi(\alpha))) = \beta$로 구성된다([Zep paper §3](https://arxiv.org/abs/2501.13956), graph 구조는 `overview.md` 참고).

- $f$: Graphiti search 전체 function.
- $\alpha$: query string(Zep paper 표기). 본 문서의 $q$와 같다.
- $\beta$: search 결과로 만든 context string. agent LLM에 전달된다.
- $\varphi$: search function. query에서 candidate를 모은다.

세 function의 input/output과 역할은 다음과 같다.

| Function | Input → Output | 역할 |
|---|---|---|
| $\varphi$ (search) | query $\alpha$ → (entity edge list, entity node list, community node list) | 관련 있을 만한 candidate를 넓게 모은다(high recall). method는 $\varphi_{cos}$, $\varphi_{bm25}$, $\varphi_{bfs}$ 세 가지 |
| $\rho$ (reranker) | candidate list → reordered candidate list | precision을 높인다. RRF, MMR, episode-mentions, node distance, cross-encoder 중 선택 |
| $\chi$ (constructor) | candidate list → $\beta$ | edge는 fact와 validity range, entity는 name과 summary, community는 summary를 string으로 만든다 |

- $\varphi_{cos}$: query embedding과 cosine similarity가 높은 candidate를 찾는 search.
- $\varphi_{bm25}$: BM25 full-text search.

$\varphi_{bfs}$는 $\varphi_{cos}$·$\varphi_{bm25}$ 결과(또는 지정한 node)를 seed로 graph를 따라 candidate를 추가한다. `getzep/graphiti` main branch code 기준 현재 동작은 다음과 같다.

| 항목 | 동작 | 위치 |
|---|---|---|
| Depth $N$ | `bfs_max_depth`, default `MAX_SEARCH_DEPTH = 3`. SearchConfig에서 변경 가능 | `search/search_config.py`, `search/search_utils.py` |
| Path | `(origin)-[:RELATES_TO\|MENTIONS*1..depth]->(:Entity)`. directed. MENTIONS는 Episodic→Entity라 entity에서 episode로는 못 들어감 | `search_utils.py: edge_bfs_search` |
| Return | `RETURN DISTINCT ... LIMIT $limit`. limit = 2 × `DEFAULT_SEARCH_LIMIT`(10) = 20. **ORDER BY 없음** | 같은 위치, `search/search.py` |

- `RELATES_TO`: entity 사이의 fact edge.
- `MENTIONS`: episode에서 그 episode가 언급한 entity로 가는 edge.

## 2. Problem

### 2.1 Depth를 키울 수 없다
depth $N$까지의 candidate 수는 대략 $b^N$으로 늘어나지만, return은 20개로 고정되고 정렬 없이 truncate된다. depth를 키울수록 query와 무관한 candidate가 20개 자리를 차지할 확률이 커지므로 depth를 실질적으로 키울 수 없다. 결과적으로 $N$-hop 밖의 evidence는 닿지 않고, $N$-hop 안의 evidence도 잘릴 수 있다.

- $b$: node당 평균 neighbor 수(branching factor).

### 2.2 Expansion이 query와 무관하다
BFS는 모든 방향을 같은 depth로 expand한다. multi-hop query에서 필요한 것은 evidence로 이어지는 몇 개 방향뿐인데, 나머지 방향에도 같은 cost를 쓴다. query relevance는 BFS가 끝난 뒤 $\rho$에서야 반영된다.

### 2.3 Immediate relevance만으로는 해결되지 않는다
BFS를 "query와 유사한 neighbor부터 expand"(cosine greedy)로 바꾸면 2.2는 일부 줄지만, **bridge node**를 놓친다. bridge node를 고르려면 "이 node 뒤에 무엇이 있는가"를 평가해야 한다.

- bridge node: query와 surface similarity는 낮지만 evidence로 가는 path 위에 있는 node.

## 3. Goals / Non-goals

**Goals**
- query에 따라 방향별 search depth가 달라지는 expansion.
- expansion budget(expand한 node 수, return candidate 수)을 명시적으로 제어.
- $\varphi_{bfs}$의 drop-in replacement. seed input과 $\rho$·$\chi$ interface는 그대로 유지.
- node ID에 의존하지 않아(inductive), episode ingestion으로 graph가 커져도 retraining 없이 새 node에 적용.

**Non-goals**
- ingestion pipeline, $\rho$, $\chi$ 변경.
- budget 내 evidence 수를 최대화하는 optimal subgraph search. 이 문제는 prize-collecting Steiner / orienteering 계열로 NP-hard이며, 본 제안은 approximate heuristic이다.

## 4. Proposal

### 4.1 Value function

node를 expand하면 그 node에 붙은 모든 edge가 드러난다. 각 candidate node의 value를 "expand하면 바로 아직 못 모은 evidence가 나오는가, 아니면 neighbor 중 가장 좋은 쪽으로 몇 hop 더 가야 하는가"로 정의한다.

$$V^*(q, v; S) = \max\Big(h_S(q, v),\ \gamma \cdot \max_{v' \in \text{child}(v)} V^*(q, v'; S)\Big)$$

- $V^*(q, v; S)$: ground-truth value. $V_\theta$가 approximate하려는 대상이다.
- $S$: 지금까지 수집한 edge set(collected set).
- $h_S(q, v) \in \{0, 1\}$: $v$를 expand하면 $\text{Gold}(q)$ 중 $S$에 없는 edge가 하나 이상 드러나면 1, 아니면 0.
- $\text{Gold}(q)$: query $q$의 gold evidence edge set(label).
- $\gamma$: discount factor, $0 < \gamma < 1$. evidence가 1 hop 멀어질 때마다 value에 곱한다.
- $\text{child}(v)$: $v$의 neighbor node set. search에 쓰는 neighbor relation과 같고, default는 bidirectional.
- $v'$: $v$의 neighbor node 하나.

이 식의 solution은 $V^*(q, v; S) = \gamma^{d_S(v)}$다. 즉 $V^*$는 "이 방향으로 몇 hop 가면 아직 못 모은 evidence가 있는가"를 나타낸다. 이 값이 높은 방향만 깊게 expand되므로 search depth가 방향별로 정해진다. 단, $d_S$는 가장 가까운 uncollected evidence까지의 distance이지, evidence가 모두 모이는 depth는 아니다.

- $d_S(v)$: $v$에서 "$S$에 없는 evidence를 드러내는 node"까지의 shortest expansion 수. 도달할 수 없으면 $d_S = \infty$이고 $V^* = 0$.

**Property 1: unique fixed point.** 식의 우변을 operator $T$로 보면 $T$는 sup-norm에 대해 $\gamma$-contraction이다. 따라서 식을 만족하는 $V^*$는 하나뿐이고, evidence가 없는 cycle에서는 solution이 0이다.

- $T$: value function $V$를 받아 $T(V)(v) = \max\big(h_S(q, v), \gamma \max_{v'} V(v')\big)$를 돌려주는 Bellman operator.
- sup-norm: 모든 node에서의 error 중 최댓값.
- $\gamma$-contraction: 두 input 사이의 distance를 $T$가 최소 $\gamma$배로 줄인다는 뜻. 이 성질이 있으면 fixed point가 유일하다.

**Property 2: exact computation.** $h_S = 1$인 node들에서 reverse multi-source BFS를 한 번 돌리면 모든 $d_S(v)$가 구해지며, cost는 $O(|\mathcal{N}| + |\mathcal{E}|)$다. evidence label이 있으면 training target을 정확히 만들 수 있다(4.5).

- $\mathcal{N}$: graph의 node set.
- $\mathcal{E}$: graph의 edge set.

**Variant** (supervised learning 전용): evidence가 많이 몰린 hub를 더 높게 평가하려면 다음 식을 쓴다. evidence별 BFS로 정확히 계산되지만, 단일 Bellman equation이 아니므로 TD learning(4.5)에는 쓰지 않는다.

$$V_\Sigma(q, v; S) = \sum_{g \in \text{Gold}(q) \setminus S} \gamma^{d_g(v)}$$

- $g$: 아직 모으지 않은 evidence edge 하나.
- $d_g(v)$: $v$에서 $g$를 드러내는 node까지의 shortest expansion 수.

### 4.2 Design decisions and rejected alternatives

| Decision | Rejected alternative | 이유 |
|---|---|---|
| max-form $\max(h_S, \gamma \max V')$ | additive form $r + \gamma \max V'$ (path를 따라 reward를 더함) | additive form은 graph의 cycle을 돌수록 값이 쌓인다. visited node를 제외하면 값이 path history에 의존하고, optimal value 계산이 longest path problem(NP-hard)이 된다. max-form은 fixed point가 유일하고 BFS로 정확히 계산된다 |
| value를 $S$에 conditioned로 정의 | $S$와 무관한 $V(q, v)$ | $S$가 없으면 evidence $g_1$을 모은 뒤에도 그 주변이 계속 높게 남는다. search가 $g_1$ 주변을 BFS처럼 훑는 것으로 degenerate하고, evidence를 다 모은 뒤에도 pruning으로 멈추지 않는다 |
| action unit = node expansion | edge 하나씩 따라가기 | DB는 node를 expand할 때 붙은 edge를 모두 돌려주므로 cost가 node 단위로 든다. edge 단위로 하면 같은 node pair 사이의 두 번째 fact를 버리게 된다 |
| budget-constrained best-first의 learned heuristic으로 정의 | path 하나를 걷는 agent의 MDP | 실제 절차는 frontier에서 골라 set을 모은다. path MDP의 value를 priority로 쓰면 objective와 procedure가 맞지 않는다 |
| edge validity를 input feature로 | query 시점에 valid한 edge만 남김(hard filter) | Graphiti는 invalidated edge를 validity range와 함께 보존하고 context에 넘긴다. "처음 다닌 회사" 같은 temporal query는 invalidated edge가 evidence다 |
| bidirectional search를 default로 | Graphiti와 같은 directed(`->`) | directed에서는 entity → episode 이동이 불가해, episode를 거치는 bridge(같은 대화에 함께 등장한 entity)가 끊긴다. baseline BFS도 두 방향 모두 돌려 공정하게 비교한다 |
| hub candidate는 lightweight $V_\theta$ head로 1차 filtering | cosine top-k로 filtering | bridge edge는 query와 surface similarity가 낮아 cosine filtering에서 먼저 잘린다 |

- $r$: node별 immediate reward.
- $V'$: neighbor node의 value.
- $g_1$: 먼저 모은 evidence edge.
- MDP: Markov decision process. state·action·reward로 sequential decision-making을 정의하는 framework.
- frontier: 아직 expand하지 않은 candidate node 전체.
- degenerate: 원래 의도한 동작이 아니라 더 단순한(여기서는 BFS 같은) 동작으로 무너짐.

### 4.3 Search procedure

1. **Seed**: 기존 $\varphi_{cos}$·$\varphi_{bm25}$ 결과의 entity(및 지정한 episode).
2. **Queue**: node 단위 priority queue. candidate $v$의 score는 $v$로 들어오는 edge들 중 $\max_e V_\theta(q, e, v; S)$. 같은 $v$가 다른 edge로 다시 들어오면 최댓값으로 update한다.
   - $e$: $v$로 들어오는 edge(incoming edge).
   - $V_\theta(q, e, v; S)$: $V^*(q, v; S)$를 approximate하는 learned model. incoming edge $e$를 input feature로 추가로 받는다.
3. **Expand**: round마다 score 상위 $k$개 node를 query 1회로 expand한다. 드러난 edge는 edge UUID로 deduplicate해 $S$에 추가하고, 새 candidate를 scoring해 queue에 넣는다. 이미 expand한 node는 다시 expand하지 않는다.
   - $k$: 한 round에 expand하는 node 수.
   - query 1회: Cypher `UNWIND`로 여러 node를 한 번에 조회.
4. **Rescore**: $S$가 바뀌면 queue에 있던 candidate의 score가 stale해지므로, round마다 queue 상위 candidate를 다시 scoring한다.
5. **Pruning**: $V_\theta < \tau$인 candidate는 queue에서 제거한다. $\tau = \gamma^{N_{max}}$로 두면 "uncollected evidence까지 predicted distance가 $N_{max}$ hop을 넘는 방향은 버린다"는 의미다.
   - $\tau$: pruning threshold.
   - $N_{max}$: 허용하는 max predicted distance(hop 수).
6. **Termination**: queue가 비거나 expand한 node 수가 $B$에 이르면 멈춘다. optional로 learned sufficiency classifier를 붙여 early stop할 수 있다.
   - $B$: query당 expansion budget(expand할 수 있는 max node 수).
   - sufficiency classifier: evidence가 충분히 모였는지 판정하는 classifier. PathRetriever의 EOE(end-of-evidence) 방식.
7. **Output**: $S$를 기존 $\rho$ → $\chi$로 넘긴다.

### 4.4 $V_\theta$ input features

node ID는 쓰지 않는다. 새 node·edge도 ingestion 시점에 Graphiti가 만드는 embedding만으로 평가할 수 있다.

| Category | Features |
|---|---|
| Query | query $q$의 embedding |
| Incoming edge $e$ | fact embedding, relation type. training target $V^*(q, v; S)$는 $e$와 무관하며, $e$는 feature로만 쓴다 |
| Candidate node $v$ | name·summary embedding, degree, relation type distribution, 1-hop fact embedding aggregate(indexing 시 precompute) |
| Structure | seed로부터의 distance encoding(DDE) |
| Temporal | query reference time 대비 edge valid/invalidated/unknown, $t'_{expired}$ 여부. reference time은 query 안의 날짜 표현을 rule-based로 추출하고, 없으면 query 시각 |
| Episode | content embedding |
| Collected state | $S$ summary: 수집한 edge 수, embedding mean |

- degree: node에 연결된 edge 수.
- DDE: directional distance encoding. seed로부터의 방향별 distance를 encoding하는 SubgraphRAG의 structural feature.
- $t'_{expired}$: Graphiti가 edge를 invalidate한 system time.
- query reference time: query가 가리키는 시점(예: "2024년에 Alice가 다닌 회사"의 2024년).

text feature만으로는 node 뒤에 무엇이 있는지 표현되지 않으므로 structural feature를 함께 쓴다. Graphiti entity summary가 neighbor 정보를 일부 담는다는 가정은 summary feature ablation으로 확인한다.

- ablation: 특정 feature나 component를 빼고 성능 변화를 보는 실험.

### 4.5 Training

**Supervised learning (default: evidence label $\text{Gold}(q)$가 있을 때)**

query마다 $S$를 만들고, $h_S = 1$인 node들에서 BFS를 한 번 돌려 $d_S(v)$를 정확히 구한다. inference 때 $S$에는 evidence가 아닌 edge도 섞이므로, training 때 $S$ = ($\text{Gold}(q)$의 random subset) ∪ (현재 $V_\theta$로 돌린 search가 실제로 수집한 edge)로 구성해 distribution을 맞춘다. bootstrapping·target network·overestimation 문제가 없고, 같은 exact value가 oracle upper bound가 된다.

- bootstrapping: model 자신의 prediction으로 training target을 만드는 것.
- target network, overestimation: 아래 TD learning에서 설명.
- oracle upper bound: 정답 정보를 써서 얻는 성능 상한.

$\gamma^{d}$에 MSE로 regression하면 먼 distance끼리 값 차이가 사라진다. 예를 들어 $\gamma = 0.5$에서 $\gamma^4 = 0.0625$, $\gamma^5 \approx 0.031$이다. 이 방법의 핵심 구간이 먼 distance이므로, $d$를 ordinal classification으로 직접 예측하고 $V = \mathbb{E}[\gamma^d]$로 환산하거나 ranking loss를 쓴다.

- MSE: mean squared error.
- ordinal classification: class $0, 1, \dots, D_{max}, \infty$ 중 하나로 $d$를 예측하는 순서가 있는 classification.
- $D_{max}$: 예측할 max distance.
- $\mathbb{E}[\gamma^d]$: 예측한 $d$ distribution에 대한 $\gamma^d$의 expectation.
- ranking loss: 절대값 대신 candidate 간 순서를 맞추도록 학습하는 loss.

**TD learning (evidence 여부를 일부 node에서만 얻을 때)**

evidence 여부 $h_S$를 LLM judge로만 얻을 수 있으면, 모든 node의 $h_S$를 알 수 없어 BFS로 target을 만들 수 없다. 이때 4.1의 식을 이용해 neighbor node에 대한 model 자신의 prediction으로 target을 만든다.

$$y = \max\big(h_S(q, v),\ \gamma \cdot \max_{v'} V_{\theta^-}(q, v'; S)\big)$$

- TD (temporal-difference) learning: 이처럼 bootstrapping으로 target을 만드는 learning 방식.
- LLM judge: LLM에게 "이 edge가 query의 evidence인가"를 판정하게 하는 것.
- $y$: node $v$의 training target.
- $\theta^-$: target network parameter. training을 안정시키려고 주기적으로만 $\theta$를 복사해 두는 frozen copy.

judge하지 않은 node는 loss에서 $h_S$ term을 masking하거나 $\hat h_\theta$로 대체한다. judge하지 않은 node를 $h_S = 0$으로 두면, 같은 feature의 node가 judge 여부에 따라 다른 target을 받아 value가 underestimate된다.

- $\hat h_\theta$: evidence 여부 $h_S$를 예측하는 auxiliary model.

training transition은 BFS log가 아니라 graph에서 직접 sampling한다. BFS log에는 depth $N$ 이하의 임의 subset만 있어 깊은 구간 data가 없다.

- transition: (node, neighbor) 한 쌍의 이동 기록.

max operator는 value를 overestimate하고, function approximation·bootstrapping·off-policy를 함께 쓰면 training이 unstable해질 수 있다(deadly triad). 이에 대비해 ensemble lower bound나 CQL-style conservative target을 쓴다.

- overestimation: max operator가 noise가 낀 estimate 중 큰 값을 골라 value를 체계적으로 높게 잡는 현상.
- off-policy: data를 모은 policy와 학습 대상 policy가 다른 setting.
- deadly triad: function approximation + bootstrapping + off-policy 조합이 divergence를 일으킬 수 있다는 RL의 알려진 문제.
- ensemble lower bound: 여러 model의 prediction 중 낮은 값을 쓰는 pessimistic estimation.
- CQL: conservative Q-learning. data에 없는 action의 value를 낮게 잡는 conservative training objective.

graph가 커져도 node ID를 쓰지 않으므로 retraining이 필수는 아니다. 새 영역의 evidence를 LLM judge로만 얻는 경우에만 그 영역에서 TD update를 돌린다.

**Labels and auxiliary signals**

MuSiQue·2WikiMultiHopQA(sentence/paragraph 단위), LongMemEval(session/turn 단위)의 evidence를 Graphiti edge에 align해야 한다(MENTIONS 경유 + string matching). label alignment 절차와 alignment accuracy를 따로 보고한다.

cross-encoder score는 input feature, auxiliary objective, $\hat h_\theta$의 initialization으로만 쓴다. max-form 식에는 additive reward term이 없으므로 potential-based reward shaping의 보장이 적용되지 않는다. Zep paper는 cross-encoder를 가장 비싼 reranker로 명시한다.

- cross-encoder: query와 candidate를 함께 input으로 넣어 relevance score를 내는 model.
- auxiliary objective: main target 외에 representation 학습을 돕기 위해 추가하는 보조 loss.
- potential-based reward shaping: reward에 보조 term을 더해도 optimal policy가 바뀌지 않도록 보장하는 기법. additive reward에서만 성립한다.

### 4.6 이 방법이 필요한 조건

$h_S$가 싸게 계산된다면, query마다 reachable region 전체에 $h_S$를 매기고 BFS로 $V^*$를 정확히 구할 수 있다. cost는 query당 $O(|\mathcal{E}|)$다. $V_\theta$의 존재 이유는 이 propagation cost를 **amortize**하는 것, 즉 search가 실제로 건드린 node만 평가하는 것이다.

따라서 같은 wall-clock time에서 learning-free propagation이 이기면 이 방법을 채택할 근거가 없다(falsification criterion).

- amortize: query마다 반복되는 계산을 미리 학습한 model로 대체해 비용을 나눠 갚는 것.
- learning-free propagation: PPR 또는 query별 exact propagation.
- PPR: personalized PageRank. seed에서 시작한 random walk의 visit probability로 node score를 매긴다.
- wall-clock time: 실제 경과 시간.
- falsification criterion: 이 결과가 나오면 가설을 기각한다는 기준.

## 5. Evaluation plan

### 5.1 Pilot measurement (구현 전, go/no-go 판단)
대상 dataset으로 Graphiti graph를 만든 뒤 다음을 측정한다.
1. gold evidence edge가 seed로부터 graph distance 3을 넘는 query 비율.
2. distance $N$ 이내지만 `LIMIT 20`에서 truncate된 비율($N$ = 1..5).
3. gold path 위 bridge edge의 query relevance distribution.

1과 3이 작으면 gain 대부분은 "score로 ORDER BY 후 LIMIT" 한 줄 수정(baseline a')으로 얻어지므로, 본 제안을 진행하지 않는다.

- go/no-go: 다음 단계로 진행할지 말지 결정하는 판단.
- gold path: seed에서 gold evidence까지 이어지는 path.

### 5.2 Budget matching
BFS·PPR에는 "expansion 수" 개념이 없으므로 세 기준을 모두 맞추고 보고한다.
1. $\rho$로 넘기는 candidate edge 수(primary, default 20).
2. DB에서 touch한 node 수.
3. wall-clock latency(round batch expansion 포함).

### 5.3 Baselines

| Baseline | Isolated effect |
|---|---|
| (a) Graphiti BFS, $N$ = 1..5, directed / bidirectional, 원본 LIMIT | reference |
| (a') BFS + cosine ORDER BY 후 LIMIT | random truncation 제거만의 효과 |
| (b) immediate relevance(cosine / cross-encoder) greedy best-first | bridge node value propagation의 효과 |
| (c) $V_\theta$ best-first + depth cap $N$ 고정 | adaptive depth의 효과 |
| (d) $V_\theta$ + budget $B$만 vs $V_\theta$ + $\tau$ pruning | query별 total expansion 조절의 효과 |
| (e) "gold path 위인가" binary classifier | distance prediction target vs binary classification |
| (e') supervised $V_\theta$ vs TD $V_\theta$ (같은 judge budget) | TD의 필요성 |
| (f) $\varphi_{cos}$ seed PPR(HippoRAG 방식) / query별 exact propagation | learning-free propagation (falsification criterion) |
| (g) exact $V^*$ oracle | upper bound |

- depth cap: depth 상한.
- judge budget: LLM judge를 호출할 수 있는 횟수 상한.

### 5.4 Metrics, stratification, datasets
- **Metrics**: $\rho$ 이전 evidence recall, $\rho$ 이후 evidence recall, answer accuracy, 5.2의 세 cost.
- **Stratification**: dataset의 hop label이 아니라, 구축된 Graphiti graph에서 seed → gold evidence edge의 실제 distance로 나눈다. stratum별 query 비율도 함께 보고한다.
- **Datasets**:
  - MuSiQue(2–4 hop), 2WikiMultiHopQA: paragraph/document 하나를 text episode로 넣어 Graphiti graph를 만든다.
  - LongMemEval: Zep paper setting을 재현한다. conversational data에는 먼 evidence가 드물 수 있으므로 5.1 결과로 포함 여부를 정한다.
  - MetaQA는 최대 3-hop triple KB라 distance 3 초과 주장을 검증할 수 없어 제외한다.

- evidence recall: gold evidence edge 중 수집된 비율.
- stratum: stratification으로 나눈 그룹 하나.

## 6. Risks and open issues

| Risk | Mitigation |
|---|---|
| $V_\theta$ overestimation으로 엉뚱한 방향을 깊게 expand | pessimistic estimation, oracle $V^*$ 대비 error 측정 |
| target benchmark에 먼 evidence가 드묾 | 5.1 pilot measurement로 먼저 판정 |
| latency 증가: BFS는 Cypher 1회, 제안은 round 수만큼 DB round-trip | round당 batch expansion, wall-clock으로 보고 |
| $S$ summary가 collected state를 충분히 표현하지 못해 모은 evidence 주변 expansion이 남음 | waste ratio 측정, 필요하면 set MDP로 확장 |
| graph 변화에 따른 distribution shift(relation type, domain) | node ID 미사용 + validity feature로 invalidation 자체의 영향은 제거. distribution shift는 temporal split evaluation으로 측정 |

- round-trip: DB에 query를 보내고 응답을 받는 왕복 1회.
- waste ratio: 전체 expansion 중 새 evidence를 드러내지 못한 expansion의 비율.
- set MDP: state에 collected edge set 전체를 담는 MDP.
- distribution shift: training data와 inference data의 분포가 달라지는 것.
- temporal split evaluation: 시간 순으로 train/test를 나눠 미래 data에서 평가하는 방식.

## 7. Related work

formulation이 가장 가까운 것은 Rennie & McCallum이므로 차이점을 명시해야 한다.

- Rennie & McCallum, ICML 1999: link text feature로 hyperlink의 discounted future reward를 학습해 web crawling 방향을 정함(RL focused crawling).
- Graph 위 RL search: MINERVA (ICLR 2018), DeepPath (EMNLP 2017), M-Walk (NeurIPS 2018, value network + MCTS), Lin et al. (EMNLP 2018, KG search reward shaping).
- Retrieval용 graph search / subgraph extraction:
  - PathRetriever (ICLR 2020, beam search + EOE termination)
  - HippoRAG (NeurIPS 2024, PPR)
  - G-Retriever (PCST로 subgraph extraction)
  - SubgraphRAG (lightweight triple scorer + DDE)
  - Think-on-Graph (ICLR 2024, LLM이 KG 위에서 beam search)

- PCST: prize-collecting Steiner tree. node reward와 edge cost를 함께 고려해 connected subgraph를 고르는 문제.
- MCTS: Monte Carlo tree search.
- KG: knowledge graph.
