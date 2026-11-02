# Overview

Domain: Graph RAG에서의 multi-hop graph search

## 1. Graphiti 구조 (Zep, 2025 기준)

기준: Zep: A Temporal Knowledge Graph Architecture for Agent Memory ([Rasmussen et al., 2025](https://arxiv.org/abs/2501.13956), [getzep/graphiti](https://github.com/getzep/graphiti)). Zep은 LLM agent용 memory service이고, 핵심 component인 Graphiti는 unstructured conversation data와 structured business data를 **episode 단위로 받아 graph를 dynamic하게 update**하면서 fact의 validity period를 함께 보존하는 bi-temporal knowledge graph engine이다.

- episode: Graphiti에 들어오는 raw input 단위(message, text, JSON 하나).
- bi-temporal: 두 개의 timeline(사실이 참이었던 시간, system에 기록된 시간)을 함께 관리한다는 뜻. 1.1에서 설명.

### 1.1 Graph structure

graph $\mathcal{G}=(\mathcal{N},\mathcal{E},\phi)$는 세 계층의 subgraph로 이루어진다.

- $\mathcal{G}$: Graphiti knowledge graph 전체.
- $\mathcal{N}$: node set.
- $\mathcal{E}$: edge set.
- $\phi: \mathcal{E} \to \mathcal{N} \times \mathcal{N}$: 각 edge의 양 끝 node를 돌려주는 incidence function. search function $\varphi$(1.2)와 다른 기호다.

| Tier | Node | Edge | Text / embedding field |
|---|---|---|---|
| Episode $\mathcal{G}_e$ | Episode: raw message · text · JSON, reference time $t_{ref}$ | Episodic edge: episode → 언급된 entity | raw content (lossless store, provenance 추적용) |
| Semantic Entity $\mathcal{G}_s$ | Entity: name, summary | Entity edge(fact): relation type, fact sentence, $t_{valid}$, $t_{invalid}$, $t'_{created}$, $t'_{expired}$ | entity name embedding, fact embedding |
| Community $\mathcal{G}_c$ | Community: name, summary | Community edge: community → member entity | community name embedding |

- $\mathcal{G}_e$, $\mathcal{G}_s$, $\mathcal{G}_c$: 각각 episode, semantic entity, community subgraph.
- $t_{ref}$: episode가 생성된 reference time(예: message 전송 시각). relative date("2주 전")를 absolute date로 바꿀 때 쓴다.
- $T$ timeline($t_{valid}$, $t_{invalid}$): fact가 실제로 참이었던 기간. $t_{valid}$는 시작, $t_{invalid}$는 끝.
- $T'$ timeline($t'_{created}$, $t'_{expired}$): system에 기록된 시각과 invalidate된 시각.
- provenance: 추출된 fact가 어느 원문에서 왔는지에 대한 출처 정보.

모순되는 새 fact가 들어오면 기존 edge를 지우지 않고 $t_{invalid}$를 새 edge의 $t_{valid}$로 설정해 invalidate한다(edge invalidation).

설명용 예시(paper에 없는 data): Episode 2가 들어오면서 `Alice –WORKS_FOR→ Acme` edge가 invalidate되고 `Alice –WORKS_FOR→ Globex` edge가 추가된 상태.

```mermaid
flowchart TB
  subgraph GC["Community subgraph G_c"]
    C1(["Community: Alice career<br/>summary"])
  end

  subgraph GS["Semantic Entity subgraph G_s"]
    ALICE["Entity: Alice<br/>summary"]
    ACME["Entity: Acme"]
    GLOBEX["Entity: Globex"]
    SEOUL["Entity: Seoul"]
  end

  subgraph GE["Episode subgraph G_e"]
    E1[/"Episode 1 · t_ref 2025-03-01<br/>Alice: 이번 달부터 Acme 서울 지사에서 일해"/]
    E2[/"Episode 2 · t_ref 2025-09-10<br/>Alice: Acme 그만두고 Globex로 옮겼어"/]
  end

  C1 -->|community edge| ALICE
  C1 --> ACME
  C1 --> GLOBEX

  ALICE -->|"WORKS_FOR<br/>valid 2025-03-01<br/>invalid 2025-09-10 · invalidated"| ACME
  ALICE -->|"WORKS_FOR<br/>valid 2025-09-10<br/>invalid none"| GLOBEX
  ACME -->|"LOCATED_IN"| SEOUL

  ALICE -.-|episodic edge| E1
  ACME -.- E1
  SEOUL -.- E1
  ALICE -.- E2
  ACME -.- E2
  GLOBEX -.- E2
  linkStyle 6,7,8,9,10,11 stroke-dasharray:4 4
```

### 1.2 Pipeline

```mermaid
flowchart TD
  subgraph ING["Ingestion: episode마다 incremental 실행"]
    EP["Episode input<br/>message · text · JSON + t_ref"] --> NER["LLM: entity extraction<br/>current + previous n=4 messages, reflection"]
    NER --> ERES["Entity resolution<br/>name embedding cosine + full-text candidates<br/>→ LLM duplicate check → name · summary update"]
    ERES --> FACT["LLM: fact edge extraction"]
    FACT --> FRES["Edge deduplication<br/>hybrid search within same entity pair → LLM"]
    FRES --> TEMP["LLM: temporal extraction<br/>t_valid · t_invalid"]
    TEMP --> INV["LLM: contradiction check<br/>→ set t_invalid on old edge"]
    ERES --> COMM["Dynamic community extension<br/>assign to neighbors' plurality community → summary update"]
    INV --> KG[("Graphiti graph<br/>G_e · G_s · G_c")]
    COMM --> KG
    REFRESH["Periodic full refresh<br/>label propagation"] -.-> KG
  end

  subgraph RET["Retrieval: f = χ ∘ ρ ∘ φ"]
    Q["Query α"] --> SRCH["φ search<br/>cosine · BM25<br/>target: fact · entity name · community name"]
    SRCH --> BFS["φ_bfs: n-hop BFS<br/>seed = search results or given nodes"]
    SRCH --> RR["ρ reranker<br/>RRF · MMR · episode-mentions<br/>· node distance · cross-encoder"]
    BFS --> RR
    RR --> CON["χ constructor<br/>fact + validity range · entity name + summary<br/>· community summary"]
    CON --> CTX["Context string β"]
    CTX --> GEN["Agent LLM: answer generation"]
  end

  KG -.-> SRCH
  KG -.-> BFS
```

Diagram의 retrieval 기호:

- $f = \chi \circ \rho \circ \varphi$: retrieval 전체 function. $f(\alpha) = \chi(\rho(\varphi(\alpha))) = \beta$.
- $\alpha$: query string.
- $\beta$: agent LLM에 넘기는 context string.
- $\varphi$ (search): query → (entity edge list, entity node list, community node list). candidate를 넓게 모은다(high recall).
- $\varphi_{bfs}$: $\varphi$ 중 seed에서 graph를 breadth-first로 따라가는 method. $n$-hop의 $n$은 BFS max hop 수(ingestion의 "previous n=4 messages"와는 별개).
- $\rho$ (reranker): candidate list → reordered candidate list. precision을 높인다.
- $\chi$ (constructor): candidate list → $\beta$. edge는 fact와 validity range, entity는 name과 summary, community는 summary를 string으로 만든다.

Diagram의 기타 용어:

- reflection: 추출 결과를 LLM이 다시 검토해 hallucination을 줄이고 누락을 보완하는 단계.
- entity resolution: 새로 추출한 entity가 기존 entity와 같은지 판정해 merge하는 단계.
- hybrid search: embedding similarity와 full-text search를 함께 쓰는 search.
- plurality community: neighbor들이 가장 많이 속한 community.
- label propagation: 각 node가 neighbor 다수의 label을 따라가도록 반복해 community를 찾는 algorithm.
- RRF: reciprocal rank fusion. 여러 search 결과의 순위를 합치는 방법.
- MMR: maximal marginal relevance. relevance와 diversity를 함께 고려하는 reranking.
- episode-mentions: entity·fact가 대화에서 언급된 빈도로 순위를 매기는 reranker.
- node distance: 지정한 centroid node와의 graph distance로 순위를 매기는 reranker.
- cross-encoder: query와 candidate를 함께 input으로 넣어 relevance score를 내는 model.

동작 설명:

- **Ingestion**: episode 하나마다 extraction → resolution → temporal extraction → invalidation이 실행되고, 단계마다 LLM을 호출한다. graph write는 LLM이 생성한 query가 아니라 predefined Cypher로 한다.
- **Community**: GraphRAG의 Leiden 대신 label propagation을 쓴다.
  - dynamic extension은 새 entity를 plurality community에 넣는 single-step update만 하므로 full recomputation 결과와 점점 달라진다. paper도 periodic refresh가 필요하다고 밝힌다.
  - community summary는 member node를 map-reduce 방식으로 반복 summarize해 만든다. summary에서 key term을 뽑은 community name을 embedding해 search에 쓴다.
- **Search**: 세 search method는 서로 다른 similarity를 잡는다. BM25는 word similarity, cosine은 semantic similarity, BFS는 graph proximity(같은 대화 context에 등장)를 본다. BFS는 initial search 결과에서 n-hop 안의 node·edge를 더하며, 최근 episode를 seed로 넣어 최근 언급된 entity·relation을 context에 포함할 수 있다.
- **LLM 사용 위치**: paper에 기술된 search($\varphi$)·rerank($\rho$) method 중 LLM을 쓰는 것은 optional인 cross-encoder reranker뿐이다. 그 밖의 LLM 호출은 ingestion 단계와 최종 answer generation에 있다.

- Leiden: GraphRAG가 쓰는 community detection algorithm.
- map-reduce: 부분별로 summary를 만든 뒤(map) 합쳐 최종 summary를 만드는(reduce) 방식.
