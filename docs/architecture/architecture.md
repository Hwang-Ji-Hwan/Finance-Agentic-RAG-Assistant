# Finance Agentic RAG Assistant 아키텍처

[요구사항](requirements.md)을 구현하기 위한 목표 설계다. Spring Boot가 사용자 권한과 업무 데이터를 관리하고 FastAPI가 검색과 생성을 담당한다. 이렇게 분리하면 AI 서버가 중단돼도 Spring과 DB가 정상인 동안 로그인과 기존 기록 조회를 유지할 수 있다.

## 서비스 경계

```mermaid
flowchart TD
    U[사용자] --> N[Next.js]
    N --> S[Spring Boot]
    S --> APP[(PostgreSQL app)]
    S --> F[공유 PDF 볼륨]
    S --> P[FastAPI]
    F --> I[인덱싱]
    P --> I
    I --> AI[(PostgreSQL ai + pgvector)]
    P --> R[고정 RAG]
    P --> G[LangGraph]
    G --> V[도구 권한 및 인자 검증]
    V --> C[계산]
    V --> Q[문서 검색]
    R --> Q
    Q --> AI
    G --> AI
    G --> L[LLM]
    R --> L
```

| 구성 요소 | 책임과 설계 이유 |
| --- | --- |
| Next.js / TypeScript | 질문, 기록, 문서 관리, 평가 결과 화면을 제공한다. 모든 요청은 Spring을 거친다. |
| Spring Boot / Java | 인증·권한, 사용자·문서·채팅 관리, 감사 로그, 내부 AI 호출을 맡아 접근 정책을 일관되게 적용한다. |
| FastAPI / Python / PyTorch | 파싱, 청킹, 임베딩, 검색, 재정렬, 생성, 평가를 담당한다. 모델과 검색 구현은 Python 내부 인터페이스로 교체한다. |
| LangGraph / Pydantic | 단일 Agent의 상태 전이와 도구 인자 검증을 담당한다. 모델은 호출을 제안하고 Python 코드가 실행 여부를 결정한다. |
| PostgreSQL / pgvector | 한 DB에서 업무 데이터와 벡터 데이터를 별도 스키마로 관리한다. 공통 UUID로 연결한다. |
| Docker Compose | 로컬 서비스 네트워크와 DB·PDF 볼륨을 구성한다. LLM은 도구 호출을 지원하는 로컬 모델 또는 선택한 외부 API를 사용한다. |

## 문서 등록과 인덱싱 · FR-01–03

1. Spring이 관리자 권한, PDF 형식·크기, 파일명과 저장 경로를 검증한다. PDF를 공유 볼륨에 저장하고 문서 버전과 인덱싱 작업을 등록한다.
2. Spring이 FastAPI에 작업을 요청한다. Python은 PyMuPDF로 페이지별 텍스트를 읽고 문서 ID와 페이지 범위를 보존해 청크와 임베딩을 생성한다.
3. Python이 검색 데이터를 저장한다. Spring은 작업 상태를 조회하거나 완료 통보를 받아 업무 데이터에 반영한다.
4. 검색 시 사용자가 접근할 수 있는 활성 버전 중 인덱싱을 완료한 문서만 허용한다. 재처리 중인 버전이나 삭제된 문서의 청크가 답변에 섞이지 않도록 한다.

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> PROCESSING
    PROCESSING --> COMPLETED
    PROCESSING --> FAILED
    FAILED --> PENDING: 관리자 재처리
```

작업 상태와 시도 횟수, 오류를 DB에 저장한다. 실패한 작업은 관리자가 원인을 확인하고 다시 요청할 수 있다.

## 질의응답 · FR-04–07

Spring은 세션 소유권과 질문을 검증하고 요청에 허용 문서 범위를 부여한다. 같은 메시지 API에서 `mode`에 따라 내부 경로를 선택한다.

| 단계 | 고정 RAG (`rag`) | 단일 Agent (`agent`) |
| --- | --- | --- |
| 계획 | 정해진 검색·생성 순서를 실행한다. | 질문과 현재 근거를 보고 모델이 다음 행동을 제안한다. |
| 근거 수집 | 질문 임베딩과 검색 전략으로 상위 K개 청크를 조회한다. | 검증을 거쳐 문서 검색 또는 계산을 실행하고 결과를 상태에 반영한다. |
| 응답 검증 | 생성한 답변의 출처를 조회된 청크와 대조한다. | 인용 근거와 계산 결과를 실제 도구 출력과 대조한다. |

두 경로 모두 검증한 답변 또는 보류 사유를 반환한다. Spring은 세션에 메시지와 인용 정보를 저장하고 Next.js는 답변과 원문 출처를 표시한다.

### 검색 설정

초기값은 청크 512토큰, 중첩 10~20%, Top-K 5다. W07 개발 세트에서 BM25(R1), Dense(R2), 두 순위를 RRF로 결합한 Hybrid(R3), Hybrid 후보를 재정렬한 방식(R4)을 비교한다. 필요하면 청크 256·512·1024토큰과 K 1·3·5·10 중 일부만 탐색한다. 최종 비교에서는 두 모드가 동일한 검색 구현과 설정을 공유한다.

### Agent 실행 제어 · NFR-02–03

`AgentState`에는 질문, 허용 문서 ID, 메시지, 조회한 근거 ID, 도구 결과, 단계 수, 추적 ID와 상태를 보관한다. 시스템 정책과 사용자 입력, 검색 문서, 도구 출력을 구분한다. 문서 속 지시문으로 권한이나 도구 목록을 변경할 수 없다.

```mermaid
flowchart TD
    A[질문 검증 및 상태 초기화] --> B{모델의 제안}
    B -->|도구 호출| D{권한·인자·시간·호출 한도 확인}
    D -->|허용| E[도구 실행 및 상태 갱신]
    E --> B
    D -->|거부| H[안전하게 종료]
    B -->|응답| F{출처와 계산 결과 검증}
    F -->|통과| G[답변 반환]
    F -->|근거 부족| I[답변 보류]
```

| 허용 도구 | 입력 | 실행 규칙 |
| --- | --- | --- |
| `search_documents` | `query` | 서버에서 문서 권한, 활성 버전, Top-K를 제한하고 청크·페이지·출처를 반환한다. |
| `calculate` | `operation`, `operands` | 예시 수치에 허용된 산술 연산만 Decimal로 수행한다. 범위 오류, 0으로 나누기, 임의 수식 평가를 차단한다. |

- 전체 요청 제한 시간은 초기 30초다. 도구는 요청당 최대 3회 실행하며 일시적 오류의 재시도 최대 1회도 포함한다. 재시도 전에도 남은 시간과 횟수를 검사한다.
- Pydantic 검증 실패, 권한 위반, 반복 호출, 한도 소진 후 추가 호출 요청은 실행 전에 차단한다. 임의 SQL, 셸 명령, 외부 네트워크 요청, 실제 금융 거래를 도구로 제공하지 않는다.
- 검색 근거 부족은 보류로, DB·LLM 시간 초과와 모델 오류는 실패로 구분해 반환한다. AI 장애 중에도 기존 기록 조회 경로는 FastAPI를 호출하지 않는다.

## 데이터 소유권과 추적 · FR-08

Spring은 `app`, Python은 `ai` 스키마에 쓴다. 상대 서비스의 데이터를 직접 수정하지 않는다. 아래는 논리 모델이며 물리 컬럼과 인덱스는 구현 단계에서 확정한다.

| 스키마 | 테이블 | 주요 데이터 |
| --- | --- | --- |
| app | `users` | 사용자 ID, 이메일, 비밀번호 해시, 역할 |
| app | `documents`, `indexing_jobs` | 문서 ID, 제목, URL, 해시, 경로, 버전, 발행·효력일, 작업 ID, 상태, 오류, 시도 횟수 |
| app | `chat_sessions`, `chat_messages` | 소유자, 세션·메시지 ID, 시각, 역할, 본문, 모델, 지연, 모드, 추적 ID |
| app | `message_citations` | 메시지·문서·청크 ID, 페이지, 점수 |
| ai | `document_chunks`, `document_embeddings` | 문서·청크 ID, 내용, 시작·끝 페이지, 토큰 수, 모델 버전, 벡터 |
| ai | `retrieval_logs` | 요청·청크 ID, 순위, 점수, 지연 |
| ai | `agent_runs`, `tool_calls` | 요청·추적·호출 ID, 모델·그래프 버전, 단계, 도구명, 마스킹한 인자, 상태, 시간, 토큰, 오류 |
| ai | `evaluation_runs`, `evaluation_results` | 실행 ID, 실험 설정, 질문 ID, 지표, 결과 |

`request_id`로 요청과 검색 로그를, `trace_id`로 메시지와 Agent 실행·도구 호출을 연결한다. 실행 추적에서 개인정보와 모델 내부 사고 과정은 제외한다. 관리자용 조회는 Spring에서 권한을 확인한다.

## 금융 특화 Embedding Fine-tuning · W11–W12 · FR-09–10

학습은 Python 오프라인 작업으로 분리한다. 서비스는 학습이 끝난 인코더만 불러오며 기존 채팅 API와 생성용 LLM은 그대로 유지한다.

```mermaid
flowchart TD
    D[이용 조건을 확인한 금융 문서] --> T[질문과 관련·비관련 구절 구성]
    T --> S[평가 질문 제외 및 유사 질문 그룹 분할]
    S --> Train[학습 세트]
    S --> Val[검증 세트]
    B[기본 인코더] --> Fit[대조 학습]
    Train --> Fit
    Fit --> Select[체크포인트 선택]
    Val --> Select
    B --> Base[기본 모델 인덱스]
    Select --> Tuned[튜닝 모델 인덱스]
    Base --> Compare[설정 고정 후 Dense 검색 비교]
    Tuned --> Compare
```

### 학습과 모델 선택

1. 각 학습 레코드에 질문, 관련 구절, 비관련 구절, 원문 위치와 분할 그룹을 저장한다. 기존 평가 50문항과 그 변형은 제외한다.
2. PyTorch와 Sentence Transformers로 같은 인코더에 세 입력을 통과시킨다. 질문과 관련 구절의 유사도가 비관련 구절보다 높아지도록 대조 손실을 계산하고 역전파로 가중치를 갱신한다.
3. 검증 세트에서 기본 모델과 후보별 Recall@5·MRR을 비교한다. 선택한 체크포인트에 기본 모델 리비전, 데이터 버전, 시드, 손실 함수, 학습률, 배치 크기, 에폭과 검증 결과를 연결한다.

### 인덱스 분리와 복귀

- 동일한 활성 문서의 청크를 모델별로 다시 인코딩한다. `ai.document_embeddings`에서 청크 ID와 모델 버전을 함께 식별하고 버전별 검색 인덱스를 유지한다.
- 요청 시작 시 질문 인코더와 검색 인덱스를 같은 버전으로 고정한다. 버전 또는 벡터 차원이 다르면 검색을 중단하고 오류를 기록한다.
- W09 테스트 재사용 조건은 [요구사항](requirements.md)을 따른다. 검색기만 비교하도록 재정렬과 생성 단계를 제외하고 실험별 설정 및 결과를 별도 실행 ID로 저장한다.
- 실험 중 기존 인덱스를 보존한다. 전환 후 문제가 발생하면 인코더와 인덱스를 함께 기본 버전으로 되돌리고 기준 질문의 검색 결과를 대조한다.

## HTTP 인터페이스 초안

| 호출 방향 | 메서드와 경로 | 용도 |
| --- | --- | --- |
| Next.js → Spring | `POST /api/documents` | PDF 등록 |
| Next.js → Spring | `GET /api/documents/{id}` | 문서 상태 조회 |
| Next.js → Spring | `POST /api/documents/{id}/reindex` | 재인덱싱 |
| Next.js → Spring | `DELETE /api/documents/{id}` | 삭제 |
| Next.js → Spring | `POST /api/chat/sessions` | 세션 생성 |
| Next.js → Spring | `POST /api/chat/sessions/{id}/messages` | 질문 전송 |
| Next.js → Spring | `GET /api/chat/sessions/{id}/messages` | 대화 조회 |
| Spring → FastAPI | `POST /internal/v1/indexing/jobs` | 인덱싱 요청 |
| Spring → FastAPI | `GET /internal/v1/indexing/jobs/{id}` | 작업 상태 조회 |
| Spring → FastAPI | `POST /internal/v1/rag/query` | 고정 RAG 실행 |
| Spring → FastAPI | `POST /internal/v1/agent/query` | Agent 실행 |
| Spring → FastAPI | `GET /internal/v1/agent/traces/{id}` | 관리자용 실행 추적 |
| Spring → FastAPI | `POST /internal/v1/retrieve` | 검색 테스트 |
| Spring → FastAPI | `GET /health` | 상태 점검 |

메시지 요청은 질문과 `mode`를 전달한다. 응답에는 `request_id`, `trace_id`, `mode`, `answer`, `answer_status`, `citations`, `tool_summary`, `latency`를 포함한다. 각 인용은 실제 조회한 `document_id`, `chunk_id`, `page`로 연결한다.

## 근거 문서

[기본 아키텍처 및 요구사항](https://app.notion.com/p/435f5694734681dbbaf9fc960adec5ac) · [실험 및 평가 설계](https://app.notion.com/p/435f5694734681cb9234ec048b846150)
