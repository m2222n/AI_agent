# CLAUDE.local.md - AI_Agent 프로젝트 로컬 메모

## SKKU AIEX 부트캠프 (K_HIGHTECH PLATFORM) 학습 내용 메모
> MS Azure OpenAI 기반 RAG 서비스 구현과정 (2026.03.12-03.13, 16시간)
> 강사: 김영욱 (Hello AI 대표 / Microsoft RD / AI MVP)

### Day 1 (2026.03.12) - 기초/이론 + Streamlit 챗봇

**프로젝트에 적용할 내용:**

#### 1. Azure OpenAI 백엔드 지원 추가 (교안 p.52-53)
- 현재: OpenAI 직접 API만 지원
- 추가: Azure OpenAI endpoint 지원 (기업 환경 대응)
- Azure 연결 패턴:
  ```python
  openai.azure_endpoint = ENDPOINT
  openai.api_key = API_KEY
  openai.api_type = "azure"
  openai.api_version = "2024-12-01-preview"
  # model명은 Azure 배포명 사용 (예: "gpt-4.1-mini")
  ```
- config.py에 LLM_BACKEND 설정 추가 ("openai" | "azure")
- .env에 AZURE_ENDPOINT, AZURE_API_KEY 등 추가

#### 2. Structured Output / Function Calling (교안 p.62)
- JSON 스키마로 LLM 응답 형식 강제 → 파싱 안정성 + 할루시네이션 방어
- Pydantic/Zod로 실시간 검증
- 현재 프로젝트: LLM 응답을 텍스트로만 받음 → 구조화된 응답으로 전환 고려
- Phase 3 (LLM 응답 품질) 단계에서 적용

#### 3. 할루시네이션 방어 전략 3단계 (교안 p.41)
- RAG (검색 증강): 외부 데이터 참조 ← 이미 구현됨
- CoV (검증의 사슬, Chain of Verification): 자기 검증 ← Phase 3에서 추가
- Self-Consistency: 다수결 채택 ← 비용 대비 효과 검토 필요

#### 4. 프롬프트 엔지니어링 참고 (교안 p.34-42)
- 4대 구성요소: Role + Context + Task + Format ← 이미 prompts.py에 반영됨
- 부정 제약 (Negative Constraints): "~하지 마" 형태 제약 ← prompts.py 보강 시 참고
- 멀티 페르소나: 서로 다른 관점의 전문가 토론 시뮬레이션 ← ETF 비교 질문에 활용 가능
- Temperature 가이드: 0.0-0.2 (결정론적/코딩), 0.7-1.0 (창의성) ← 현재 0.3 적절

**이미 구현 완료된 내용 (스킵):**
- Streamlit 기본 + Chat Interface (p.67-80) → 이미 완성
- System Message + Temperature 활용 (p.56-57) → prompts.py에 반영됨
- dotenv 환경변수 관리 (p.54-55) → config.py에 반영됨
- 세션 상태 기반 채팅 기록 (p.78-80) → chat.py에 반영됨

### Day 2 (2026.03.13) - RAG 파이프라인 구축

**프로젝트에 적용할 내용:**

#### 5. Vector DB: FAISS → ChromaDB 마이그레이션 참고 코드 (교안 p.33, 38)
- 현재: FAISS 인메모리 → Phase 2에서 Chroma로 교체 예정
- 부트캠프 실습 코드 그대로 활용 가능:
  ```python
  from langchain_chroma import Chroma
  db = Chroma.from_documents(
      texts, embedding=embedding_model,
      persist_directory="./chroma_db"
  )
  # 재로드 시:
  db = Chroma(persist_directory="./chroma_db", embedding_function=embedding_model)
  ```
- persist_directory로 영속성 확보 → 현재 FAISS의 매번 재생성 문제 해결
- **주의:** 이전에 Chroma SQLite 버전 문제로 FAISS 전환한 이력 있음 → Streamlit Cloud 환경에서 재확인 필요

#### 6. Chunking 전략: RecursiveCharacterTextSplitter 기본값 (교안 p.28-29)
- Phase 2 Chunking 설계의 **시작점**으로 활용:
  ```python
  from langchain_text_splitters import RecursiveCharacterTextSplitter
  text_splitter = RecursiveCharacterTextSplitter(
      chunk_size=1000, chunk_overlap=100,
      length_function=tiktoken_len)
  texts = text_splitter.split_documents(pages)
  ```
- chunk_overlap=100: 문맥이 끊기지 않도록 앞뒤 내용 중첩
- tiktoken 기반 길이 측정 (cl100k_base) → 토큰 단위로 정확한 분할
- ETF 투자설명서 PDF 파싱 시 이 설정을 기본으로 시작, 이후 튜닝

#### 7. 임베딩 모델 선택 가이드 (교안 p.6, 31)
- 2026년 주요 모델 비교:
  - **OpenAI text-embedding-3-large** (3072차원): 대규모 검색 표준
  - **OpenAI text-embedding-3-small** (1536차원): 비용 효율적
  - **BGE-M3**: 한국어 포함 다국어 성능 우수 ← Phase 2 한국어 특화 실험 후보
  - **Jina Embeddings v4**: 이미지까지 이해하는 멀티모달
  - **Qwen3-Embedding**: 코딩/추론 능력 우수
- 현재 프로젝트: OpenAI 임베딩 사용 중 → Phase 2에서 BGE-M3와 비교 실험
- **코사인 유사도** 측정 함수 (교안 p.31):
  ```python
  from numpy import dot
  from numpy.linalg import norm
  def cos_sim(A, B):
      return dot(A, B) / (norm(A) * norm(B))
  ```

#### 8. RetrievalQA + MMR 검색 (교안 p.36, 39)
- 현재: 단순 similarity_search (중복 문서 반환 가능)
- 개선: **MMR (Maximal Marginal Relevance)** → 유사하면서도 다양한 문서 선택
  ```python
  qa = RetrievalQA.from_chain_type(
      llm=llm, chain_type='stuff',
      retriever=db.as_retriever(
          search_type='mmr',
          search_kwargs={'k': 3, 'fetch_k': 10}),
      return_source_documents=True)
  ```
- `fetch_k=10`개 후보에서 MMR로 `k=3`개 최종 선택 → 다양성 확보
- Phase 2의 retriever.py 개선 시 즉시 적용 가능

#### 9. Hybrid Search + Re-ranking 개념 (교안 p.9)
- **Chunk Overlap**: 문맥 끊김 방지 (이미 위 6번에서 적용)
- **Hybrid Search**: 키워드 검색(정확성) + 벡터 검색(의미) 결합
  - Phase 2 로드맵의 "BM25 + Dense Vector"와 동일 개념
- **Re-ranking (재정렬)**: 검색 결과 중 가장 적합한 순서로 다시 나열하여 LLM에 전달
  - Cross-encoder 기반 → Phase 2에서 적용 예정

#### 10. LangChain → LangGraph 전환 고려 (교안 p.12-19)
- 현재: LangChain 기반 선형 파이프라인 (질문→검색→응답)
- LangGraph 장점:
  - **순환 구조 (Cycles)**: 에이전트가 스스로 검토/재시도 가능
  - **상태 관리**: 단계별 정보 유실 방지
  - **Conditional Edge**: 조건부 분기 (예: 검색 결과 부족 시 재검색)
  - **Human-in-the-loop**: 민감한 작업 전 사용자 승인
  - **Checkpoints**: 서버 재시작 후에도 상태 복원
- LangChain은 '사슬'(선형), LangGraph는 '지도'(분기+순환)
- **적용 시점**: Phase 3 이후, 복잡한 워크플로우 필요 시 검토
  - 예: 질문 분류 → 검색 부족 시 재검색 → 검증 → 응답 의 순환 구조
  - ReAct 패턴 (Thought → Action → Observation → Final Answer)

#### 11. PDF 문서 로딩 파이프라인 (교안 p.26)
- Phase 1의 "ETF 투자설명서 PDF 파싱"에 직접 활용:
  ```python
  from langchain_community.document_loaders import PyPDFLoader
  loader = PyPDFLoader('path/to/etf_prospectus.pdf')
  pages = loader.load_and_split()
  ```
- PDF → 페이지별 Document 객체 → Chunking → 임베딩 → Vector DB 저장

**이미 구현 완료된 내용 (스킵):**
- AzureChatOpenAI 기본 invoke/temperature 설정 (p.23) → Day 1에서 이미 정리
- SystemMessage/HumanMessage 활용 (p.24) → prompts.py에 반영됨
- .env 환경 구성 (p.21) → config.py에 반영됨

---

## TODO: 부트캠프 내용 → 프로젝트 적용

### Phase 1에서 적용 (Day 2 - PDF/데이터)
- [x] PyPDFLoader로 ETF 투자설명서 PDF 로딩 파이프라인 구축 (→ #11) — `pdf_loader.py` 구현 완료
- [x] tiktoken 기반 토큰 카운트 함수 추가 (→ #6) — `_trim_history()` + PDF 청킹에 적용

### Phase 2에서 적용 (Day 2 - RAG 고도화, 핵심)
- [x] FAISS persist 구현 (→ #5) — `save_local/load_local` + 해시 기반 캐시 무효화 (ChromaDB 대신 FAISS 유지)
- [x] RecursiveCharacterTextSplitter 적용 (chunk_size=1000, overlap=100) (→ #6) — `pdf_loader.py`에 적용
- [ ] 임베딩 모델 비교 실험: OpenAI vs BGE-M3 (한국어 특화) (→ #7)
- [x] retriever.py에 MMR 검색 적용 (→ #8) — `HybridRetriever`에 Jaccard 기반 MMR 구현
- [x] Hybrid Search 구현 (BM25 + Dense Vector) (→ #9) — `FAISS + Kiwi BM25 + RRF` 구현
- [ ] Re-ranking 적용 (Cross-encoder / Cohere Rerank) (→ #9)

### Phase 3에서 적용 (Day 1+2 종합)
- [x] Structured Output 적용 - LLM 분류에 Pydantic 스키마 강제 (Day 1 → #2) — `classify_with_llm()` 적용
- [x] CoV (Chain of Verification) 할루시네이션 방어 (Day 1 → #3) — LangGraph verify 노드 추가 (compare/recommend/risk)
- [x] 부정 제약(Negative Constraints) prompts.py에 보강 (Day 1 → #4) — 수치 근거 필수, 허위 생성 금지 등 적용
- [x] LangGraph 전환 (Day 2 → #10) — `agent.py` 에이전트 그래프 + 도구 13개 + CoV 검증

### 검토 후 결정
- [ ] Self-Consistency (다수결) - 비용 대비 효과 검토 (Day 1) → 보류 (CoV로 대체)
- [ ] 멀티 페르소나 - ETF 비교 질문에 다관점 분석 적용 (Day 1) → 보류
- [x] LangGraph 본격 도입 — 완료 (에이전트 + CoV 검증 그래프)
- [ ] Azure OpenAI 백엔드 지원 - 현재 불필요, 기업 환경 대응 필요 시 재검토 (Day 1)

---

---

## Semiconductor AI 과정에서 추가 적용 내용 (2026.03.26-03.27)
> MS Azure 기반 Semiconductor AI Special 실무 과정 (SKKU AIEX CAMPUS)
> 소스코드: `/Users/m2222n/Work/Personal/Semiconductor_LLM/`

### Phase 1에서 적용 (외부 API 연동)
- [x] 실시간 ETF 데이터 API 호출 시 에러 핸들링 패턴 적용 (→ #14) — timeout/retry/rate limit 구현 완료

### Phase 3에서 적용 (핵심 - Function Calling + Multi-Tool Agent)
- [x] Function Calling으로 질문 분류 전환 (→ #12, #13) — LangGraph + 도구 13개 + Structured Output 분류
- [x] Multi-Tool Agent 구조 (→ #13) — RAG 검색 + yfinance + pykrx + DART + 기술적 지표 + 포트폴리오 + 예측 통합
- [x] 구조화 데이터 + 비구조화 데이터 통합 응답 (→ #13) — `_enrich_with_structured_data()` 구현

### 검토 후 결정
- [ ] Async 병렬 API 호출 (`asyncio.gather()`) - 복수 API 동시 호출로 응답 속도 개선 (→ #15)
- [x] Microsoft Agent Framework → LangGraph 채택 완료 (Azure 종속성 없음)

#### 12. Function Calling / Tool Use 패턴 (Semiconductor_LLM: 01, 04)
- OpenAI Function Calling의 2-call agent loop:
  1. 첫 번째 호출: LLM이 질문을 보고 어떤 도구를 쓸지 결정 (tool_choice="auto")
  2. 도구 실행 후 결과를 messages에 추가
  3. 두 번째 호출: 도구 결과를 바탕으로 최종 응답 생성
- JSON Schema로 도구 메타데이터 정의 → LLM이 파라미터 자동 추출
- 현재 classifier.py의 키워드 기반 5가지 분류보다 훨씬 유연
- **적용 시:** classifier.py를 대체하지 않고, tool 선택 레이어를 상위에 추가
- 참고 코드: `Semiconductor_LLM/01.openai_sample.py` (기본), `04.MAP_tools.py` (고급)

#### 13. Multi-Tool Agent 구조 (Semiconductor_LLM: 04)
- 하나의 에이전트에 여러 도구를 등록하고 LLM이 상황에 맞게 선택:
  ```python
  tools = [search_etf_documents, get_etf_price, search_holdings, calculate_metrics]
  ```
- ETF 챗봇에 적용할 도구 후보:
  - `search_etf_documents`: ChromaDB에서 투자설명서/운용보고서 검색 (RAG)
  - `get_etf_price`: 실시간 NAV/수익률/거래량 조회 (외부 API)
  - `compare_etfs`: ETF 비교 분석 + 표/차트 생성 (로컬 계산)
  - `search_holdings`: 보유종목/섹터 비중 조회 (외부 API)
- 현재 선형 파이프라인(질문→검색→응답)을 tool-based로 전환
- ChromaDB RAG를 도구 중 하나로 편입 (`@tool` 데코레이터 패턴)
- 참고 코드: `Semiconductor_LLM/04.MAP_tools.py` (ChromaDB + 외부 API + 도구 통합)

#### 14. 외부 API 에러 핸들링 패턴 (Semiconductor_LLM: 04)
- Phase 1 크롤링/API 호출 시 적용할 패턴:
  ```python
  try:
      response = requests.get(url, timeout=5)
      response.raise_for_status()
  except requests.exceptions.Timeout:
      return "서버 응답 시간 초과. 잠시 후 다시 시도해주세요."
  except requests.exceptions.RequestException as e:
      return f"API 오류: {str(e)}"
  ```
- timeout 설정 필수, raise_for_status()로 HTTP 에러 감지
- 참고 코드: `Semiconductor_LLM/04.MAP_tools.py` (get_weather, get_exchange_rate 함수)

#### 15. Async 병렬 API 호출 (Semiconductor_LLM: 05)
- `asyncio.gather()`로 복수 API를 동시에 호출:
  ```python
  price, holdings, performance = await asyncio.gather(
      get_etf_price(ticker),
      get_holdings(ticker),
      get_performance(ticker)
  )
  ```
- ETF 가격 + 보유종목 + 수익률을 동시에 가져와서 응답 속도 개선
- Streamlit과의 호환성 확인 필요 (Streamlit은 기본적으로 동기 실행)
- 참고 코드: `Semiconductor_LLM/05.IoTHub.py` (asyncio.gather 패턴)

---

## Phase 1-1 개발 기록 (2026-04-06)

### collector.py 주요 구현 사항

#### KRX 로그인 워크어라운드
- **원인:** KRX가 2026-02-27부터 로그인 필수 정책으로 변경 (pykrx#276)
- **해결:** `login_krx()` + `_patch_pykrx_session()` 구현 — pykrx 내부 HTTP를 로그인된 세션으로 교체
- **KRX 계정:** .env에 KRX_ID, KRX_PW 저장 (data.krx.co.kr 무료 회원가입)
- pykrx 공식 PR #282는 아직 미머지 → 자체 워크어라운드

#### 수집 전략 — 일괄 API 우선
- **시세/NAV/등락률:** `get_etf_ohlcv_by_ticker(date)`, `get_etf_price_change_by_ticker(date, date)` → 전종목 1초
- **괴리율/추적오차:** `get_etf_price_deviation()`, `get_etf_tracking_error()` → 개별 호출 필요 (1084개 × 1.5초)
- **보유종목:** `get_etf_portfolio_deposit_file(ticker, date)` → 개별 호출, 거래대금 상위 N개만

#### 발견한 pykrx 주의사항
- `get_etf_portfolio_deposit_file(ticker, date)`: **ticker가 첫 번째** 인자 (공식 문서 시그니처 확인)
  - 내부 krx 모듈은 `(date, ticker)` 순서 → 외부 API와 내부 API 순서가 다름!
- 비중(weight) 값이 float32로 반환 → `round()` 필수
- 채권 코드(10202G 등)는 `get_market_ticker_name()`으로 조회 불가 → 빈 문자열 처리

#### 수집 데이터 구조 (etf_data_YYYYMMDD.json)
```json
{
  "metadata": {"collection_date": "20260406", "total_etfs": 1084, "holdings_collected": 100},
  "etfs": [{
    "ticker": "069500", "name": "KODEX 200", "date": "20260406",
    "ohlcv": {"open": 80210, "high": 81200, "low": 80100, "close": 80800,
              "volume": 14703488, "trade_value": 1184866376189,
              "nav": 80647.71, "base_index": 798.32,
              "change": 735, "change_pct": 2.91},
    "deviation": -0.17, "tracking_error": 0.05,
    "holdings": [{"stock_ticker": "005930", "stock_name": "삼성전자",
                   "shares": 8140.0, "amount": 667480000, "weight": 31.77}]
  }]
}
```

#### 다음 작업 (Phase 1 남은 것)
1. ~~loader.py 리팩토링~~ → ✅ Phase 1-2에서 완료
2. ~~config.py 자동 연동~~ → ✅ Phase 1-2에서 완료
3. ~~수익률 계산~~ → ✅ Phase 1-1 수익률 수집 추가 완료
4. ~~주요 ETF 선별 기준~~ → ✅ ETF_SELECTION 필터링 구현 완료
5. KIS OpenAPI 연동 (실시간 시세)
6. 일배치 자동화 (cron 또는 GitHub Actions)

---

## Phase 1-2 개발 기록 (2026-04-07)

### loader.py 리팩토링 — 수집 데이터 우선 로드
- **`load_etf_data()`**: 수집 데이터(collected/) 우선 → 없으면 하드코딩(etf_data.json) fallback
- **`_normalize_collected()`**: 수집 JSON → 통일된 dict 구조로 정규화 (ohlcv 중첩 풀기)
- **`_create_doc_from_collected()`**: 수집 데이터용 LangChain Document 생성 (종가/NAV/등락률/보유종목 포함)
- **`_create_doc_from_hardcoded()`**: 기존 하드코딩용 Document 생성 (분리)
- **`create_documents()`**: 데이터 포맷 자동 감지 → 적절한 변환 함수 호출

### config.py 수정
- `COLLECTED_DIR = DATA_DIR / "collected"` 추가
- `get_latest_collected_path()`: collected 폴더에서 최신 JSON 자동 탐색 (glob + reverse sort)
- Python 3.9 호환: `Optional[Path]` 사용 (`Path | None` 문법 불가)

### retriever.py 수정
- metadata 접근 시 `doc.metadata.get("id") or doc.metadata.get("ticker", "")` — 수집 데이터는 id 필드 없음

### sidebar.py 수정
- ETF 목록: 수집 데이터일 때 거래대금 상위 20개만 표시 (전체 1084개 표시 불가)
- 수집 데이터 표시 필드: 종가, 등락률, 거래대금
- 하드코딩 데이터 표시 필드: 카테고리, 위험등급, 총보수

### 테스트 업데이트 (26개 전체 통과)
- `test_data_loader.py`: 9개 신규 (수집 로드, Document 변환, holdings 없는 경우, 필수 필드, fallback, 하드코딩 docs, metadata, config 경로, 빈 디렉토리)
- `conftest.py`: `etf_data` fixture에 `get_latest_collected_path` mock 추가 — 다른 테스트가 하드코딩 데이터로 동작하도록 보장

### Before/After 문서 작성
- `docs/before_after.md`: Phase 0 → Phase 1 변화 비교 (데이터 소스, 코드, Document 내용, 테스트)

---

## Phase 1-1 수익률 + ETF 선별 기록 (2026-04-07)

### collector.py — 수익률 수집 추가
- **`collect_bulk_returns(date)`**: `get_etf_price_change_by_ticker(fromdate, todate)` × 5기간
- 기간: 1일(1d), 1주(1w), 1개월(1m), 3개월(3m), 1년(1y)
- 전종목 일괄 조회 × 5회 = 약 8초 (매우 효율적)
- 수집 JSON에 `"returns": {"1d": 2.91, "1w": 5.12, ...}` 필드 추가
- `collect_all()` 수집 순서: 시세/NAV → 등락률 → **수익률** → 괴리율/추적오차 → 보유종목

### loader.py — 수익률 표시 + ETF 필터링
- Document에 "수익률: 1일: +2.91%, 1주: +5.12%, ..." 텍스트 추가
- `_filter_etfs()`: 거래대금 1억 미만, 종가 0원 제외
- 로드 시 자동 필터링 (수집 데이터에만 적용, 하드코딩에는 미적용)

### config.py — ETF 선별 기준
- `ETF_SELECTION`: `min_trade_value=100_000_000`, `exclude_zero_close=True`
- 전종목 1084개 → 유동성 있는 종목만 RAG 대상으로 필터링

### 테스트 (29개 전체 통과)
- 신규 3개: `test_collected_doc_has_returns`, `test_filter_excludes_zero_close`, `test_filter_excludes_low_trade_value`

### 다음 작업 (Phase 1 남은 것)
1. KIS OpenAPI 연동 (Phase 1-3)
2. ~~일배치 자동화 (Phase 1-4)~~ → ✅ 완료
3. 메타데이터(정적) vs 시세데이터(동적) 분리 설계

---

## Phase 1-4 일배치 자동화 기록 (2026-04-07)

### scripts/daily_collect.sh
- 수집 실행 + 날짜별 로그(`logs/collect_YYYYMMDD.log`) + 30일 자동 정리
- 실패 시 macOS 알림(`osascript display notification`)
- 수동 실행: `./scripts/daily_collect.sh [YYYYMMDD]`

### scripts/com.etfrag.daily-collect.plist
- macOS launchd 스케줄: 매일 18:00 (장마감 후)
- 등록: `ln -sf ... ~/Library/LaunchAgents/ && launchctl load ...`
- Mac 꺼져있으면 다음 부팅 시 실행

### 주의사항
- pykrx가 `/Users/m2222n/Work/.venv/`에만 설치되어 있음 — 스크립트에서 해당 Python 경로를 하드코딩
- ETF_RAG/.venv에는 pykrx 없음 (langchain, streamlit 등만 있음)
- 추후 requirements 통합 또는 별도 수집 전용 venv 검토 필요

---

## Phase 2-1 하이브리드 검색 구현 기록 (2026-04-07)

### retriever.py — FAISS + Kiwi BM25 하이브리드 검색
- **`HybridRetriever`** 클래스: FAISS(dense) + BM25(sparse)를 RRF로 결합
- **`tokenize_korean()`**: Kiwi 형태소 분석기로 NNG/NNP/VV/VA/SL 태그만 추출
  - "수익률" → "수익" + "률"로 분리됨 (Kiwi 특성, BM25에서는 문제없음)
- **RRF (Reciprocal Rank Fusion)**: `1/(k+rank+1)` 공식, k=60 (표준값)
  - dense_weight=0.7, sparse_weight=0.3 (config.py `HYBRID_SEARCH`에서 조정 가능)
- **하위 호환**: `retrieve_relevant_docs()`가 FAISS 직접 전달도 지원 (isinstance 분기)
- Kiwi는 싱글턴 패턴 (`_get_kiwi()`) — 초기화 비용 1회만

### vectorstore.py — 임베딩 모델 명시
- `get_embeddings()` 함수 추가: `OpenAIEmbeddings(model="text-embedding-3-small")`
- config.py에 `EMBEDDING_MODEL` 상수 추가

### config.py — 하이브리드 검색 설정
- `HYBRID_SEARCH`: dense_weight, sparse_weight, bm25_k, dense_k, final_k
- `EMBEDDING_MODEL = "text-embedding-3-small"`

### app.py / chat.py — 통합
- `init_vector_db()` → `init_retriever()` (HybridRetriever 반환)
- `process_question(question, client, vectorstore)` → `process_question(question, client, retriever)`

### requirements.txt 추가
- `kiwipiepy>=0.18.0`, `rank_bm25>=0.2.2`

### .venv 재생성
- 디렉토리 rename(2week_etf_chatbot→ETF_RAG) 이후 venv 인터프리터 경로 깨짐 → 재생성

### 테스트 (44개 전체 통과)
- 신규 15개 (`test_retriever.py`):
  - 토큰화 4개: 명사/영문/빈문자열/ETF질문
  - 하이브리드 6개: 초기화/결과반환/반도체쿼리/채권쿼리/final_k/점수양수
  - 통합 3개: HybridRetriever사용/FAISS fallback/threshold초과
  - doc_key 2개: ticker우선/id fallback

### MMR 추가 (2026-04-07)
- `HybridRetriever.search(use_mmr=True)` — RRF 후보 × 3 → MMR로 다양성 확보
- `_apply_mmr()`: Jaccard 유사도 기반, λ=0.7 (config.py `HYBRID_SEARCH["mmr_lambda"]`)
- `_jaccard_similarity()`: 토큰 집합 기반 문서 간 유사도

### PDF 문서 처리 파이프라인 (2026-04-07)
- `src/data/pdf_loader.py` — PyPDFLoader + RecursiveCharacterTextSplitter
- chunk_size=1000, chunk_overlap=100
- 파일명 규칙: `{ticker}_{name}_{doc_type}.pdf` → 메타데이터 자동 추출
- `create_documents(include_pdfs=True)` — ETF 메타 + PDF 통합
- PDF 디렉토리: `src/data/pdfs/` (파일 추가 시 자동 인식)

### 테스트 (51개 전체 통과)
- 신규 7개: MMR 3개 (다양성/RRF순서/Jaccard) + PDF 4개 (no_dir/empty_dir/메타추출/부분매칭)

### 다음 작업 (Phase 2 남은 것)
1. ETF 투자설명서 PDF 수집 및 적용
2. 보류: Pinecone 마이그레이션, Cohere Rerank, RAGAS 평가
3. 보류: KIS OpenAPI (Phase 1-3)

---

## 품질 안정화 스프린트 기록 (2026-04-07)

### Task 1: 프롬프트 모순 수정 (할루시네이션 방지)
- **문제:** `prompts.py`는 "문서 정보만 사용" ↔ `client.py`는 context=None일 때 "일반적인 ETF 지식으로 답변" → 모순
- **수정 (client.py):** no-context 분기를 "추측하지 마세요 + 데이터 없다고 솔직히 안내"로 변경
- **수정 (prompts.py):** base_constraints에 "검색 결과 없으면 절대 추측 금지", "구체적 수치는 문서 값만 사용" 추가

### Task 2: 검색 신뢰도 임계값 추가
- **문제:** 하이브리드 검색이 점수가 극히 낮아도 결과를 반환 → 무관한 ETF가 context에 포함
- **수정 (config.py):** `HYBRID_SEARCH["min_rrf_score"] = 0.002` 추가
- **수정 (retriever.py):** `retrieve_relevant_docs()`에서 RRF 최소 점수 필터링 → 미달 시 context=None

### Task 3: 토큰 관리 (tiktoken)
- **문제:** `chat_history[-10:]` 단순 슬라이스 → 긴 대화 시 context window 초과 가능
- **수정 (client.py):** `_trim_history(messages, max_tokens=6000)` 함수 추가
  - tiktoken으로 토큰 수 카운팅, 최신 메시지 우선 유지, 초과 시 오래된 메시지 제거
  - `_get_encoder()` 싱글턴, `_count_tokens()` 유틸

### Task 4: 검색 결과 캐싱
- **문제:** 동일 질문 재질문 시 FAISS+BM25 전부 재실행
- **수정 (chat.py):** `@st.cache_data(ttl=3600)` 적용한 `_cached_search()` 함수 추가
  - 1시간 TTL, LLM 호출은 대화 히스토리 의존이므로 캐싱하지 않음

### Task 5: requirements 정리
- `tiktoken>=0.5.0`, `langchain-text-splitters>=0.0.1`, `numpy>=1.24.0` 추가

### Task 6: 분류기 강화
- **문제:** ETF 브랜드가 KODEX/TIGER만 → ACE, ARIRANG, KBSTAR 등 누락
- **수정 (classifier.py):**
  - ETF 브랜드 18개로 확장 (ACE, ARIRANG, KBSTAR, HANARO, KOSEF, SOLS, PLUS 등)
  - 6자리 티커 패턴 매칭 (`\b\d{6}\b`)
  - 비교 키워드 확장 ("중에서", "어떤것", "셋 중", "뭐가 더", "이랑", "하고", "랑")
  - 정보 키워드 확장 ("수익률", "종가", "거래량", "보유종목")
  - 추천 키워드 확장 ("적합한", "알맞은", "찾아줘")
  - 위험 키워드 확장 ("하락", "폭락")
  - `_normalize()` 함수: 공백 정규화 + 소문자 변환

### 테스트 결과: 61개 전체 통과
- classifier 10개 + data_loader 12개 + prompts 7개 + retriever 22개 + PDF 관련 4개 = 총 55 + 6(기존 누락분) = 61개

---

## Phase 2 참고 메모

- **Azure AI Search를 Vector DB 대안으로 검토** (2026-03-23)
  - Chroma는 Streamlit Cloud에서 SQLite 버전 문제로 실패 이력 있음
  - Azure AI Search는 하이브리드 검색(BM25+벡터) + Semantic Ranker 내장 → Phase 2 목표를 코드 구현 없이 서비스로 해결 가능
  - 단, 개인 Azure 구독 필요 (부트캠프 실습 계정은 임시)

---

## 검색 정확도 개선 (2026-04-08)

### RAGAS 평가 첫 실행 + ETF 이름 매칭 도입
- **문제**: 하이브리드 검색(FAISS+BM25)만으로는 714개 ETF 중 정확한 문서를 못 찾음 (Hit Rate 45%)
  - "KODEX 200 수익률" 질문에 다른 ETF가 상위에 올라옴
  - 원인: ETF 문서가 구조적으로 유사하여 임베딩이 구분 못함
- **해결**: ETF 이름/티커 직접 매칭 (pre-filter)
  - `_name_index` / `_ticker_index`: 문서 이름→인덱스 매핑 (HybridRetriever 초기화 시 구축)
  - `_match_etf_by_name()`: 질문 텍스트에 실제 ETF 이름이 포함되어 있으면 직접 매칭
  - 긴 이름부터 greedy matching (예: "KODEX 200선물인버스2X" > "KODEX 200")
  - 매칭 결과를 하이브리드 검색보다 우선 배치 (score=1.0)
- **결과**: Hit Rate 45% → **75%** (+30%p), simple 유형 30% → **80%**
- **남은 한계**: 브랜드명 없는 질문 ("반도체 ETF", "나스닥이랑 반도체") → 하이브리드 검색 의존
  - LangGraph 에이전트의 재검색 로직으로 추가 개선 예정

### 평가 결과 파일
- `eval/results/eval_20260408_101035.json` — 개선 전 (Hit Rate 45%)
- `eval/results/eval_20260408_101709.json` — 개선 후 (Hit Rate 75%)

---

## Phase 3-1 LangGraph 에이전트 전환 (2026-04-08)

### 아키텍처 변경
- 기존: `classifier.py`(키워드) → `retriever.py`(검색) → `client.py`(OpenAI 직접 호출) → 스트리밍 응답
- 신규: `agent.py`(LangGraph 그래프) → LLM이 도구 자동 선택 → 검색 → 최종 답변

### 신규 파일
- **`src/llm/agent.py`** — LangGraph 에이전트 코어
  - `AgentState`: messages + question_type + tool_call_count
  - `classify_with_llm()`: LLM 기반 질문 분류 (키워드 classifier fallback)
  - `call_model()` / `call_tools()`: 그래프 노드
  - `should_call_tools()`: 조건부 엣지 (tool_calls 있으면 도구 실행, 최대 2회)
  - `build_graph()`: StateGraph 컴파일
  - `run_agent()`: 비스트리밍 실행
  - `stream_agent()`: 스트리밍 실행 (stream_mode="updates")
- **`src/llm/tools.py`** — Function Calling 도구 3개
  - `search_etf(query)`: 하이브리드 검색 (retrieve_relevant_docs 호출)
  - `compare_etfs(etf_name_1, etf_name_2)`: 두 ETF 개별 검색 비교
  - `get_etf_list(category)`: 카테고리별 ETF 목록 (k=5)
  - `set_retriever()`: 앱 초기화 시 retriever 주입 (모듈 레벨 글로벌)
- **`tests/test_agent.py`** — 에이전트 테스트 11개
  - 도구 5개: search 결과/빈결과, compare, list 결과/빈결과
  - 라우팅 3개: tool_calls 있을때/없을때/횟수초과
  - 모델 라우팅 1개: COMPLEX_TYPES 정의 확인
  - 그래프 1개: build_graph 컴파일

### 모델 라우팅
- **단순 질문** (simple, general) → `GPT-4o-mini` (비용 절감)
- **복잡 질문** (compare, recommend, risk) → `GPT-4o`
- `_get_model()`: 캐싱된 ChatOpenAI 인스턴스 반환

### 수정된 기존 파일
- **`app.py`**: `create_client()` 제거, `set_retriever()` 호출 추가, `process_question(question)` 시그니처 변경
- **`src/ui/chat.py`**: 전면 리팩토링 — `stream_agent()` 사용, 기존 `_cached_search()` + `call_llm_streaming()` 제거
  - 이벤트 기반 UI 업데이트: question_type → tool_call → token → done
  - 모델명 표시 추가
- **`requirements.txt`**: `langgraph>=0.6.0` 추가

### 기존 코드 유지 (하위 호환)
- `classifier.py`: LLM 분류 실패 시 fallback으로 사용
- `client.py`: 삭제하지 않음 (import 의존성 + API 키 조회 함수 여전히 사용)
- `retriever.py`: 변경 없음 — tools.py에서 `retrieve_relevant_docs()` 호출

### 테스트: 68개 전체 통과
- 기존 57개 + 신규 11개 (test_agent.py)

---

## 토큰 단위 스트리밍 구현 (2026-04-08)

### 문제
- `stream_agent()`가 `stream_mode="updates"`를 사용 → 노드 완료 후 전체 답변을 한꺼번에 반환
- Streamlit UI에서 타이핑 효과 없이 답변이 한 번에 나타남

### 해결
- `stream_mode=["messages", "updates"]` 듀얼 모드로 전환
  - `messages` 모드: `AIMessageChunk` 토큰을 개별적으로 yield → 타이핑 효과
  - `updates` 모드: 도구 호출/결과 이벤트 감지 (tool_call, tool_result)
- 이벤트 포맷: `(mode, data)` 튜플로 반환됨
  - `("messages", (AIMessageChunk, metadata))` — 토큰
  - `("updates", {"node_name": {...}})` — 노드 상태
- `tool_call_chunks`가 있는 AIMessageChunk는 건너뜀 (도구 호출은 updates에서 처리)
- `AIMessageChunk.content`를 누적하여 `{"event": "token", "data": 누적텍스트}` yield

### 수정 파일
- **`agent.py`**: `stream_agent()` 전면 수정, `AIMessageChunk` import 추가
- **`test_agent.py`**: 스트리밍 테스트 5개 추가
  - 토큰 누적, 도구 호출/결과, 모델 라우팅, tool_call_chunks 필터링

### chat.py 변경 불필요
- 기존 `{"event": "token", "data": full_response}` 인터페이스 유지 → UI 코드 수정 없음

### 테스트: 73개 전체 통과
- 기존 68개 + 스트리밍 5개

### RAGAS 재평가 결과 (에이전트 전환 후)
- **결론: 검색 품질 변화 없음** — Hit Rate 88%, Precision 0.567, Recall 0.880
- 에이전트 전환 전(eval_20260408_102500) vs 후(eval_20260408_112127): 완전 동일
- 이유: retriever 코드 변경 없음 — 에이전트는 도구 선택 레이어만 추가, 검색 로직은 동일
- 유형별: simple 90.5%, compare 87.5%, recommend 90.9%, risk 80%, general 80%
- 실패 6건: 모호한 질문(Q21), 보유종목 매칭(Q29, Q48), 범위 외(Q44, Q45), 개념(Q35)

---

## LangSmith 비용 모니터링 연동 (2026-04-08)

### 구현 방식
- LangChain/LangGraph는 환경변수만 설정하면 **자동 트레이싱** (코드 변경 최소화)
- `langsmith` 패키지 이미 설치됨 (`plugins: langsmith-0.4.37`)
- 무료 tier: 5,000 traces/월

### 수정 파일
- **`.env.example`**: `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT` 추가
- **`config.py`**: `is_langsmith_enabled()` 함수 추가 (환경변수 검증)
- **`app.py`**: `from config import is_langsmith_enabled` import 추가
- **`src/ui/sidebar.py`**: LangSmith 활성화 시 사이드바에 상태 표시
- **`tests/test_config.py`**: 4개 테스트 (활성/비활성 조건)

### 사용법
1. https://smith.langchain.com 가입 (GitHub 로그인)
2. API Key 발급 → `.env`에 설정:
   ```
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_API_KEY=lsv2_pt_xxxxx
   LANGCHAIN_PROJECT=etf-rag-chatbot
   ```
3. 앱 실행 시 자동으로 모든 LLM 호출/도구 실행이 트레이싱됨
4. LangSmith 대시보드에서 비용/레이턴시/에러율 확인

### Streamlit Cloud 배포
- Streamlit Cloud: Settings → Secrets에 동일 환경변수 추가
- 미설정 시 트레이싱 비활성화 (앱 동작에 영향 없음)

### 테스트: 77개 전체 통과
- 기존 73개 + config 4개

### 다음 작업
- ~~데이터 저장소 설계 (SQLite 전환, 과거 3년 보존)~~ → ✅ 완료
- 주식 데이터 수집기 추가

---

## SQLite 데이터 저장소 구현 (2026-04-08)

### 신규 파일
- **`src/data/database.py`** — SQLite CRUD 모듈
  - 5 테이블: instruments, daily_prices, returns, holdings, collection_log
  - WAL 모드 (Streamlit 읽기 + 수집 쓰기 동시 가능)
  - Composite PK (ticker, date) → INSERT OR REPLACE로 자연 upsert
  - `init_db()`, `upsert_daily_data()`, `get_latest_data()`, `get_historical_prices()`
  - `search_instruments()`, `prune_old_data(days=1095)`, `import_json_file()`, `get_db_stats()`
  - holdings.amount 오버플로 방어: pykrx가 uint64 값(~1.8×10^19) 반환 → `abs(amount) > 2^63-1` 시 None
- **`scripts/migrate_json_to_db.py`** — JSON → SQLite 일회성 마이그레이션
  - collected/*.json 전체 import → 1088 instruments, 1098 daily_prices, 5203 returns, 1600 holdings
- **`tests/test_database.py`** — 22개 테스트
  - init 2개, write 8개 (upsert/replace/empty), read 7개 (latest/historical/search), maintenance 3개, import 1개, stats 1개

### 수정된 기존 파일
- **`loader.py`**: 3-tier 우선순위 — SQLite DB → collected/ JSON → 하드코딩 fallback
- **`collector.py`**: 듀얼 라이트 — JSON 저장 후 SQLite에도 upsert (실패해도 JSON은 정상)
- **`config.py`**: `DB_PATH = DATA_DIR / "etf_rag.db"` 추가
- **`.gitignore`**: `*.db`, `*.db-wal`, `*.db-shm` 패턴 추가
- **`tests/conftest.py`**: `etf_data` fixture에 `DB_PATH` mock 추가
- **`tests/test_data_loader.py`**: 전체 12개 테스트에 `DB_PATH` mock 추가

### 테스트: 99개 전체 통과
- 기존 77개 + database 22개

### 다음 작업
- 주식 데이터 수집기 추가 (pykrx stock API)

---

## 주식 데이터 확장 (2026-04-08)

### 신규 파일
- **`src/data/stock_collector.py`** — pykrx 기반 주식 일배치 수집
  - KOSPI + KOSDAQ 전종목 (market="ALL" → 두 시장 반복)
  - 4-step 수집: OHLCV → 시가총액/발행주식수 → 펀더멘털(PER/PBR/EPS/BPS/DIV/DPS) → 수익률
  - 듀얼 라이트: `stock_data_YYYYMMDD.json` + SQLite `upsert_stock_data()`
  - CLI: `python -m src.data.stock_collector [--date YYYYMMDD] [--market KOSPI|KOSDAQ|ALL] [--max N] [--test]`
  - `collect_bulk_ohlcv()`, `collect_bulk_market_cap()`, `collect_bulk_fundamental()`, `collect_bulk_returns()`
- **`tests/test_stock_collector.py`** — 22개 테스트
  - DB write 8개, DB read 6개, ETF/stock 분리 1개, stats 1개, collector mock 3개, validation 2개, save 1개

### 수정된 기존 파일
- **`src/data/database.py`**:
  - `stock_fundamentals` 테이블 추가 (ticker, date, market_cap, shares_outstanding, bps, per, pbr, eps, div, dps)
  - `upsert_stock_data(conn, data)` — instruments(type='stock') + daily_prices + returns + stock_fundamentals + collection_log
  - `get_latest_stock_data(conn, date)` — stock + fundamentals JOIN, instruments.type='stock' 필터
  - `prune_old_data()` / `get_db_stats()` — stock_fundamentals 포함
- **`src/data/loader.py`**:
  - `load_stock_data()` — SQLite DB에서만 로드 (fallback 없음)
  - `_filter_stocks()` — ETF와 동일 기준 (거래대금 1억+, 종가 0 제외)
  - `create_stock_documents()` / `_create_doc_from_stock()` — 주식 Document 변환 (PER/PBR/EPS/시가총액/배당)
  - `_format_market_cap()` — 조원/억원 단위 변환
  - ETF/주식 모두 `asset_type` 메타데이터 추가 ("etf" / "stock")
- **`src/llm/tools.py`**:
  - `search_stock(query)` 도구 추가 — 주식 검색용 Function Calling 도구
  - `set_retriever()` — stock_retriever 파라미터 추가
  - `ALL_TOOLS` 4개 (search_etf, compare_etfs, get_etf_list, search_stock)
- **`src/llm/prompts.py`**: 역할을 "투자 전문 어드바이저" (ETF+주식)로 확장
- **`scripts/daily_collect.sh`**: ETF + 주식 순차 수집, 개별 성공/실패 추적, stock_data_*.json 정리 추가
- **`tests/test_data_loader.py`**: 7개 주식 테스트 추가 (19개 total)
- **`tests/test_agent.py`**: ALL_TOOLS 4개 assertion 업데이트
- **`tests/test_prompts.py`**: "투자 전문 어드바이저" assertion 업데이트

### 테스트: 128개 전체 통과

### 평가 데이터셋 확장 (2026-04-08)
- **eval_dataset.json**: 50개 → 65개 (주식 13개 + 혼합 2개 추가)
  - 주식 simple 7개 (삼성전자, SK하이닉스, 현대차, 현대건설, KB금융, 한화에어로스페이스)
  - 주식 compare 2개 (삼성전자 vs SK하이닉스, 현대차 vs 삼성SDI)
  - 주식 recommend 2개 (거래대금, 배당수익률)
  - 주식 general 1개 (PBR 개념)
  - 혼합 2개 (삼성전자 ETF 편입, 반도체 관련 주식+ETF)
  - `asset_type` 필드 추가 ("etf" / "stock" / "mixed")
- **run_eval.py**: ETF + 주식 듀얼 retriever 초기화, asset_type별 적절한 retriever 선택
- **stock_collector.py**: `--max` 옵션이 거래대금 상위 기준으로 정렬 후 자르도록 수정

### 평가 결과 (주식 확장 후)
- 전체 Hit Rate: **90.8%** (59/65)
- ETF: 88.0% (44/50) — 기존과 동일
- 주식: **100%** (13/13) — 이름 매칭 완벽 동작
- 혼합: **100%** (2/2)
- 유형별: simple 93.3%, compare 90.0%, recommend 92.9%, risk 80.0%, general 83.3%
- 결과 파일: `eval/results/eval_20260408_122613.json`

### 다음 작업
1. UI 확장 (사이드바 ETF/주식 탭 분리)
2. Phase 4: UI/UX 개편

---

## Phase 4-1 README 리라이트 + 비교 차트 구현 (2026-04-08)

### README.md 전면 리라이트
- 기존 "2주차 프로토타입" 수준 → 포트폴리오/면접용 완전 새 작성
- Mermaid 아키텍처 플로차트 추가
- ChatGPT 대비 차별점 비교 테이블
- RAGAS 평가 결과 (Hit Rate 90.8%), 비용 분석 ($5~17/월)RAG
- 프로젝트 구조, 기술 스택, 설치/실행 안내 포함

### 개인 GitHub 프로필 (m2222n/m2222n) 업데이트
- AI_agent 섹션: 제목/통계/기술 상세/Demo URL 업데이트
- Streamlit Cloud URL 변경 반영 (구 URL → 신 URL)

### 비교 차트 자동 생성 (structured_data 파이프라인)
- **`src/llm/tools.py`**:
  - 구조화 데이터 인덱스 (`_etf_data_index`, `_stock_data_index`) — `_build_data_index()`로 구축
  - `_find_structured_data(name_or_ticker)`: 정확 매칭 → 부분 매칭
  - `_extract_comparison_fields(data)`: ETF(nav, deviation, holdings) / 주식(per, pbr, market_cap) 분기
  - `compare_etfs`: 구조화 JSON 반환 (`{"__type__": "comparison_table", "items": [...]}`) + 텍스트 fallback
  - `set_retriever(etf_data=, stock_data=)`: `if etf_data is not None:` 조건으로 인덱스 클리어 가능
- **`src/llm/agent.py`**: `structured_data` 이벤트 yield (`'"__type__"' in msg.content`)
- **`src/ui/charts.py`** (신규):
  - `try_parse_comparison()`: comparison_table JSON 추출
  - `render_comparison()`: 마크다운 테이블 + `st.bar_chart` 수익률 비교
  - ETF 전용 행 (NAV, 괴리율) / 주식 전용 행 (PER, PBR, 시가총액, 배당) 자동 분기
- **`src/ui/chat.py`**: `structured_data` 이벤트 캡처, `comparison_data` 히스토리 저장, `chart_placeholder` 렌더링
- **`app.py`**: `set_retriever(etf_data=etf_data, stock_data=stock_data)` 호출

### 테스트: 148개 전체 통과
- 신규 20개: test_agent.py 8개 (구조화 데이터 조회/필드추출/비교/스트리밍) + test_charts.py 12개 (파싱/포맷)
- 주요 수정: `set_retriever(etf_data=[], stock_data=[])` + `if etf_data is not None:` 조건으로 테스트 격리 문제 해결

### 다음 작업
1. ~~UI/UX 전면 개편~~ → ✅ Phase 4-2에서 완료
2. ~~에러 핸들링 완성~~ → ✅ Phase 4-2에서 완료
3. ~~사용자 피드백 루프~~ → ✅ Phase 4-2에서 완료

---

## Phase 4-2 UI/UX + 에러 핸들링 + 피드백 + 통합 응답 (2026-04-08)

### 에러 핸들링 완성
- **`src/llm/agent.py`**:
  - `_make_error_message(e)`: 예외 유형별 사용자 친화적 한국어 메시지 (Rate Limit/Timeout/Connection/Auth/Generic)
  - `call_model()`: LLM 호출 실패 시 try-except → 에러 AIMessage 반환
  - `call_tools()`: 도구 실행 실패 시 try-except → 에러 ToolMessage 반환
  - `stream_agent()`: 전체 스트리밍 try-except → `error` 이벤트 yield
- **`src/ui/chat.py`**:
  - `_get_user_error_message(e)`: UI용 에러 분류 (agent.py와 동일 패턴)
  - `error` 이벤트 핸들링 (st.warning)
  - Exception 시 `return` 대신 에러 메시지를 응답으로 표시
  - `last_question` 세션 저장 누락 수정
- **`app.py`**:
  - `load_stock_data()`: try-except로 주식 로드 실패 시 빈 리스트 반환 (ETF만 동작)
  - `init_retriever()`: try-except + 에러 상세 표시 + st.stop()
- **`src/utils/logging.py`**: `log_interaction()`, `log_feedback()`에 OSError try-except 추가

### 사용자 피드백 루프 개선
- **`src/ui/components.py`**:
  - 부정 피드백 시 사유 선택 (radio: 4가지 사유 + 기타 텍스트 입력)
  - 피드백 중복 방지 (`feedback_submitted` 세션 상태)
  - `st.toast`로 피드백 확인 (기존 st.success 대체)
  - 초기화 시 피드백 상태도 리셋
- **`src/utils/logging.py`**: `get_feedback_stats()` 함수 추가
  - 긍정/부정 카운트, 만족도%, 부정 사유별 집계
- **`src/ui/sidebar.py`**: 성능 모니터링에 만족도 메트릭 추가

### UI/UX 전면 개편
- **`src/ui/styles.py`** (신규): 커스텀 CSS
  - 채팅 메시지 배경색 (사용자: 파란 계열, 어시스턴트: 회색 계열)
  - 둥근 모서리, hover 애니메이션, 메트릭 카드 스타일
  - 비교 테이블 헤더 강조, 일관된 border-radius
  - 모바일 반응형 (`@media max-width: 768px`)
  - max-width: 900px로 가독성 개선
- **`src/ui/sidebar.py`** 개편:
  - 데이터 현황 메트릭 (ETF/주식 종목수 + 기준일)
  - 등락률 색상 표시 (🔴 상승 / 🔵 하락 / ⚪ 보합)
  - 거래대금 읽기 쉬운 포맷 (조/억/만 단위)
  - 2컬럼 레이아웃 (종가 + 거래대금)
  - 서비스 안내 텍스트 정리

### 구조화+비구조화 통합 응답
- **`src/llm/tools.py`**: `_enrich_with_structured_data(sources, index)` 함수 추가
  - 텍스트 검색 결과(RAG)에 구조화 데이터(실시간 가격/수익률) 자동 보강
  - `search_etf`: ETF 인덱스에서 종가/NAV/수익률 보강
  - `search_stock`: 주식 인덱스에서 종가/PER/수익률 보강
  - LLM이 정확한 수치를 참조할 수 있도록 `[실시간 데이터 요약]` 섹션 추가

### 테스트: 168개 전체 통과
- 신규 20개:
  - test_agent.py +10개: 에러 메시지 5개, call_model/call_tools 예외 2개, 스트리밍 에러 1개, 구조화 보강 1개, 도구 예외 1개
  - test_ui_features.py 12개 (신규): 에러 메시지 5개, 피드백 통계 4개, CSS 2개, 피드백 사유 1개

### 다음 작업
1. ~~Phase 4-3: 실시간 시세~~ → ✅ yfinance로 완료
2. Phase 4-4: Multi-Agent, Pinecone, 한국어 임베딩

---

## Phase 4-3 yfinance 장중 시세 연동 (2026-04-08)

### 설계 배경
- KIS OpenAPI는 증권 계좌 개설 필요 (수일 소요) → 개인 포트폴리오 프로젝트에 과도
- yfinance: 계좌 불필요, pip install만으로 즉시 사용, 한국 종목 지원 (.KS/.KQ)
- 듀얼 소스 전략: pykrx(메인, 장마감 후 확정) + yfinance(보조, 장중 15분 지연)

### 신규 파일
- **`src/data/realtime.py`** — yfinance 장중 시세 조회 모듈
  - `is_market_open(now)`: KST 기준 평일 09:00~15:30 판단
  - `krx_to_yfinance(ticker, asset_type)`: 6자리 KRX 코드 → `.KS`/`.KQ` 변환
    - ETF는 항상 `.KS` (KOSPI), 주식은 `.KS` 시도 후 `.KQ` fallback
    - 결과 캐시 (`_market_suffix_cache`) — 티커당 1회만 resolution
  - `get_realtime_price(ticker, asset_type, cache_ttl)`: 현재가 조회
    - 장 외 시간 → None 반환
    - 5분 인메모리 캐시 (yfinance rate limit 방어)
    - `yf.Ticker.fast_info` 사용 (최소 API 호출)
    - 반환: price, prev_close, change, change_pct, volume, timestamp, source
  - `clear_cache()`: 양쪽 캐시 초기화
- **`tests/test_realtime.py`** — 22개 테스트
  - 장 운영 시간 7개 (장중/장전/장후/주말/경계값)
  - 티커 변환 4개 (ETF/KOSPI/KOSDAQ/캐시)
  - 실시간 조회 6개 (성공/장외/캐시히트/캐시만료/에러/no_last_price)
  - 캐시 초기화 1개
  - 도구 통합 4개 (ALL_TOOLS 카운트/not_found/fallback/realtime_data)

### 수정된 기존 파일
- **`src/llm/tools.py`**:
  - `get_realtime_price(name_or_ticker)` 도구 추가 (5번째 LangGraph 도구)
  - 장중: yfinance 실시간 데이터 반환 (현재가, 전일대비, 거래량)
  - 장 외/실패: pykrx 구조화 데이터 fallback (종가, 수익률, NAV/PER)
  - `ALL_TOOLS` 5개로 확장
- **`src/llm/prompts.py`**: 실시간 가격 도구 사용 안내 추가
- **`config.py`**: `REALTIME_PRICE` 설정 (cache_ttl, market_open/close, enabled)
- **`requirements.txt`**: `yfinance>=0.2.0` 추가
- **`tests/test_agent.py`**: ALL_TOOLS 5개 assertion 업데이트

### 테스트: 190개 전체 통과
- 기존 168개 + 신규 22개 (test_realtime.py)

### 다음 작업
1. ~~섹터 분석~~ → ✅ 완료
2. Phase 4-4: Multi-Agent, Pinecone, 한국어 임베딩
3. KIS OpenAPI는 계좌 개설 후 추후 추가

---

## Phase 4-3 섹터 분석 도구 (2026-04-08)

### 설계
- ETF 보유종목 데이터를 역활용: 종목→ETF 역인덱스로 cross-reference
- "삼성전자 담고 있는 ETF", "반도체 관련 ETF 보유종목" 등의 질문에 답변 가능
- 기존 구조화 데이터 인덱스 위에 역인덱스만 추가 → 최소 변경

### 구현
- **`src/llm/tools.py`**:
  - `_holdings_reverse_index`: {stock_ticker → [{etf_name, etf_ticker, weight}]} 역인덱스
  - `_build_holdings_reverse_index(etf_data)`: ETF 보유종목 → 종목별 편입 ETF 목록 구축
    - 종목 티커 + 종목명(소문자) 양쪽으로 조회 가능
  - `set_retriever()`: ETF 데이터 주입 시 역인덱스도 함께 구축
  - `analyze_sector(query)` 도구 추가 (6번째 LangGraph 도구):
    1. 정확 매칭: 티커/종목명으로 해당 종목을 보유한 ETF 목록 (비중 높은 순)
    2. 부분 매칭: 키워드로 관련 종목 검색 후 편입 ETF 목록
    3. 통계: 평균 비중, 최대 비중 ETF 표시
  - `ALL_TOOLS` 6개로 확장
- **`src/llm/prompts.py`**: 섹터 분석 도구 사용 안내 추가

### 테스트: 204개 전체 통과
- 신규 14개 (test_sector.py):
  - 역인덱스 4개 (기본/종목명/빈데이터/비중값)
  - 도구 8개 (정확매칭/종목명/정렬/SK하이닉스/현대차/없는종목/부분매칭/통계)
  - 엣지케이스 1개 (보유종목 없을 때)
  - ALL_TOOLS 1개 (6개 확인)

---

## RAGAS Full 평가 + 프롬프트 개선 (2026-04-08)

### 평가 파이프라인 리라이트
- **`eval/run_eval.py`**: 직접 OpenAI → `run_agent()` 에이전트 기반
- RAGAS 0.4.3: `SingleTurnSample` → `EvaluationDataset` → `evaluate()`
- `LangchainLLMWrapper`/`LangchainEmbeddingsWrapper` (RAGAS 네이티브 embed_query 버그 회피)
- `--sample N` CLI 옵션, `_json_safe()` numpy 직렬화

### 프롬프트 개선 3가지
1. **면책 + 데이터 기반 의견** (`prompts.py`): risk/recommend에 적극적 의견 제시 + 면책 footer
2. **데이터 없는 항목 출력 방지**: simple/compare에서 수수료/위험등급/배당정책 삭제
3. **보유종목 enrichment** (`tools.py`): `_enrich_with_structured_data()`에 holdings 상위 10개

### 평가 결과 비교 (4차까지)
| 지표 | Baseline | 2차 | 3차 | 4차(최종) |
|------|----------|-----|-----|-----------|
| Faithfulness | 0.500 | 0.521 | 0.529 | **0.549** |
| F (RAG only) | - | - | - | **0.578** |
| Answer Relevancy | 0.423 | 0.301 | 0.341 | **0.340** |
| Context Recall | 0.336 | 0.400 | 0.492 | **0.469** |

### 3차: RAGAS context에 구조화 데이터 포함
- `run_eval.py`: `_enrich_with_structured_data()` 결과를 RAGAS context에 포함
- 에이전트가 LLM에 전달하는 것과 동일한 context로 평가 → CR 대폭 개선

### 4차: recommend/risk 데이터 근거 강화
- `prompts.py` recommend: "#중요" 섹션 추가 — 추천 이유를 반드시 검색 데이터 수치로만 설명
- `prompts.py` risk: "#중요" 섹션 추가 — 위험 분석에 실제 수익률/등락률 인용 강제
- `run_eval.py`: `faithfulness_rag_only` 지표 추가 (general 제외)

### Faithfulness 유형별 분석 (4차)
- simple: 0.720 / compare: 0.698 / risk: 0.441 / recommend: 0.251 / general: 0.014
- general (F=0.014): 구조적 한계 — LLM 지식 질문이므로 F 측정 부적합 → rag_only로 분리
- recommend (F=0.251): 추천 논리가 context 외 지식 사용 → 데이터 근거 강제했으나 완전 해결 불가

### AR 하락 원인
- 면책 문구 + 한국어 역질문 생성 실패 (AR=0이 30/65개)
- 추가 최적화 ROI 낮음

### 결과 파일
- `eval_20260408_162135.json` (baseline), `eval_20260408_163838.json` (2차)
- `eval_20260408_173420.json` (3차), `eval_20260408_175504.json` (4차)

### 상세 RAGAS 기록
- 메모리 파일 참조: `memory/project_ai_agent_ragas.md`

---

## 주식 도구 확장 + 3년 백필 (2026-04-08)

### 3년 과거 데이터 백필 완료
- **`scripts/backfill_historical.py`** — 728 영업일 (2023-04-10 ~ 2026-04-08)
  - ETF: 608,525 레코드, Stock: 2,057,558 레코드 → SQLite DB
  - `--resume` 모드: 이미 수집된 날짜 스킵 (안전 재시작)
  - ETF: 티커 목록 + OHLCV + 등락률 (보유종목/괴리율은 개별 API라 제외)
  - Stock: OHLCV + 시가총액 + 펀더멘털 (PER/PBR/EPS/BPS/DIV/DPS)

### 주식 도구 확장 (6개 → 8개)
- **`compare_stocks(stock_name_1, stock_name_2)`**: 주식 비교 분석
  - 구조화 JSON (`comparison_table`, `asset_type: "stock"`) → charts.py 자동 렌더링 (PER/PBR/시가총액/배당)
  - 구조화 데이터 없으면 RAG 텍스트 fallback
- **`get_stock_list(category)`**: 키워드 기반 주식 목록 (반도체, 자동차, 바이오 등)
  - `_stock_retriever` or `_retriever` → `retrieve_relevant_docs(k=5)` + `_enrich_with_structured_data()`
- **`prompts.py`**: 주식 비교/목록 도구 + 밸류에이션 분석 안내 추가

### 테스트: 206개 전체 통과
- charts 주식 비교 테스트 2개 추가
- 3개 파일 ALL_TOOLS assertion 6→8 업데이트 (test_agent, test_sector, test_realtime)

### 평가 데이터셋: 75개 (ETF 50 + 주식 22 + 혼합 3)
- 주식 10개 추가: compare 2 (NAVER/카카오, LG에너지솔루션/삼성SDI), recommend 4 (자동차/바이오/은행/시가총액), simple 2 (기아 PER, POSCO홀딩스), mixed 1 (삼성전자 vs KODEX 반도체)

---

## Streamlit Cloud 배포 데이터 (2026-04-09)

### 문제
- Streamlit Cloud에 SQLite DB/collected/ 없음 → 하드코딩 8개 ETF 샘플만 로드
- ETF 검색, 비교, 현재가 조회 모두 실패 (시세 데이터 없음)
- 주식 기능 전체 불가 (fallback 데이터 없음)

### 해결: deploy/ 배포용 데이터 폴더
- `src/data/deploy/etf_data.json` (922K) + `stock_data.json` (134K)
- loader.py 4-tier fallback: DB → collected/ → **deploy/** → hardcoded
- `_normalize_stock_collected()` 추가: 주식 JSON 정규화 (collected/deploy 공통)
- config.py: `get_deploy_etf_path()`, `get_deploy_stock_path()` + stock collected 헬퍼

### 테스트: 208개 통과 (+2: deploy ETF/주식 fallback)

---

## GitHub Actions 자동수집 (2026-04-10)

### 배경
- Mac 꺼져 있어도 Streamlit Cloud 앱에 최신 데이터 반영 필요
- 선택지: 1) 외부 서버 cron, 2) GitHub Actions, 3) Streamlit Cloud scheduled job
- **GitHub Actions 선택** — 개인 프로젝트에 가장 적합 (무료, 설정 간단, Git 연동 자연스러움)

### 구현
- **`.github/workflows/daily-collect.yml`**:
  - 스케줄: 18:30 KST (09:30 UTC), 월~금 (`cron: '30 9 * * 1-5'`)
  - `workflow_dispatch`로 수동 실행도 가능
  - `permissions: contents: write` — push 권한 (초기 누락으로 403 에러, 즉시 수정)
  - 흐름: checkout → Python 3.11 → `pip install pykrx requests` → 수집 → 변경 감지 → commit+push
- **`scripts/collect_for_deploy.py`** — GitHub Actions용 경량 수집:
  - SQLite DB 없이 deploy/ JSON만 생성
  - ETF: 시세/NAV/등락률/수익률 (괴리율/추적오차/보유종목 생략 — deploy용 불필요)
  - 주식: 시세/시가총액/펀더멘털/업종/수익률 전부 수집
  - 검증: ETF < 500 또는 주식 < 1000이면 exit 1
- **launchd**: 18:00 → 18:30으로 변경 (KRX 결산 ~17:30 + 안전 마진 1시간)
- **GitHub Secrets**: `KRX_ID`, `KRX_PW` 설정 완료

### 동작 흐름
```
18:30 KST → GitHub Actions 실행
  → pykrx KRX 로그인
  → ETF ~1,088종목 + 주식 ~3,100종목 수집 (~1분 30초)
  → deploy/etf_data.json, deploy/stock_data.json 업데이트
  → git commit + push (github-actions[bot])
  → Streamlit Cloud가 GitHub 변경 감지 → 자동 재배포
```

### 듀얼 자동수집 체계
| | GitHub Actions | launchd (로컬) |
|---|---|---|
| 대상 | deploy/ JSON (Streamlit Cloud용) | SQLite DB + collected/ JSON |
| Mac 필요 | 불필요 | 필요 |
| 시간 | 18:30 KST | 18:30 KST |
| 데이터 | 시세+펀더멘털 (경량) | 시세+펀더멘털+괴리율+보유종목 (전체) |

### 첫 실행 결과 (수동 트리거)
- 수집 성공: ETF 1,088 + 주식 3,102종목
- 첫 시도 push 실패 (403 Permission denied) → `permissions: contents: write` 추가로 해결
- 재실행 성공: 1분 25초, deploy/ JSON 업데이트 + push → Streamlit Cloud 재배포 확인

---

---

## C-4 OpenDart 재무제표 데이터 구현 (2026-04-14)

### 설계 배경
- pykrx에서 수집하는 PER/PBR/EPS/DIV만으로는 밸류에이션 분석 깊이 부족
- OpenDart API (무료 10,000건/일)로 분기별 매출/영업이익/순이익/마진율/성장률 추가
- dart-fss v0.4.15 라이브러리 사용 (fnltt_singl_acnt() 저수준 API)

### DB 스키마 (database.py)
- **`dart_corp_codes`** 테이블: DART 8자리 corp_code ↔ 주식 6자리 ticker 매핑
- **`stock_financials`** 테이블: 분기 재무제표 (PK: ticker + fiscal_year + fiscal_quarter)
  - revenue, operating_profit, net_income, operating_margin, net_margin, revenue_growth_yoy, op_growth_yoy
- CRUD 6함수: upsert_corp_codes, get_corp_code, get_all_corp_codes, upsert_financial_data, get_financial_data, get_latest_financial_summary
- 3개 인덱스 추가

### dart_collector.py (신규)
- `refresh_corp_codes(conn)`: dart-fss corp_code 목록 → DB (KOSPI/KOSDAQ만)
- `collect_single_financial(corp_code, year, quarter)`: 단일 기업 분기 재무제표
  - 연결(CFS) 우선 → 별도(OFS) fallback
  - 매출액/영업이익/당기순이익 추출 (여러 계정명 변형 대응)
  - 반기보고서(11012)는 누적치 → Q1 빼서 Q2 단독 계산
- `collect_batch_financials()`: 거래대금 상위 종목 배치 수집 (0.5초 딜레이)
- `backfill_financials()`: 3년 백필 (resume 지원)
- CLI: `--refresh-codes`, `--backfill`, `--year`, `--quarter`, `--test`, `--max`

### 도구 추가 (tools.py)
- **`get_financial_statements(name_or_ticker, quarters=4)`**: 12번째 LangGraph 도구
  - DB 조회 → 분기별 마크다운 표 (매출/영업이익/순이익/마진/YoY)
  - DB 데이터 없으면 안내 메시지 반환
- `_enrich_with_structured_data()`: 주식 검색 시 최근 분기 실적 한 줄 요약 자동 추가
- 프롬프트(prompts.py): 재무제표 키워드 + 해석 기준 (영업이익률 10%+ 양호, 20%+ 우수)

### 테스트: 302개 전체 통과 (기존 279 + 신규 23)
- test_dart_collector.py 23개:
  - TestCorpCodes 5개, TestFinancialData 10개, TestDbStatsIncludesNewTables 1개
  - TestDartCollectorHelpers 5개, TestToolsRegistration 2개
- 기존 4개 파일 ALL_TOOLS assertion 11→12 업데이트

### API 키 발급 + 실제 수집 (2026-04-14)
- DART API 키 발급 완료: `68cc9bc4...` (.env에 저장, GitHub Secrets 등록)
- `dart-fss v0.4.15` 사용: `fnltt_singl_acnt()` (30개 요약 항목, CFS+OFS 혼합)
  - `fs_div` 파라미터 불가 (inspect.signature로 확인) → 응답의 `fs_div` 필드로 CFS/OFS 분류
  - `_extract_account_value()`: CFS 우선 검색 → OFS fallback
- 테스트 수집 결과: 10종목 중 7성공, 3실패 (2025 보고서 미공시)
  - 금융회사(KB금융, 신한지주)는 "매출액" 없음 → revenue=N/A, operating_profit 정상
- 10년 백필 진행: 2015~2025, ~101종목 × 44분기, 283행 수집 중 (백그라운드)
  - 2014년 데이터는 OpenDart에 없음 ("조회된 데이타가 없습니다")

### deploy 연동 (2026-04-14)
- `collect_for_deploy.py`: `collect_financial_summary()` 함수 추가 (~130줄)
  - 거래대금 상위 50종목에 `financial_summary` 필드 추가
  - DART corp_code 다운로드 → 매칭 → CFS 우선 재무데이터 추출
  - **월요일만 실행** (`weekday() == 0`) — 분기 데이터라 매일 불필요
- `loader.py`: `_normalize_stock_collected()`에 `financial_summary` 필드 전달
- `tools.py`: DB 데이터 없을 때 deploy JSON의 `financial_summary` fallback 표시
- GitHub Actions: `dart-fss` pip install + `DART_API_KEY` secret 추가

### eval 데이터셋 (2026-04-14)
- 124개 → 134개 (재무제표 10개 추가)
  - simple 6: 삼성전자 매출, SK하이닉스 영업이익률, 현대차 실적, NAVER 매출, LG화학 재무, 카카오 순이익
  - compare 2: 삼성vs하이닉스 영업이익률, 반도체 실적비교
  - recommend 1: 영업이익률 높은 주식
  - general 1: 영업이익률이란

---

## Mac 독립 자동화 + 데이터 영구 보존 (2026-04-17)

### 데이터 영구 보존
- **문제**: `prune_old_data()`가 12년(4380일) 넘는 데이터 삭제 → 2026-04-18에 2014-04-18 데이터 삭제 위기
- **원인**: KRX 슬라이딩 윈도우 (~12년) — 한번 삭제하면 재수집 불가
- **해결**: daily_prices/returns/stock_fundamentals 영구 보존 (holdings만 1년 정리)

### GitHub Actions DB Release 관리
- **문제**: Mac이 고장/교체되면 SQLite DB 수집 불가 → Streamlit Cloud에 영향
- **해결**: GitHub Release asset으로 DB 관리
  - `collect_full.py`: deploy JSON + SQLite DB 통합 수집
  - `daily-collect.yml`: Release에서 DB 다운로드 → 수집 → 업로드 사이클
  - `upload_db_to_release.sh`: 로컬 DB 초기 업로드 (zstd 압축)

### DART 백필 개선
- `dart_collector.py`: NO_DATA 센티넬 — '데이터 없음'과 API 오류 구분
- `backfill_financials_runner.py`:
  - `financials_no_data` 테이블로 빈 분기 기록 (다음 실행에서 스킵)
  - 일일 한도 9,500→39,000 (DART 실제 40,000)
  - 연속 API 오류 200→50으로 조기 종료 기준 변경

### yfinance 백필 스크립트
- `backfill_yfinance.py`: KRX 슬라이딩 윈도우 밖 구간(2014-01-01~04-17) 보충
- `auto_adjust=False`로 원시 가격 수집 (액면분할 미조정 = pykrx 데이터와 일관)

### 테스트 수정
- `test_prune_old_data` → `test_prune_old_data_preserves_prices` (영구 보존 검증)
- `test_prune_preserves_recent_data` → `test_prune_deletes_old_holdings` (holdings 삭제 검증)

---

## 분석 지표 개선 + KST 자동화 (2026-04-17)

### predictor.py 오버홀
- **SMA→EMA 전환**: MACD 피처에서 SMA 근사치 → 진짜 EMA 계산 (`_calc_ema_at()` 헬퍼)
  - EMA 시드: 최초 period개 SMA → 이후 `k = 2/(period+1)` 반복
- **Bootstrap CI**: 기존 ±1σ → 잔차 리샘플링 500회 Bootstrap 백분위 (90% CI)
  - `_bootstrap_ci()`: residuals < 10개일 때 RMSE fallback
- **6m/1y 기간 추가**: `HORIZON_MAP`에 `"6m": 120, "1y": 240` 추가
  - `_calc_statistical_prediction()`에서 `data_days = max(500, horizon_days * 5 + 60)` 동적 조정
- **시나리오 확률 개선**: `_calc_scenarios()` — sigmoid slope 4→3, historical win_rate 블렌딩
  - sample_count >= 10일 때: 70% sigmoid + 30% win_rate
  - sample_count < 10: 기존 sigmoid만 (저표본 보호)

### 포트폴리오 벤치마크 비교
- **`technical.py`**: `BENCHMARK_TICKER = "069500"` (KODEX 200)
  - `_calc_benchmark()` 함수 추가 (~60줄): total_return, annualized, volatility, sharpe, max_drawdown, alpha, tracking_error
- **`tools.py`**: `simulate_portfolio` 도구 출력에 벤치마크 비교 섹션 추가
  - "KODEX 200 대비: 초과수익률 +X.XX%p, 알파 X.XX%, 추적오차 X.XX%"

### 비교 시계열 차트 (상대 수익률 추이)
- **`chart_generator.py`**: `generate_comparison_chart()` 함수 추가 (~80줄)
  - 2~4개 종목의 base=100 정규화 가격 성능 차트 (matplotlib)
  - `_COMPARE_COLORS = ["#1A73E8", "#E8453C", "#34A853", "#FBBC04"]`
  - base64 PNG 반환 → `comparison_chart_b64` 키로 comparison dict에 포함
- **`tools.py`**: `compare_etfs`와 `compare_stocks` 모두 시계열 차트 생성
- **`charts.py`**: "기간별 상대 수익률 추이" 섹션 렌더링 (`comparison_chart_b64`)

### KST 타임존 자동화
- **`scripts/collect_full.py`**: `datetime.now()` → `datetime.now(KST)` 전면 교체
  - `KST = timezone(timedelta(hours=9))` — GitHub Actions UTC 환경 대응
  - 월요일 판별: `now_kst.weekday() == 0` (KST 기준)
  - 월요일에 재무제표 전종목 갱신: `run_daily_backfill()` (최근 1년만 스캔)
- **`.github/workflows/daily-collect.yml`**: KST 월요일 감지 스텝 추가
  - `TZ=Asia/Seoul date +%u` → `is_monday` output
  - timeout 45→60분, commit 날짜 UTC→KST 변경
- **`com.etfrag.dart-backfill.plist`**: `Weekday=1` 추가 (매일→월요일만)

### RAGAS 재평가
- Hit Rate **100%** (162/162) 유지 확인
- Full RAGAS 평가 실행 (--sample 24, stratified)

### 테스트: 404→419개 (+15)
- `test_predictor.py`: +14개 (EMA 4 + Bootstrap CI 4 + 장기 기간 2 + win_rate 시나리오 2 + 기존 수정 2)
- `test_technical.py`: +3개 (벤치마크 포함/없음/양수알파)
- 기존 `test_valid_horizons`, `test_different_horizons` 6m/1y 추가

### Streamlit Cloud 빈 응답 수정 (2026-04-17)
- **증상**: "삼성전자 기술적 분석" 등 질문 시 답변 영역 완전히 빈 상태
- **원인 1**: `should_call_tools`에서 도구 호출 2회 초과 시 `"end"` 반환 → AIMessage에 content 없이 tool_calls만 존재 → `final_answer` 빈 문자열
- **수정 1**: `force_answer` 노드 추가 — 도구 호출 제한 도달 시 ToolMessage로 "현재 정보로 답변하라" 주입 → agent 노드로 재순환
- **원인 2**: Streamlit Cloud (Python 3.13) + LangGraph `stream_mode=["messages", "updates"]` 조합에서 `messages` 모드의 AIMessageChunk 토큰 스트리밍 미발생
- **수정 2**: `updates` 모드 fallback — agent 노드의 최종 AIMessage.content를 `final_answer`로 사용 + chat.py `done` 이벤트에서 answer 길이 비교 fallback
- **파일**: `agent.py` (force_answer 노드, updates fallback), `chat.py` (done answer fallback, 상세 로깅)
- **테스트**: 419→421개 (+2: `test_force_answer_single_tool_call`, `test_force_answer_multiple_tool_calls`)

---

## 답변 품질 강화 (2026-04-21)

### CoV 전체 도구 확대
- **기존**: compare/recommend/risk 유형만 CoV 검증
- **변경**: `COV_TYPES = {"simple", "compare", "recommend", "risk", "technical", "correlation", "portfolio"}` (general만 제외)
- agent.py `should_verify()`: question_type in COV_TYPES이면 verify 노드로 분기

### force_answer 개선
- 도구 호출 제한 도달 시 기존에는 빈 ToolMessage만 주입
- **변경**: 이전 도구 결과 요약을 포함 ("수집된 정보: ..." + "반드시 위 정보를 바탕으로 답변하세요")
- agent.py `force_answer()`: messages에서 ToolMessage 내용 수집 → 요약 주입

### R² 신뢰도 엄격화
- predictor.py `_calc_statistical_prediction()`:
  - "높음" R²>0.3 (was 0.1), "보통" R²>0.1 (was 0.05)
  - 등급 A는 score≥5 (was 4)
  - 3단계 리스크 메시지 (R²>0.3 / R²>0.1 / R²≤0.1)

### 증거 절단 한도 확대
- agent.py: ToolMessage 2000자 (was 1000), CoV 프롬프트 5000자 (was 3000)

### 차트 해석 캡션
- chat.py: 기술적 분석 차트 렌더링 후 해석 가이드 캡션 자동 표시
  - "상단: 종가 + MA(5/20/60) + 볼린저 밴드 | 중단: RSI(14) | 하단: 거래량 + MACD"

### 에러 재시도 UI
- chat.py: 예외 발생 시 "🔄 다시 시도" 버튼 표시
  - `on_click` 대신 `st.button` + `st.session_state["_retry_question"]` + `st.rerun()` 패턴
  - 실패한 user 메시지 pop 후 재실행

### 테스트: 421→431개 (+10)
- test_agent.py +6: CoV 확대 2, force_answer 증거 포함 2, ToolMessage 길이 2
- test_predictor.py +2: R² 엄격화 등급 2
- test_ui_features.py +2: 에러 재시도 UI 2

---

## 탭 UI 분리 + 후속 질문 + 데이터 범위 (2026-04-21~22)

### 탭 분리 UI
- **`src/ui/tabs.py`** (신규): 탭별 전용 렌더러
  - `render_technical_tab()`: 종목 입력 → 11개 지표 + 차트 (chart_generator.py 직접 호출)
  - `render_financial_tab()`: 종목 입력 → 분기별 재무 테이블 + 추이 바차트
  - `render_comparison_tab()`: 2종목 입력 → 비교 테이블 + 수익률 바차트 + 상대 수익률 추이 차트
  - `render_outlook_tab()`: 종목 입력 → 3축 예측 (기술적/펀더멘털/통계) + 시나리오
  - `_resolve_ticker()`: 종목명/티커 → 구조화 데이터 조회 + 유사 종목 제안
  - `_ticker_input()`: st.selectbox with search (자동완성, ~4,200종목)
- **`app.py`**: `st.tabs(["💬 종합 채팅", "📊 기술적 분석", "📑 재무제표", "⚖️ 비교 분석", "🔮 가격 전망"])`
- 탭은 에이전트 없이 직접 데이터 함수 호출 → 빠른 응답

### 후속 질문 버튼
- **구현 이력**: `st.button` 반환값 + `st.rerun()` 방식에서 `on_click` 콜백 방식으로 최종 전환
  - 문제: st.button → True on rerun → st.rerun() → 2번째 rerun에서 True=False → 실행 안됨 (2클릭 필요)
  - 해결: `on_click=_set_followup` 콜백 (rerun 전 실행) + guard (`_retry_question` 있으면 버튼 렌더링 스킵)
- **`src/ui/chat.py`**:
  - `_set_followup(fq)`: on_click 콜백 — `st.session_state["_retry_question"] = fq`
  - `_render_followup_buttons()`: 후속 질문 버튼 렌더링 (guard + on_click)
  - `_get_followup_suggestions()`: 도구 사용 기반 후속 질문 2~3개 제안
  - 히스토리 렌더링 시 마지막 assistant 메시지의 followups도 표시

### 프롬프트 데이터 범위 안내
- **문제**: "데이터 언제부터?" 질문에 GPT가 학습 데이터 기준 "2023년 10월"로 답변
- **수정**: `prompts.py` base_constraints에 데이터 범위 섹션 추가
  - 시세(OHLCV): 2014년 4월부터
  - 재무제표: 2015년부터 (DART 기반)
  - "절대로 LLM 학습 데이터 기준으로 답하지 마세요"

### 차트 제목/범례 겹침 수정
- **`chart_generator.py`**: `top=0.93→0.88`, 제목 y=0.98/0.955, 범례 upper left→upper right

### 종목 입력 자동완성 (2026-04-22)
- **`src/ui/tabs.py`**: `_ticker_input()` — `st.text_input` → `st.selectbox` with search로 전환
  - `_build_autocomplete_options()`: `_etf_data_index` + `_stock_data_index`에서 "종목명 (티커)" 형식 옵션 생성
  - session_state 캐싱 (빈 리스트는 캐시하지 않음 — 인덱스 미초기화 방어)
  - "삼" 입력 → 삼성전자, 삼성SDI 등 자동 필터 / "005930" 입력 → "삼성전자 (005930)" 표시
  - 4개 탭 모두 적용 (tech_ticker, fin_ticker, cmp_ticker1, cmp_ticker2, outlook_ticker)

### Streamlit Cloud 재무제표 미동작 이슈
- **원인**: `@st.cache_resource`가 DB 다운로드 실패(404)를 캐시 → 이후 성공적 다운로드 시도 차단
  - db-latest Release 생성 전에 앱이 먼저 부팅되어 404 캐시됨
- **해결**: Streamlit Cloud 대시보드에서 앱 **Reboot** (캐시 초기화)

### GitHub Actions dotenv 버그 수정 (2026-04-22)
- **원인**: `collect_full.py` → `config.py` → `from dotenv import load_dotenv` → `ModuleNotFoundError`
- **수정**: `.github/workflows/daily-collect.yml`에 `python-dotenv` pip install 추가
- 4/22 스케줄 실행 실패 → 수정 후 수동 트리거로 성공, 데이터 정상 수집

### 탭 종목 검색 부분 매칭 전환 (2026-04-22)
- **문제**: `st.selectbox`의 네이티브 검색이 ~4,200개 옵션에서 "삼성" 부분 매칭 불가 (No results)
- **수정**: `_ticker_input()`을 `st.text_input` + 수동 부분 매칭 + `st.selectbox`로 변경
  - 텍스트 입력 → `q in opt.lower()` 필터링 → 매칭 1개면 자동선택, 복수면 selectbox 표시
  - "삼성" → 33건 매칭 (ETF+주식), 종목명/티커 모두 검색 가능

### 재무제표 탭 분기 수 동적 조정 (2026-04-22)
- **변경**: 고정 selectbox [4,6,8,12] → `st.slider` (1 ~ 최대분기)
  - 전체 데이터를 `get_financial_data(quarters=200)`으로 조회 후 max_q 계산
  - 기본값: min(8, 전체 분기 수)
- 설명 문구: "최근 8분기" → "2015년부터 재무제표를 조회합니다"
- 분기 수 selectbox 열 제거 → 2열 레이아웃으로 간소화

### yfinance 백필 실행 (2026-04-22)
- `backfill_yfinance.py` 실행 (2014-01-01 ~ 2014-04-17, ETF+주식 전종목)
- KRX 슬라이딩 윈도우 밖 구간 보충 (로컬 DB에만 영향)

### 커밋 이력 (04-21~22)
- `37591d5`: feat: 탭 분리 UI + 후속질문 on_click 리팩토링
- `d910cfb`: fix: 데이터 범위 질문 시 LLM 학습 데이터 대신 실제 DB 기준 안내
- `35c7df3`: fix: 후속질문 버튼 on_click 콜백 → st.button 반환값 방식으로 변경 (중간 시도)
- `c9a57c4`: fix: 프롬프트 데이터 범위 — 재무제표 2015년부터로 수정
- `d6ab94f`: fix: 후속질문 on_click 재적용 + 차트 제목/범례 겹침 수정
- `e6a87d6`: feat: 탭 종목 입력에 자동완성 검색 추가 (selectbox)
- `9424364`: docs: CLAUDE.md, CLAUDE.local.md, README 전체 업데이트
- `fba311c`: fix: GitHub Actions에 python-dotenv 의존성 추가
- `5566c4c`: fix: 탭 종목 검색을 부분 매칭으로 변경 + 재무제표 분기 수 동적 조정

### 커밋 이력 (04-23)
- `a748203`~`7b619d2`: st_searchbox→text_input+selectbox→text_input+버튼 자동완성 (Streamlit Cloud 호환)
- `862c119`: fix: 재무제표 fiscal_year 타입 에러 수정 (str→int 변환)
- `2f0e906`: feat: 홈 버튼 왼쪽 상단 이동 + 기능 카드 탭 네비게이션 (JS 주입)
- `11f4b71`: perf: 탭 UI 성능 최적화 (캐싱 + selectbox 전환)

### UI/UX 변경 (04-23)
- **홈 버튼**: 왼쪽 상단 이동, "🏠 홈으로 돌아가기" 텍스트, 대화 히스토리 초기화
- **기능 카드 4개**: 클릭 시 해당 탭으로 자동 전환 (JS `[role="tab"]` 클릭 주입)
- **자동완성**: st_searchbox 제거 → text_input + selectbox 방식 (Streamlit Cloud 호환)
- **재무제표**: 연도 범위 select_slider (2015~현재), caption 변경

### 성능 최적화 (04-23)
- `_build_autocomplete_options()` → `@st.cache_resource` (rerun마다 4,200종목 순회 제거)
- `_ticker_input()` 버튼 20개 → `st.selectbox` 1개 (위젯 렌더링 20→1)
- 기술적 지표/차트/재무제표 DB → `@st.cache_data` (ttl=1h/10m)
- 비교 차트/가격 전망도 캐싱 적용

### 커밋 이력 (04-23 오후)
- `7171b7d`: fix: 탭 순서 변경 + 재무제표 카드 추가 + 카드 네비게이션 버그 수정
- `2b078de`: feat: 단계별 로딩 spinner + 실시간 시세 사이드바 연동 + 홈 버튼 탭 리셋
- `0dd5cb2`: fix: X축 연도 변경점 라벨 개선 (연도 시작 시 강제 표시)
- `d9ef610`: feat: 기술적 분석 차트 기간 파라미터 추가 (days)

### UI/UX 2차 개선 (04-23 오후)
- **탭 순서**: 종합채팅/기술적분석/재무제표/가격전망/비교분석 (전망↔비교 교환)
- **기능 카드 5개**: 실시간 시세(→사이드바)/기술적분석/재무제표/가격전망/비교분석
- **단계별 로딩**: `@st.cache_resource(show_spinner=...)` 3단계 분리 (DB→데이터→인덱스)
- **사이드바 연동**: 실시간 시세 카드 → 주식 탭 전환 + 검색 input 포커스 (JS `setTimeout`)
- **홈 버튼**: 세션 초기화 + `_goto_tab=0` → JS 종합채팅 탭 전환
- **카드 네비게이션 버그**: JS가 사이드바+메인 탭을 모두 선택 → `.stMainBlockContainer` 스코핑
- **X축 연도 라벨**: `_build_xlabels()` 재작성 — 연도 변경점 강제 삽입, 근접 라벨 `min_gap` 제거
- **기술 분석 days 파이프라인**:
  - `get_technical_summary(ticker, days=250)` — days 파라미터 추가, fetch_days = max(days, 250)
  - `first_date`/`last_date` 반환 → 도구 출력에 "데이터 범위" 표시
  - `get_technical_indicators(days)` → `get_technical_summary(days)` + `generate_technical_chart(days)` 전달
  - 프롬프트: days 사용법 + 데이터 범위 안내 지침
- **차트 기준일 연도**: `_fmt_date_full()` (YYYY/MM/DD) 추가
- **사이드바 개선**: st.metric→st.markdown (종목수 잘림 수정), "🔄 매일 18:30 자동 업데이트" 안내

---

## 프롬프트 6차 개선: 종목 추천 품질 강화 + 면책 문구 순화 (2026-04-23)

### 문제 발견 (친구 피드백)
- "투자 기간별 추천 종목" 질문에 대해 답변 품질 3가지 문제:
  1. **과거 수익률만으로 판단**: 급등 종목을 무조건 추천 (고점 리스크 무시)
  2. **동일 종목 중복**: 장기/단기 등 여러 카테고리에 같은 종목 반복 등장
  3. **PER 200+ 종목 추천**: 고평가 경고 없이 추천

### 수정 내용 (src/llm/prompts.py)

#### A. base_constraints에 "종목 추천/선정 원칙" 섹션 추가
- 과거 수익률만으로 판단 금지 (급등 = 고점 리스크)
- 다각도 분석 필수: 밸류에이션(PER/PBR) + 기술적 지표(RSI/MACD) + 재무제표(매출/이익) + 유동성
- PER 100배 이상 "고PER 주의" 필수 언급
- 카테고리 간 종목 중복 금지
- 투자 기간별 선정 기준 구분 (장기/중장기/단기)
- 근거 부족 시 억지 추천 금지 ("확신 있는 추천이 어렵습니다")
- 막연한 표현 대신 구체적 수치/지표 근거 제시

#### B. recommend 타입 프롬프트 전면 개편
- 4단계 분석 프로세스 (파악→필터→다각도검증→추천)
- "추천 품질 기준" 7개 규칙
- "추천 종목별 필수 체크 항목" (밸류에이션/모멘텀/펀더멘털/리스크)
- Few-shot 예시 변경: KODEX 고배당 → 삼성전자 다각도 분석
- 출력 포맷에 "종목 간 비교 요약" 추가

#### C. 면책 문구 순화/통일 (5곳)
- 기존: "※ 본 정보는 투자 참고용이며, 투자 판단은 본인의 책임입니다."
- 변경: "📌 위 내용은 데이터 기반 참고 정보입니다. 실제 투자 시에는 추가적인 조사와 전문가 상담을 권장합니다."
- base_constraints 면책 안내도 동일 톤으로 변경

### 테스트 수정 (tests/test_prompts.py)
- `test_recommend_has_few_shot`: "KODEX 고배당" → "삼성전자" assertion 변경

### 테스트: 431개 전체 통과 (변경 없음)

---

## 수집 자동화 안정성 강화 + 모바일 가독성 개선 (2026-04-23 야간)

### 수집 자동화 안정성
- **문제**: GitHub Actions scheduled workflow가 간헐적으로 실행 안 됨 (4/23 수집 누락 발견)
- **Watchdog 워크플로우** (`.github/workflows/watchdog-collect.yml`):
  - 20:30 KST (수집 2시간 후) 실행
  - `gh run list` + jq로 최근 14시간 내 daily-collect 성공 여부 확인
  - 미실행 시 자동 재트리거 → 15분 대기 → 재확인
  - 재트리거도 실패 시 GitHub Issue 자동 생성 (중복 방지)
- **실패 알림** (`daily-collect.yml` 확장):
  - `notify-failure` job 추가 (`needs: collect`, `if: failure()`)
  - 실패 시 GitHub Issue 자동 생성 (날짜별 중복 방지)
  - permissions에 `actions: write`, `issues: write` 추가

### 모바일 가독성 개선 (`src/ui/styles.py`)
- **line-height 1.7**: `.stMarkdown, .stChatMessage` 본문 텍스트 가독성 향상
- **테이블 가로 스크롤**: `overflow-x: auto` + `-webkit-overflow-scrolling: touch` (넓은 비교표 모바일 대응)
- **테이블 헤더**: `white-space: nowrap` (헤더 줄바꿈 방지)
- **캡션 크기**: 0.78rem → 0.82rem
- **768px 태블릿 breakpoint 추가**:
  - 탭 라벨 축소 (0.82rem, 패딩 축소)
  - 멀티컬럼 2열 축소 (`flex: 1 1 45%`, `flex-wrap: wrap`)
- **480px 소형 폰 breakpoint 신규**:
  - 멀티컬럼 세로 스택 (`flex: 1 1 100%`, `min-width: 100%`)
  - h1 1.25rem, 채팅 메시지 패딩 축소
  - 테이블 0.8rem + 셀 패딩 축소
  - 메트릭 카드 컴팩트 (패딩 0.5rem, 값 1.1rem)
  - 탭 라벨 0.75rem
  - 사이드바 260px

### 테스트: 431개 전체 통과

---

## 코드 품질 리팩토링 + 멀티 도구 병렬 호출 (2026-04-24)

### 코드 품질 개선
- **에러 처리 통합**: `chat.py`의 `_get_user_error_message()` → `agent.py`의 `_make_error_message()`로 위임 (중복 제거)
- **모듈 캡슐화**: `tabs.py`가 `_tools_module._etf_data_index` 직접 접근 → `tools.py`에 공개 API 추가
  - `get_available_tickers()`: 자동완성용 종목 옵션 반환
  - `get_data_indices()`: ETF/주식 데이터 인덱스 반환 (읽기 전용)
- **N+1 DB 쿼리 제거**: `_enrich_with_structured_data()` — 종목별 DB 연결 → 1회 배치 조회로 개선

### 멀티 도구 병렬 호출 (E-1 #1 완료)
- `call_tools()` — 2개+ 도구 호출 시 `ThreadPoolExecutor` 병렬 실행 (max_workers=4)
- 단일 도구는 순차 실행 (스레드풀 오버헤드 방지)
- tool_call 순서 보장 (dict 매핑 → 원본 순서로 ToolMessage 생성)
- **효과**: 예측 질문에서 `get_technical_indicators` + `get_financial_statements` 동시 실행 → ~10초 → ~5초
- 모든 도구가 read-only (초기화 후), SQLite WAL 모드 → 스레드 안전
- 스트리밍/UI 변경 없음 (병렬화가 call_tools 내부에서 완결)

### 테스트: 434개 전체 통과 (+3)

### 대화 맥락 유지 프롬프트 (E-1 #2 완료)
- `prompts.py` base_constraints에 `#대화 맥락 유지` 섹션 추가
- 대명사/지시어 참조 ("그 종목", "아까 그거") → 이전 대화에서 종목 식별
- 후속 질문에서 종목명 생략 시 최근 언급 종목으로 간주
- chat_history[-10:]는 이미 에이전트에 전달됨 → 프롬프트만 추가 (코드 변경 없음)

### 동적 예시 질문 생성 (E-1 #4 완료)
- `generate_dynamic_examples(etf_data, stock_data)` — 당일 수집 데이터 기반
- 4개 카테고리: 오늘의 급등주, 급락주, 거래대금 TOP, 비교 분석
- 급등: change_pct 상위 2개 ("XX 오늘 +3.5% 왜 올랐어?")
- 급락: change_pct 하위 2개 ("XX -2.1% 하락, 기술적 분석해줘")
- 거래대금: trade_value 상위 2개 ("XX 앞으로 어떨까?")
- 비교: 급등 1위 vs 거래대금 1위 (겹치지 않을 때만)
- 기존 하드코딩 예시는 하단에 유지 (fallback)
- 테스트 13개 추가 (447개 전체 통과)

### 응답 포맷 개선 (E-1 #3 완료)
- `split_into_sections()`: ##/### 헤더 기준 마크다운 섹션 분리
- `render_sectioned_answer()`: 첫 섹션 펼침, 나머지 `st.expander` 접기
- 조건: 500자+ & 3섹션+ 일 때만 (짧은 답변은 기존 마크다운)
- 스트리밍 중 마크다운 → 완료 후 섹션별 재렌더링
- 히스토리 재렌더링에도 동일 적용
- 테스트 14개 추가 (461개 전체 통과)

### Cohere Rerank v3.5 (E-2 #5 완료)
- `retriever.py`: `_rerank()` 메서드 추가 (RRF 후, MMR 전)
- Cohere `rerank-v3.5` cross-encoder로 후보 재정렬
- COHERE_API_KEY 없으면 자동 비활성화 (graceful fallback)
- API 오류/패키지 미설치 시에도 원래 순서로 fallback
- `config.py`: RERANK 설정 dict (enabled, model, top_n)
- `requirements.txt`: `cohere>=5.0` 추가
- `.env.example`: COHERE_API_KEY 안내 추가
- 파이프라인: Stage 0(이름매칭) → Stage 1(FAISS) → Stage 2(BM25) → Stage 3(RRF) → **Stage 4(Rerank)** → Stage 5(MMR)
- 테스트 12개 추가 (473개 전체 통과)

### E2E 통합 테스트 42개 (E-2 #6 완료)
- `tests/test_e2e_integration.py` — 실제 컴포넌트 조합 검증 (모킹 최소화)
- FakeEmbeddings (numpy random, API 키 불필요) + 실제 HybridRetriever
- 6개 테스트 클래스:
  - `TestDataToSearchPipeline` (11): loader→documents→index→search 파이프라인
  - `TestToolIntegration` (12): set_retriever() 주입 → tool.invoke() 직접 호출
  - `TestAgentGraphIntegration` (8): 13개 도구 등록, 그래프 컴파일, 프롬프트 빌드
  - `TestErrorHandlingIntegration` (3): 빈 retriever, 도구 미설정, rerank 비활성화
  - `TestDataConsistency` (4): 메타데이터-데이터 정합성, 문서 수 일치
  - `TestUIIntegration` (4): 섹션 분리, 동적 예시, 차트 파싱, 후속 질문
- 테스트 42개 추가 (515개 전체 통과)

### RAGAS 답변 품질 재개선 (E-2 #7 완료)
- **개선 전**: F=0.411, AR=0.108, CR=0.333 (2026-04-17 기준)
- **개선 후**: **F=0.688(+0.277)**, **AR=0.709(+0.601)**, **CR=0.854(+0.521)**
- F(RAG only)=0.786, CR(RAG only)=0.976
- 3가지 개선:
  1. **run_eval.py 컨텍스트 조립**: 도구 결과 제한 3000→5000자, 비교 테이블 JSON→텍스트 변환 포함, chart base64만 제외
  2. **프롬프트 답변 형식 원칙**: 첫 문장에 질문 핵심 반복, 정성적 판단에 수치 괄호 병기, 종합 판단 전 수치 나열
  3. **AR 한국어 최적화**: 역질문 생성 프롬프트 한국어화 + 금융 도메인 예시 + strictness 3→5
  4. **ground_truth 44개 보정**: compare/correlation/risk/portfolio 유형 — 도구 실제 반환 필드 구조 반영

### 테스트: 515개 전체 통과 (+54 today)

### E-3 차트 시각화 + 섹터 탭 (2026-04-24 오후)
- **포트폴리오 시뮬레이션 차트** (#13): wealth curve + drawdown 2패널, BM(KODEX 200) 비교
- **속도 최적화** (#10): DB 싱글턴(`_get_db_conn`), TTL 캐시(`_ohlcv_cache`/`_closes_cache`), 키워드 사전분류(`_keyword_pre_classify`), CoV evidence 2000자
- **재무제표 실적 추이 차트** (#14): `generate_financial_chart()` — 매출/영업이익/순이익 바 + 영업이익률 라인 2패널
- **관심종목(watchlist)** (#18): `sidebar.py` ⭐/☆ 토글, `_get_watchlist()`/`toggle_watchlist()`/`is_in_watchlist()`, 홈 리셋 시 보존
- **밸류에이션 비교 차트** (#12): `generate_valuation_chart()` — 비교 탭에 PER/PBR/배당 side-by-side 바
- **장중 시세 차트** (#15): `generate_intraday_chart()` — 기술 탭에 "📈 장중 시세 보기" 버튼 → yfinance 15분봉
- **섹터(업종) 분석 탭**: `render_sector_tab()` — 업종별 등락률 수평 바 + 상세 종목 2패널 + 밸류에이션 요약
- **6탭 UI**: 종합채팅/기술적분석/재무제표/가격전망/비교분석/🏭섹터
- `chart_generator.py`: 8개 차트 함수 (technical/comparison/portfolio/financial/valuation/intraday/sector_overview/sector_detail)
- 테스트 7개 추가 (test_sector_chart.py)

### 테스트: 522개 전체 통과

---

## 코드 구조 리팩토링: 모놀리식 → 패키지 분리 (2026-04-29)

### 배경
- 4개 대형 모듈이 700~1,300줄로 비대화 → 가독성/유지보수 한계
- Quick Win + 4 Phase로 단계적 분리, 584 테스트 통과 유지

### Quick Win: formatters.py 추출
- `src/utils/formatters.py` (신규): `format_market_cap()`, `format_trade_value()`, `format_number()` 공통 포맷터
  - 기존 `loader.py`, `sidebar.py`, `tabs.py`에서 중복된 금액 포맷 함수 통합
- `tests/test_formatters.py` 신규 (21개 테스트)

### Phase 1: tools.py → tools/ 패키지 (1,240줄 → 7 서브모듈)
- **핵심 패턴**: `__getattr__`/`__setattr__` 위임 — 모듈 레벨 mutable 상태(`_retriever`, `_etf_data_index` 등)를 `_state.py`에 캡슐화, 외부에서 `tools._retriever = ...` 시 `_state.py`로 위임
- `_state.py`: 모듈 레벨 상태 (retriever, 데이터 인덱스, 역인덱스)
- `_helpers.py`: 종목 검색, 필드 추출, enrichment 헬퍼
- `_search.py`: search_etf/stock, compare_etfs/stocks, get_etf/stock_list (6개 도구)
- `_analysis.py`: get_realtime_price, analyze_sector, get_technical_indicators (3개 도구)
- `_quantitative.py`: get_stock_correlation, simulate_portfolio, get_financial_statements (3개 도구)
- `_forecast.py`: predict_price_outlook, get_stock_news (2개 도구)
- `unittest.mock.patch`와 `__getattr__` 호환 이슈 → `_state.py` 직접 접근으로 해결

### Phase 2: chart_generator.py → chart_generator/ 패키지 (1,134줄 → 5 서브모듈)
- `_style.py`: 한글 폰트 설정(`_setup_korean_font`), 컬러 팔레트, 공통 스타일
- `_series.py`: 시계열 데이터 조회(`_get_price_series`), X축 라벨 빌더(`_build_xlabels`)
- `technical.py`: `generate_technical_chart`, `generate_comparison_chart`, `generate_intraday_chart`
- `financial.py`: `generate_financial_chart`, `generate_valuation_chart`, `generate_portfolio_chart`
- `sector.py`: `generate_sector_overview_chart`, `generate_sector_detail_chart`

### Phase 3: technical.py → technical/ 패키지 (1,044줄 → 5 서브모듈)
- **핵심 패턴**: `_data` 모듈 임포트 — `_summary.py`와 `_portfolio.py`가 `from src.data.technical import _data` 후 `_data._get_ohlcv()` 접근. 테스트에서 `monkeypatch.setattr(_data, "_get_ohlcv", ...)` 으로 정확히 패치 가능
- `_data.py`: DB 연결 싱글턴, TTL 캐시, `_get_closes()`, `_get_ohlcv()`, `_yfinance_ohlcv()`
- `_indicators.py`: `calc_ma`, `calc_ema`, `calc_rsi`, `calc_macd`, `calc_bollinger`, `detect_cross`
- `_advanced.py`: `calc_stochastic`, `calc_ichimoku`, `calc_cci`, `calc_adx`, `calc_obv`, `calc_atr`
- `_portfolio.py`: 상관계수/베타/포트폴리오 시뮬레이션/벤치마크
- `_summary.py`: `get_technical_summary()` 통합 지표
- `__getattr__`/`__setattr__` 위임 시도 → `unittest.mock.patch` `delattr` 에러 → 정적 re-export + `_data` 모듈 패턴으로 최종 해결

### Phase 4: database.py → database/ 패키지 (751줄 → 5 서브모듈)
- `_schema.py`: `DB_PATH` (경로 계산: `Path(__file__).resolve().parent.parent`), 스키마, `get_connection()`, `init_db()`, `_migrate()`
- `_write.py`: `upsert_daily_data()`, `upsert_stock_data()`
- `_read.py`: `get_latest_date/data/stock_data()`, `get_historical_prices()`, `search_instruments()`
- `_dart.py`: DART corp_code 매핑 + 분기 재무 CRUD (6함수)
- `_maintenance.py`: `prune_old_data()`, `import_json_file()`, `get_db_stats()`
- mutable state 없음 → 단순 정적 re-export (위임 불필요)

### 결과 요약
| 모듈 | Before | After | 서브모듈 |
|------|--------|-------|---------|
| tools.py | 1,240줄 | tools/ 패키지 | 7개 (_state, _helpers, _search, _analysis, _quantitative, _forecast, __init__) |
| chart_generator.py | 1,134줄 | chart_generator/ 패키지 | 5개 (_style, _series, technical, financial, sector) |
| technical.py | 1,044줄 | technical/ 패키지 | 5개 (_data, _indicators, _advanced, _portfolio, _summary) |
| database.py | 751줄 | database/ 패키지 | 5개 (_schema, _write, _read, _dart, _maintenance) |
| **합계** | **~4,170줄** | **22 서브모듈** | 100% 역호환 (import 경로 변경 없음) |

### 학습한 패턴
1. **mutable state 위임**: `__getattr__`/`__setattr__`을 `__init__.py`에 구현해서 `_state.py`로 위임 (tools 패키지)
2. **모듈 참조 패턴**: `from pkg import _data` 후 `_data.func()` 접근 → monkeypatch가 정확히 도달 (technical 패키지)
3. **`unittest.mock.patch` vs `__getattr__`**: `@patch`가 cleanup 시 `delattr` 호출 → `__getattr__` 제공 속성은 `__dict__`에 없어 에러. 해결: 정적 import 유지 or `_data` 모듈 직접 패치

### 테스트: 584개 전체 통과 (기존 563 + 신규 21)

---

## 코드 리뷰 버그 수정 + CI 파이프라인 (2026-04-30)

### 코드 리뷰 6건 수정
1. **`.gitignore` 생성**: .env, *.db, collected/, logs/, __pycache__/, IDE 파일 제외 (기존에 누락)
2. **빈 응답 whitespace 처리** (`chat.py:291`): `if not full_response:` → `if not full_response or not full_response.strip():`
3. **병렬 도구 에러 격리** (`agent.py:305-312`): `as_completed()` 루프에서 개별 future try/except 추가 — 1개 실패해도 나머지 결과 보존
4. **빈 쿼리 검증** (`retriever.py:263-265`): `search()` 시작부에 `if not query or not query.strip(): return []`
5. **requirements.txt 버전 상한**: 25개 패키지에 major version 상한 추가 (e.g., `langchain>=0.1.0,<0.4`)
6. **deploy JSON 검증** (`daily-collect.yml`): commit 전 dict 타입/collection_date 키/최소 item 수 검증

### CI 파이프라인
- **`.github/workflows/ci.yml`** (신규): PR→main / push→main 시 자동 테스트
  - Python 3.11, pip cache, fonts-nanum, pytest-cov
  - Coverage JSON + Step Summary (총 커버리지 % 표시)
  - `ETF_RAG/` 또는 `scripts/` 변경 시에만 트리거
- **README.md**: CI 배지 추가

### .gitignore 보안 확인
- `git log --all --full-history -- ".env"` → .env.example만 (실제 .env 노출 없음)
- Git 히스토리에 민감 정보 없음 확인 완료

### Cold Start 분석
- BM25 pickle 캐시 ✅, FAISS 디스크 캐시 ✅, @st.cache_resource ✅
- 남은 병목: DB 다운로드 ~30초 (네트워크 의존, 코드로 줄일 수 없음)

### 커밋
- `7e7fa08`: fix: 코드 리뷰 기반 안정성 개선 6건
- `fe3afb0`: ci: PR/push 시 자동 테스트 워크플로우 추가

---

## 운영 장애 + 회복력 보강 (2026-06-01)

### 장애 1: daily-collect 워크플로우 5/27부터 전량 실패

**증상:**
- 5/26까지 정상 → 5/27 schedule run부터 모든 run failure (5/27~5/31 총 10회)
- 마지막 deploy 데이터: 2026-05-26 (5일 미수집)
- Streamlit 앱은 5/26 SQLite DB(Release asset)를 본 채로 멈춤

**근본 원인:**
- pykrx 내부 DataFrame에 KRX ticker 중복이 발생하면 `stock.get_etf_ticker_name(t)`이 string 대신 pandas Series 반환
- `_write.py:32` instruments INSERT의 parameter 2(name)에 Series가 바인딩 → `sqlite3.ProgrammingError: Error binding parameter 2: type 'Series' is not supported`
- 기존 `_safe_get_ticker_name`은 보유종목 stock_name(`get_market_ticker_name`)만 감쌌고, ETF name(`get_etf_ticker_name`)은 raw 호출 중이었음
- 5/27경 신규 ETF 상장으로 중복 케이스 발생 추정

**수정 (commit 01efc80):**
- `_coerce_name(name)`: Series면 `iloc[0]`, None이면 `""`, 그 외는 `str()`
- `_safe_get_etf_name(ticker)`: ETF 이름 조회 안전 래퍼 신설
- `scripts/collect_for_deploy.py:156` + `ETF_RAG/src/data/collector.py:364`의 raw 호출을 safe 래퍼로 교체
- GitHub Actions workflow_dispatch로 즉시 재실행 (run id=26732215906)

**교훈:** pykrx는 시간이 지나며 KRX 데이터 변화로 새로운 타입 케이스를 노출함. 외부 라이브러리 반환값은 항상 타입 강제 변환을 거쳐 SQLite/JSON 직렬화 경계를 넘어야 함. 새 pykrx 호출 추가 시 raw 함수 직접 호출 금지 — 반드시 safe 래퍼 경유.

### 장애 2: Streamlit + Supabase 동시 유휴 정지

**증상:**
- Streamlit Cloud 앱이 7일 무활동으로 "달 모양" 비활성화 (사용자가 클릭 한 번으로 부활)
- Supabase 프로젝트("AI 투자 도우미") DNS 해석 자체 실패 → 일시정지 상태 확인 (87일 후 8/27까지 데이터 보존, 사용자가 dashboard에서 "Restore project" 클릭 필요)
- 방문자 카운터 미표시 (`record_visit`이 (0, 0) 반환 → sidebar의 `if daily or total` 조건에서 숨김)

**회복력 보강 (commit 7df0d1e):**
- `.github/workflows/keep-alive.yml` 신설 — 매일 09:00 KST ping 1회씩
  - Streamlit: `curl -L https://aiagent-5ejryv4fsnjvhrevzwn3ct.streamlit.app/`
  - Supabase: `GET /rest/v1/visitor_stats?select=count&limit=1` (URL/KEY secret 필요)
- `continue-on-error: true`로 한쪽 실패해도 다른 쪽은 계속
- Supabase secret이 없으면 Supabase ping은 자동 skip → 향후 다른 곳으로 마이그레이션해도 워크플로우는 무해

**무료 호스팅 유휴 정책 정리:**

| 서비스 | 정지 정책 | 방어 |
|--------|----------|------|
| Streamlit Cloud | 7일 무활동 → 비활성화 (사용자 클릭으로 부활) | keep-alive ping |
| Supabase (free) | 7일 무활동 → 일시정지, 90일 후 삭제 | keep-alive ping (REST GET) |
| GitHub Actions | 60일 push 없음 → schedule cron 비활성화 | daily-collect이 매일 push → 자동 유지 |
| Pinecone (선택) | 무료 인덱스 무활동 → 삭제 | FAISS fallback 코드 경로 |

**남은 사용자 액션:**
1. Supabase dashboard에서 "Restore project" 클릭 (DNS 부활까지 1~2분)
2. GitHub repository Settings → Secrets → Actions에 `SUPABASE_URL`, `SUPABASE_KEY` 추가 (Streamlit secrets와 동일 값)

### 로컬 동기화

- 로컬 main이 origin/main보다 17 commits 뒤 → fast-forward pull로 5/26 deploy 데이터 동기화
- `git stash` → `pull --rebase origin main` → `stash pop`으로 패치 작업 중에도 안전하게 동기화

### 커밋
- `01efc80`: fix: pykrx ETF name Series 반환 방어로 daily-collect 복구
- `7df0d1e`: ci: keep-alive 워크플로우 추가 (무료 호스팅 유휴 방지)
- `4c9205a`: fix(keep-alive): Streamlit ping redirect 한도 회피
- `53d1002`: ci: daily-collect timeout 60분 → 180분 (월요일 재무제표 cancel 방지)
- `ec84580`: docs: 운영 회복력 + 데이터 완전성 원칙 반영

### 데이터 완전성 백필 (사용자 원칙: 초기~최신 영업일 누락 0)

운영 장애로 발생한 누락분 + DB 스캔으로 발견된 과거 누락분 일괄 백필.

| 영업일 | 누락 종류 | 백필 결과 |
|--------|-----------|----------|
| 5/27, 5/28, 5/29 | ETF 0건 (Series 버그) | 각 1,130종목 |
| 5/14, 5/19, 5/21 | 주식 0건 (월요일 timeout cancel 여파) | 각 ~2,878종목 |
| 2022/6/10 | 주식 0건 (오래된 누락) | 2,623종목 |
| 2014/1/30~31 | ETF 0건 | KRX 설 연휴 휴장 확인 → 누락 아님 |
| 2026Q1 재무제표 | 1,230건 (정상 분기 2,650건의 절반) | DART 미공시 종목 → 추가 수집 0 |

**검증 결과**: 12년치 영업일 데이터에서 휴장일을 제외한 누락 0건 확인.

**도구**:
- `ETF_RAG/scripts/backfill_historical.py --start --end --type {etf,stock,all}`
- `ETF_RAG/scripts/backfill_financials_runner.py --start-year --end-year --limit`

**검증 SQL**:
```sql
SELECT p.date,
       SUM(CASE WHEN i.type='etf' THEN 1 ELSE 0 END) etf_n,
       SUM(CASE WHEN i.type='stock' THEN 1 ELSE 0 END) stock_n
FROM daily_prices p JOIN instruments i ON p.ticker=i.ticker
WHERE p.date >= '20140101'
GROUP BY p.date HAVING etf_n = 0 OR stock_n = 0;
```

**최종 단계**: 백필된 1.7GB DB를 GitHub Release `db-latest`에 업로드 (zstd -19로 ~450MB 압축) → Streamlit Cloud 다음 cold start 시 자동 로드.

---

### 블로그 시리즈 작성 완료 (2026-06-01)

Phase 0~E 개발 기록을 Tistory 8편 시리즈로 정리 완료.
- 카테고리: `Project/투자 AI 챗봇`
- 가이드: `blog_briefing_for_web_claude.md` (로컬 보관, .gitignore 처리됨)
- 작성 방법: 웹 클로드(claude.ai)에 가이드 통째로 붙여넣고 작성
- 향후 추가: Phase F (SaaS 전환) / Phase G (모바일 앱) 진행 시 9편 이후 시리즈 확장 예정

---

---

## Phase F-1: FastAPI 백엔드 골격 (2026-06-08)

### 배경
- SaaS 전환(Phase F)의 첫 단계. 남은 미완료 항목(KIS 실시간/탭별 채팅/Cold Start)이 전부
  Streamlit 한계라 개별 대응이 무의미 → 먼저 에이전트 로직을 Streamlit과 분리해 REST/SSE로 노출.
- 기존 Streamlit 앱(`app.py`)은 그대로 두고 **병행** (API는 `api/` 패키지로 추가).
- 핵심 발견: `src/` 전체가 Streamlit 비의존 → `init_all()`에서 `@st.cache_resource`만 벗기면 그대로 재사용.

### 신규 파일 (`ETF_RAG/api/`)
- **`deps.py`** — `run_init()`: `app.py:init_all()`(4단계) 복제, 데코레이터 없이.
  - ensure_db → load_etf/stock_data → create_documents → create_vectorstore + HybridRetriever → set_retriever
  - retriever는 `src.llm.tools._state` 프로세스 전역에 들어가므로 run_agent/stream_agent가 투명하게 읽음
  - `AppState(ready, error)` dataclass — init 상태만 보관
  - 시작 시 `get_api_key(None)` 선검증 (.env/환경변수, Streamlit secrets 불필요)
- **`models.py`** — Pydantic v2: `ChatMessage`/`ChatRequest`/`ChatResponse`/`HealthResponse`
  - Python 3.9 호환: `typing.Optional/List`, `typing_extensions.Literal` 사용
- **`main.py`** — FastAPI 앱
  - **lifespan** (deprecated `@app.on_event` 대신 `@asynccontextmanager`): `API_SKIP_INIT=1`이면 init 우회(테스트용), 아니면 `run_in_threadpool(run_init)`. init 실패해도 서버는 떠서 `/health`가 에러 보고.
  - **CORS**: `allow_origins=["*"]`, `allow_credentials=False` (dev용; F-2에서 조임)
  - **GET /health** → `{ready, error}`
  - **POST /chat** → `await run_in_threadpool(run_agent, q, history)` → `ChatResponse`. ready=False면 503.
  - **POST /stream** (SSE) → `sse-starlette` `EventSourceResponse` + `starlette.concurrency.iterate_in_threadpool`로 동기 제너레이터 → async 변환. 이벤트 이름 열거 없이 전부 통과 (question_type/tool_call/tool_result/structured_data/token/cov_revision/error/done). dict data는 `json.dumps(ensure_ascii=False)`.

### 동기 호출 → async 브리지
- `run_agent`/`stream_agent`는 **동기·블로킹** (LLM/FAISS/BM25). 이벤트 루프 보호 위해 둘 다 threadpool 경유.
- `/stream`은 `iterate_in_threadpool(sync_generator)`로 each `next()`를 워커 스레드에서 실행.

### requirements.txt 추가
- `fastapi>=0.110.0,<1.0`, `uvicorn>=0.27.0,<1.0`, `sse-starlette>=2.0.0,<3.0`, `httpx>=0.27.0,<1.0`(TestClient 의존)
- pydantic v2는 langchain 통해 이미 transitive

### 실행 (repo root에서)
```bash
cd ETF_RAG && uvicorn api.main:app --host 0.0.0.0 --port 8000   # 단일 워커
```
- repo root여야 `from src...`, `from config import...` 해석됨 (app.py와 동일). sys.path 해킹 불필요.

### 테스트 (`tests/test_api.py`, 6개)
- import 전 `os.environ["API_SKIP_INIT"]="1"` → 실제 DB 다운로드/임베딩 우회
- `api.main.run_agent`/`stream_agent` patch + `with TestClient(app)` (lifespan 트리거 위해 컨텍스트 매니저 필수)
- **sse-starlette 함정**: `AppStatus.should_exit_event`가 모듈 전역 → TestClient 매 테스트 새 루프 → "attached to a different loop" 에러. autouse fixture로 `AppStatus.should_exit_event = None` 리셋 (테스트마다 현재 루프에 재생성).
- 검증: /health ready, /chat 결과+history 전달, 빈 question 422, /stream 전이벤트 통과+한글 JSON 보존

### 검증 결과
- `pytest tests/test_api.py`: 6개 통과. 전체: **655개 통과** (649+6, 회귀 0)
- 수동 스모크 (실제 agent+OpenAI): /health 8s ready, /chat KODEX 200 실데이터 응답(gpt-4o-mini 라우팅), /stream 삼성전자 기술적분석 → question_type→tool_call→tool_result→structured_data(차트 base64)→token→done 전부 정상

### 알려진 한계 (F-1 허용, 문서화)
1. `token` 이벤트는 델타 아니라 **누적 전체 텍스트** (기존 chat.py 계약) → 클라이언트는 replace
2. `set_retriever` 프로세스 전역 → **단일 워커 전용**. `--workers N`이면 워커별 재init (ensure_db 스킵+FAISS 캐시로 비용 적음). 멀티워커는 후속 단계.
3. SSE 도중 클라이언트 끊김 → 워커 스레드의 stream_agent는 끝까지 실행 (Python 스레드 강제 취소 불가). 허용 가능한 누수.

### 다음 (Phase F-2~)
- F-1 잔여: WebSocket 엔드포인트, SQLite→PostgreSQL, JWT/OAuth2 인증, 유저별 관심종목/히스토리 저장
- F-2: KIS 실시간 (계좌 개설 — 신분증 필요, 보류 중), F-3: KoELECTRA 감성, F-4: Next.js 프론트, F-5: 배포

---

---

## Phase F-4a: Next.js 프론트엔드 골격 (2026-06-08)

### 배경
- F-1 백엔드 골격 직후, 백엔드를 눈으로 확인하고 end-to-end로 동작시키기 위해 프론트 착수.
- 임시 HTML 대신 처음부터 정식 Next.js (어차피 SaaS 본 프론트). **4단계(4a~4d)로 쪼개** 이번엔 4a만.
- 4a 범위: 스캐폴딩 + `/health` 게이트 + **비스트리밍 `/chat`** 채팅. (스트리밍/차트/멀티턴은 4b~4d)

### 환경
- create-next-app@latest → **Next 16.2.7 + React 19.2 + Tailwind v4** (계획은 Next15였으나 latest가 16으로 이동, 무방).
- Node v25.6.0에서 빌드/실행 정상 (SWC 폴백 불필요). Tailwind v4는 `@import "tailwindcss"` (config 파일 없음).
- **주의**: 스캐폴드가 `frontend/AGENTS.md`(+CLAUDE.md@import) 생성 — "Next 16은 breaking changes, node_modules/next/dist/docs/ 읽고 코딩하라" 경고. use-client/hooks/fetch는 안정 API라 그대로 사용 가능 확인.

### 위치 / CI
- `ETF_RAG/frontend/` (같은 git repo). git root는 `AI_agent/`.
- `.github/workflows/ci.yml`(root)이 `ETF_RAG/**` 변경 시 트리거 → `cd ETF_RAG && pytest tests/`만 실행. frontend/는 .py 0개라 pytest 수집 안 함 → **CI 무해** (프론트 PR에서도 파이썬 테스트만 돌고 통과).

### 신규 파일 (frontend/src/)
- **lib/types.ts**: 백엔드 계약 타입 (Role/QuestionType/ChatHistoryItem/ChatResponse/Health/UiMessage)
- **lib/api.ts**: `getHealth()`, `chatOnce(question, history)` — `NEXT_PUBLIC_API_BASE`(기본 localhost:8000). streamChat은 4b.
- **lib/labels.ts**: question_type → 한국어 라벨
- **components/ChatInput.tsx**: textarea + 전송, Enter 전송/Shift+Enter 줄바꿈, disabled 게이트
- **components/MessageList.tsx / ChatMessage.tsx**: role별 말풍선(4a 본문 plain text, markdown은 4b), 로딩 표시
- **app/page.tsx**: `"use client"` 상태 루프 — mount 시 `/health` 3초 폴링(ready까지 입력 비활성), 질문→chatOnce→답변, 에러 말풍선, 자동 스크롤. 4a는 `chat_history: null`(멀티턴 생략).
- **app/layout.tsx**: `lang="ko"` + 메타데이터
- **.env.example / README.md**: 실행법(uvicorn + npm run dev), Node 25 폴백 안내. `.gitignore`에 `!.env.example` 예외 추가.

### 검증
- `npm run build`: 타입/빌드 에러 0 (Turbopack, 3.8s 컴파일).
- e2e: 백엔드(uvicorn :8128) + 프론트(next dev :3000) 동시 기동 → 2초 내 둘 다 ready. 프론트 HTML에 한국어 UI 렌더. 브라우저와 동일한 `/chat` 호출(Origin: localhost:3000)로 삼성전자 PER 49.81배 실데이터 응답(gpt-4o-mini). CORS 통과.

### 커밋 (브랜치 phase-f-4a-frontend, phase-f-1에서 분기)
- `chore(frontend)`: Next.js 16 스캐폴딩
- `feat(frontend)`: F-4a 채팅 UI + health 게이트
- (문서 커밋 별도)

### 콜드스타트/응답 속도 측정 (2026-06-08)
- FastAPI 백엔드 콜드스타트: 로컬 init ~12초(캐시 있음). 질문당 /chat: 첫 ~12.7s, 이후 ~7.3s (LLM+도구 시간, 데이터로딩 아님).
- **1.7GB SQLite DB** — 클라우드 첫 부팅 시 GitHub Release에서 다운로드(수십초~1분+), 단 서버당 1회라 사용자 체감과 분리. FAISS/BM25는 디스크 캐시됨 → health 게이트가 가림.
- **사용자 체감 병목 = 질문당 7초** → 4b 스트리밍이 최우선(총시간 같아도 1~2초 내 첫 글자 → ChatGPT식 체감). 콜드스타트(1.7GB) 최적화는 Railway 이전 시점(영구 디스크). 상세: 메모리 project_ai_agent_ops_resilience.

---

## Phase F-4b: SSE 실시간 스트리밍 (2026-06-08)

4a의 비스트리밍 `/chat` → `/stream` SSE로 전환. ChatGPT식 실시간 토큰 타이핑 + 마크다운.

### 의존성 (frontend)
- `@microsoft/fetch-event-source@^2` — **POST SSE** (네이티브 EventSource는 GET only인데 /stream은 POST). SSE 프레이밍(event/data, `: ping` 주석 스킵)을 라이브러리가 처리.
- `react-markdown@^10` + `remark-gfm@^4` — 스트리밍 답변 마크다운/GFM 테이블 렌더.

### 변경
- **lib/api.ts `streamChat(question, history, cb)`**: fetchEventSource로 POST. onmessage에서 event별 분기(question_type/tool_call/tool_result/structured_data/token/cov_revision/error/done) → 콜백. **token data는 누적 전체 텍스트** → onToken에서 replace. `onerror`에서 **re-throw**(라이브러리 자동 재POST 방지). `openWhenHidden:true`(탭 백그라운드 유지). AbortController 반환.
- **lib/types.ts**: `StreamCallbacks`/`DonePayload`/`StructuredData`(comparison_table·technical_chart·portfolio_chart). `UiMessage`에 `structured`/`status`.
- **lib/labels.ts**: 14개 도구 한국어 라벨 `toolLabel()` (상태줄용).
- **ChatMessage**: assistant 본문 `react-markdown`+`remark-gfm`. 본문 없을 때 상태줄(현재 도구). user는 plain text 유지.
- **globals.css**: `.markdown-body` 스타일(헤딩/리스트/코드/테이블 가로스크롤/인용). dark-mode flip 제거 → 라이트 고정(말풍선 색 명시적이라 충돌 방지).
- **page.tsx**: streamChat 기반. user + **빈 assistant placeholder** push → 콜백마다 마지막 assistant 불변 갱신(`patchLastAssistant`). `onDone`에서 `done.answer`가 마지막 토큰보다 길면 우선(CoV 보정·fallback). `onStructuredData`는 `structured[]`에 수집(렌더는 4c).
- **MessageList**: 별도 로딩 버블 제거 — placeholder 상태줄이 대체.

### 검증
- `npm run build` 통과(타입 0). 백엔드 `/stream` 직접 검증: question_type → **token 41개** → done 순서, done.answer에 전체 답변. 프론트 dev 서버 200 + 번들에 streamChat/markdown 포함.
- 브라우저 SSE 소비(fetchEventSource)는 curl로 완전 재현 불가하나, 백엔드 SSE 스트리밍 + 빌드 컴파일 + 페이지 서빙으로 계약 검증.

### 커밋 (브랜치 phase-f-4b-streaming, main에서 분기)
- `chore(frontend)`: SSE/마크다운 의존성
- `feat(frontend)`: F-4b SSE 스트리밍 + 마크다운
- (문서 별도)

### 다음
- **4d**: 멀티턴(chat_history 전송), 에러 UI 개선, 모바일 반응형, localStorage, 후속질문 칩.

---

## Phase F-4c: structured_data 차트/비교표 렌더 (2026-06-08)

4b에서 수집만 하던 `message.structured[]`를 실제로 렌더. 백엔드 차트(base64 PNG)·비교표가 답변에 인라인 표시.

### 백엔드 structured_data 실제 형태 (curl로 확인)
- **technical_chart**: `{__type__, image_b64(~218KB PNG), name}` — 차트 1장 (가격+MA+볼린저 / RSI / 거래량+MACD)
- **portfolio_chart**: `{__type__, image_b64, names[]}` — wealth curve + drawdown
- **comparison_table**: `{__type__, items[2], comparison_chart_b64}` — items에 name/ticker/close/change_pct/return_*/per/pbr/eps/bps/market_cap/div/dps/asset_type/revenue/operating_margin/... + nav/deviation(ETF). asset_type으로 etf/stock 구분.

### 신규 파일 (frontend/src/components)
- **StructuredData.tsx**: `__type__` 스위치. 차트류 → base64 `<img>` (`data:image/png;base64,...`, **next/image 아님** — data URI 최적화 불가, eslint no-img-element 인라인 disable). comparison_table → ComparisonTable + 선택적 상대수익률 차트.
- **ComparisonTable.tsx**: items[]를 **항목별 2열로 전치**(행=지표, 열=종목). 값 있는 필드만 행 표시 → ETF(nav/괴리율)·주식(PER/PBR/재무) 자동 분기. 한국어 라벨 + 단위 포맷(조/억원, 배, %, 원).
- **ChatMessage**: assistant 메시지 본문 아래 `structured[]` 렌더 연결.
- **globals.css**: `.comparison-table` 스타일.

### 검증
- `npm run build` 통과. e2e: 백엔드 technical_chart structured_data 이벤트 1개 + 프론트 dev 컴파일/서빙(HTTP 200) 정상. (브라우저 DOM 렌더는 curl 완전검증 불가하나 빌드+SSE흐름+서빙으로 계약 검증.)

### 커밋 (브랜치 phase-f-4c-charts, main에서 분기)
- `feat(frontend)`: F-4c 차트/비교표 렌더 + (문서 별도)

### 다음
- 4d로 이어짐.

---

## Phase F-4d: 멀티턴 + 후속질문 + 모바일 + localStorage (2026-06-08)

프론트 채팅의 마지막 다듬기. **F-4 프론트 채팅 완성.**

### 변경 (frontend)
- **멀티턴**: handleSend에서 완료된 대화(content 있고 isError 아님)를 `chat_history`로 streamChat 전달. 백엔드는 최근 10턴 사용 → "그 회사 PER은?" 같은 대명사 참조 동작.
- **후속질문 칩** (`lib/followup.ts`): streamChat의 onToolCall로 `toolsUsed[]` 수집 + 질문에서 종목명 추출(하드코딩 목록) → `src/ui/chat.py:_get_followup_suggestions` 규칙 복제(최대 3개). 마지막 assistant 답변 아래 칩, 클릭 시 handleSend 재호출.
- **localStorage 영속** (`STORAGE_KEY="etfrag.messages.v1"`): mount 시 복원(hydrated 가드), 변경 시 저장. **structured(base64 차트)·status는 제외** — 이미지 200KB+라 ~5MB 쿼터 초과 방지, 텍스트 대화(role/content/questionType/model/followups)만. 차트는 재방문 시 사라지지만 텍스트 답변은 유지.
- **대화 초기화 버튼**: 헤더 우상단, setMessages([]) + localStorage.removeItem.
- **모바일 반응형**: max-w-3xl, `px-3 sm:px-4`, 헤더 부제 `hidden sm:block`, 입력바 `sticky bottom-0 bg-white`.

### 검증
- `npm run build` 통과. e2e: **멀티턴** chat_history로 대명사 참조 정답 확인 ("그 회사 PER은?" + 삼성전자 히스토리 → PER 49.81배). 프론트 컴파일/서빙(HTTP 200) 정상.

### 커밋 (브랜치 phase-f-4d-polish, main에서 분기)
- `feat(frontend)`: F-4d 멀티턴 + 후속질문 + 모바일 + localStorage + (문서 별도)

### Phase F-4 프론트 완성 — 다음 큰 단계
- **6탭 UI 이식**: 현재 프론트는 종합 채팅만. Streamlit의 기술/재무/비교/전망/섹터 탭은 추후 React로.
- **F-1 잔여**: WebSocket, SQLite→PostgreSQL, JWT/OAuth2 인증, 유저별 관심종목/히스토리 서버 저장.
- **F-2**: KIS 실시간(계좌 개설 — 신분증 필요로 보류 중). **F-3**: KoELECTRA 감성. **F-5**: Railway/Render 배포(콜드스타트·유휴정지 해소).

---

## Phase F: 5개 데이터 탭 REST API (2026-06-08)

프론트 탭 이식 전, 백엔드에 탭별 데이터 API 추가. Streamlit 탭(src/ui/tabs.py)이 호출하는 기존 동기 함수를 Streamlit 없이 래핑. **백엔드 먼저, 프론트 탭 페이지는 다음 단계.**

### 신규 파일 / 변경
- **api/deps.py**: `require_ready(request: Request)` FastAPI 의존성 — 라우터 공유 가드(503). 라우터는 app 참조가 없어 Request에서 app.state 추출.
- **api/models.py**: `TickerSearchResponse`, `ComparisonRequest`.
- **api/tabs.py** (신규): `APIRouter(prefix="/tabs", dependencies=[Depends(require_ready)])`, 7개 엔드포인트.
- **api/main.py**: `app.include_router(tabs_router)`.

### 엔드포인트 (전부 기존 함수 래핑, run_in_threadpool, None→404)
- GET `/tabs/technical?ticker&days` — get_technical_summary + generate_technical_chart
- GET `/tabs/financial?ticker&quarters` — DB_PATH.exists() 가드 + get_financial_data + chart
- POST `/tabs/comparison{tickers[2],days}` — comparison/valuation 차트 + 항목 데이터
- GET `/tabs/outlook?ticker&horizon` — summary+structured 조립 → build_price_outlook
- GET `/tabs/sector?sector?` — _build_sector_stats(복제) + overview/detail 차트
- GET `/tabs/tickers?q&limit` — get_available_tickers 부분매칭+cap
- GET `/tabs/tickers/resolve?q` — _find_structured_data

### 핵심 설계 결정
- **name 출처**: get_technical_summary는 name 키 없음 → `_find_structured_data(query)`로 ticker/name 먼저 해석 후 summary/chart 호출 (Streamlit 탭의 _resolve_ticker 패턴 복제).
- **여러 동기 호출은 sync 헬퍼로 묶어 run_in_threadpool 1회** (summary+chart, outlook 조립 등).
- **복잡 중첩 dict은 response_model=None** (dict 그대로 반환 — 14키 Pydantic 재모델링 ROI 낮음). 단순한 것만 thin model.
- **src/ui/tabs.py는 streamlit import → API에서 import 금지.** _build_sector_stats(~15줄, streamlit 무관)만 복제.
- 차트는 base64 str을 JSON 본문에 포함(218KB 등, 채팅 structured_data와 동일).

### 검증
- `pytest tests/test_api_tabs.py`: 15개. 전체 **670개**(655+15, 회귀 0).
- 실서버 스모크(uvicorn, 실데이터): resolve(삼성전자→005930,PER49.81), technical(11지표+218KB차트), outlook(composite0.709/B/3시나리오), sector(29섹터,전기·전자338종목), comparison(차트76KB+밸류25KB), financial(HTTP200), tickers(부분매칭). **단, curl URL에 한글 직접 넣으면 "Invalid HTTP request" → --data-urlencode 필요** (브라우저/프론트는 자동 인코딩하므로 무관).

### 커밋 (브랜치 phase-f-tabs-api, main에서 분기)
- `feat(api)`: require_ready+모델 / `feat(api)`: tabs 라우터 / `test(api)`: 15개 / (문서 별도)

### 다음
- 프론트 탭 페이지로 이어짐.

---

## Phase F: 프론트 탭 — 공통 인프라 + 기술적 분석 (2026-06-08)

`/tabs/*` API 위에 Next.js 탭 페이지 시작. **URL 라우트 방식**(App Router). 공통 인프라 + 첫 탭만, 나머지 4탭은 같은 패턴 반복.

### 변경 (frontend/src)
- **components/NavBar.tsx**: 6탭(채팅/기술/재무/비교/전망/섹터) URL 라우트 링크. `usePathname`로 활성 표시. layout.tsx 전역 적용 → 모든 페이지 상단 탭 스트립.
- **components/TickerSearch.tsx**: 디바운스(250ms) 자동완성 입력 → `searchTickers`(/tabs/tickers). "이름 (티커)" 정규식 파싱 → `onSelect{name,ticker,raw}`. 바깥 클릭 시 드롭다운 닫기.
- **lib/api.ts**: `searchTickers(q,limit)`, `getTechnical(ticker,days)`(404→null). **lib/types**: `TechnicalResponse`(summary는 Record<string,unknown> 느슨한 타입 — 복잡 중첩), `TickerSearchResponse`.
- **app/technical/page.tsx**: TickerSearch + 기간 버튼(6개월~5년) + 핵심지표 8칸(종가/추세/RSI/MACD/MA5/MA20/MA60/볼린저%B) + base64 차트. summary 중첩값은 `obj()`/`n()` 헬퍼로 안전 추출.

### 검증
- `npm run build` 통과(/technical 라우트 등록). e2e: 페이지 한국어 UI 렌더, 자동완성 API(삼성전자→ETF목록), 기술분석 API(삼성전자 RSI 63.3 + 218KB 차트), NavBar 전역 표시 확인.

### 커밋 (브랜치 phase-f-front-tabs, main에서 분기)
- `feat(frontend)`: 네비 + 자동완성 + 기술분석 탭 + (문서 별도)

### 다음
- 나머지 4탭으로 이어짐.

---

## Phase F: 프론트 탭 완성 — 재무/비교/전망/섹터 (2026-06-08)

기술분석 탭 패턴 반복으로 나머지 4탭 완성. **F-4 프론트 6탭(채팅+기술/재무/비교/전망/섹터) = Streamlit 기능 패리티 달성.**

### 변경 (frontend/src)
- **lib/api.ts**: `getFinancial(t,quarters)` / `postComparison([t1,t2],days)` / `getOutlook(t,horizon)` / `getSector(sector?)` — 전부 404→null. **lib/types**: FinancialResponse/ComparisonResponse/OutlookResponse(느슨)/SectorResponse(+SectorStat/FinancialRow).
- **components/ChartImage.tsx**: base64 PNG `<img>` 공통 컴포넌트(next/image 아님, eslint disable).
- **app/financial/page.tsx**: TickerSearch + 분기 재무 테이블(억원/영업이익률/매출YoY) + 실적 차트. (주식만 — ETF는 404)
- **app/comparison/page.tsx**: TickerSearch 2개(각 선택 시 둘 다 차면 비교) + ComparisonTable(채팅 컴포넌트 재사용) + 비교/밸류 차트.
- **app/outlook/page.tsx**: TickerSearch + horizon(1m/3m/6m/1y) + 종합점수/신뢰등급/현재가 + 4축 카드(기술/펀더멘털/통계/Prophet, key_factors) + 시나리오 3종(상승/중립/하락 확률·목표) + 리스크 + 면책.
- **app/sector/page.tsx**: mount 시 개요 자동 로드 + 업종 selectbox→상세 차트 + 섹터 요약표 상위20(등락률 빨강/파랑).

### 검증
- `npm run build` 통과(6라우트: /, /technical, /financial, /comparison, /outlook, /sector). e2e: 4페이지 한국어 렌더 + financial(삼성전자 8분기+차트)/sector(29섹터+차트) API 동작.

### 커밋 (브랜치 phase-f-front-tabs2, main에서 분기)
- `feat(frontend)`: 4탭 + (문서 별도)

### Phase F-4 완성 정리 — 다음 큰 단계
프론트가 Streamlit 6탭 기능을 모두 커버. 남은 Phase F:
- **F-5 배포(Railway/Render)**: 실제 URL + 콜드스타트·유휴정지 해소. 다음 우선순위 후보.
- **F-1 잔여**: 인증(JWT/소셜) + PostgreSQL + 유저별 저장 + WebSocket.
- **F-2 KIS 실시간**(신분증 보류), **F-3 KoELECTRA 감성**.

---

## Phase F-5: 도커화 + 배포 설정 (2026-06-08)

실제 URL 배포 준비. **설정/도커화 + 가이드만** (실제 배포는 사용자 직접 — 계정/비용). DB 현행 유지(Release 다운로드). 플랫폼 Railway 권장.

### 신규/변경 파일
- **api/main.py** (변경): CORS `allow_origins`를 `CORS_ORIGINS` env(쉼표 구분)로. 미설정 시 "*"(dev), "*"아닐 때만 credentials. 유일한 백엔드 코드 변경.
- **Dockerfile** (백엔드): python:3.11-slim + build-essential/cmake(prophet C++)/fonts-nanum(한글차트)/curl. requirements 캐시 레이어. config/src/api/scripts COPY(frontend/tests/eval 제외). HEALTHCHECK(start-period 360s). CMD 쉘형식 `${PORT}` 확장(앱이 PORT 안 읽음), 단일워커.
- **.dockerignore**: *.db(1.7GB 베이크 금지), faiss/bm25/collected 캐시, frontend/tests/eval 제외. **deploy/ fallback + src/data/*.py 소스는 유지**.
- **frontend/next.config.ts** (변경): `output:"standalone"` (Next16 확인: `.next/standalone/server.js` + static/public 수동복사).
- **frontend/Dockerfile**: 멀티스테이지(deps→build→runner node:20-alpine). NEXT_PUBLIC_API_BASE는 빌드타임 baked → build ARG. CMD `node server.js`.
- **frontend/.dockerignore**, **docker-compose.yml**(로컬 2서비스), **DEPLOY.md**(Railway 가이드).

### 핵심 설계 결정 / 함정
- **PORT를 앱이 안 읽음** → Dockerfile CMD 쉘형식 `${PORT:-8000}`.
- **NEXT_PUBLIC_API_BASE 빌드타임 baked** → 프론트는 백엔드 URL을 빌드 시 주입, URL 바뀌면 재빌드. 배포 순서: 백엔드 먼저→URL 확보→프론트 빌드.
- **⚠️ src/data 볼륨 마운트 금지** (탐색에서 발견): src/data는 순수 데이터가 아니라 **소스 패키지(database/technical/chart_generator/*.py) + git추적 deploy/ fallback** 포함 → 볼륨이 가려 import 깨짐. **영속은 ETF_DATA_DIR(/data 마운트) 권장 후속으로 DEPLOY.md에 문서화**(이번 미구현 — config/deps/vectorstore/retriever 다중 파일 주입 필요해 범위 제외).
- **단일 워커 전용** 재확인(set_retriever 전역).

### 검증
- pytest API(test_api + test_api_tabs) 21개 통과 — CORS 변경 회귀 0.
- frontend `npm run build`(standalone) 성공 — `.next/standalone/server.js` 생성, 6라우트.
- COPY 대상 존재 + .dockerignore가 deploy/ 안 막음 + compose 문법 OK 확인.
- **Docker daemon 미실행으로 이미지 실제 빌드는 미검증** — Dockerfile은 검증된 Next16 standalone 사양 + 정확한 시스템 의존성 기반. 사용자가 `docker build`로 최종 확인(prophet 컴파일 수분).

### 커밋 (브랜치 phase-f5-deploy, main에서 분기, 5개)
- CORS env / 백엔드 Dockerfile / 프론트 Dockerfile+standalone / compose / DEPLOY.md

### 다음
- F-1잔여 (A) 인증으로 이어짐.

---

## Phase F-1 잔여 (A): JWT 이메일 인증 백엔드 (2026-06-08)

유저별 저장(관심종목/대화이력)의 전제인 인증 추가. 3단계 중 **A(인증 백엔드)만** 이번 세션.
사용자 DB는 stock DB(read-only)와 **별개 엔진** — Postgres(prod)/sqlite(dev).

### 핵심 결정: 동기 SQLAlchemy (async 아님)
코드베이스가 100% 동기 → FastAPI가 `def`(non-async) 핸들러를 자동 threadpool 실행하므로 blocking Session OK. async SQLAlchemy(2번째 패러다임)는 기각. 신규 auth 핸들러 `def`, 기존 /chat·/stream은 `async def` 유지(혼용 OK).

### 신규/변경 파일
- **config.py**: `DATABASE_URL`(기본 sqlite ETF_RAG/etf_rag_users.db — stock DB와 다른 경로), `JWT_SECRET/ALGORITHM/EXPIRE_MINUTES`(dev 기본 시 경고).
- **api/db.py**(신규): 동기 create_engine(postgresql/sqlite 공통 API) + SessionLocal + Base + get_db + init_models(create_all 멱등).
- **api/models_db.py**(신규): User(email unique, password_hash, created_at). Python 3.9 호환(Mapped[Optional], datetime.now(timezone.utc)).
- **api/models.py**: Signup/Login/Token/UserResponse (EmailStr).
- **api/auth.py**(신규): `/auth/signup,login,me` + get_current_user(+optional은 C용). HTTPBearer.
- **api/main.py**: lifespan 맨 앞 init_models()(API_SKIP_INIT 무관) + include_router(auth).
- **.env.example/DEPLOY.md**: DATABASE_URL/JWT_SECRET 안내.

### ⚠️ 함정 (이번에 실제로 부딪힘)
- **passlib 1.7.4 + bcrypt 5.0 비호환**: passlib self-test가 72바이트 에러로 깨지고 `__about__` 못 읽음. → **passlib 버리고 bcrypt 직접 사용**(hashpw/checkpw, 72바이트 수동 절단). requirements도 `bcrypt>=4.0,<6`로.
- **Python 3.9**: `datetime.UTC` 없음→`datetime.now(timezone.utc)`, `Mapped[str|None]` 금지→`Mapped[Optional[str]]`.
- **sqlite :memory: 테스트**: 커넥션마다 별도 DB → StaticPool 단일 공유 커넥션 + get_db override 필요.
- JWT dev 시크릿이 짧아 InsecureKeyLengthWarning(프로덕션 긴 시크릿이면 무관).

### 검증
- pytest tests/test_auth.py 8개 통과. 전체 **678개**(670+8, 회귀 0).
- 실서버 스모크: signup→토큰, login→토큰, me(Bearer)→{id:1,email}, 토큰없음 401, 중복 400, 틀린비번 401 전부 정상.

### 커밋 (브랜치 phase-f1a-auth, main에서 분기, 5개)
의존성 / config / db+모델 / auth라우터+main / 테스트.

### 배포 영향
Railway: `DATABASE_URL=postgresql://...`(Postgres 플러그인) + `JWT_SECRET` 추가. init_models가 부팅 시 테이블 생성. etf_rag_users.db는 *.db로 gitignore/dockerignore 제외.

### 다음
- (B)로 이어짐.

---

## Phase F-1 잔여 (B): 유저별 저장 CRUD (2026-06-08)

A(인증) 위에 관심종목/대화이력 서버 저장 추가. 단순 형태(세션 구분 없는 append).

- **models_db.py**: `Watchlist`(user_id+ticker UniqueConstraint), `ChatHistory`(role/content/question_type/model, user+created 복합 인덱스). 둘 다 users FK.
- **models.py**: WatchlistResponse, ChatHistoryItemDB/Append/Response.
- **api/user_data.py**(신규): `APIRouter(prefix="/me")`, 전부 `get_current_user` 뒤, 동기 def.
  - GET/PUT/DELETE `/me/watchlist/{ticker}` — PUT 멱등(중복 무시), 응답은 현재 ticker 리스트.
  - GET/POST/DELETE `/me/history` — POST append(시간순), DELETE 204.
- **main.py**: include_router(user_data).
- 검증: tests/test_user_data.py 6개(add/list/remove/멱등/**유저격리**/인증401, history append/순서/clear/빈payload422). TestClient로 signup→token→CRUD = 실질 e2e. 전체 **684개**(+6).

### 커밋 (브랜치 phase-f1b-userdata, 3개)
모델+Pydantic / user_data 라우터+main / 테스트.

### 다음
- (C)로 이어짐.

---

## Phase F-1 잔여 (C): 프론트 인증 UI (2026-06-09)

A(인증 백엔드)+B(유저저장)에 프론트 연결. **로그인 선택제** — 비로그인도 전 기능 사용, 로그인 시 서버 동기화.

### 신규/변경 (frontend/src)
- **lib/auth.ts**(신규): 토큰 localStorage(`etfrag.token`), `authHeader()`, `signup/login/fetchMe`, 서버 대화이력 `getServerHistory/appendServerHistory/clearServerHistory`(/me/history).
- **lib/AuthContext.tsx**(신규): `useAuth()` — user/loading/login/signup/logout. mount 시 토큰→fetchMe 복원.
- **lib/api.ts**: chatOnce/streamChat에 `authHeader()` 스레딩(로그인 시 Bearer, 탭 API는 public이라 미적용).
- **app/login/page.tsx**(신규): 로그인↔회원가입 토글 폼, 에러, 성공 시 router.push("/").
- **layout.tsx**: AuthProvider로 감쌈.
- **NavBar**: 우측 인증 영역 — 비로그인 "로그인" 링크 / 로그인 시 이메일+로그아웃.
- **app/page.tsx**: 로그인 변화 시 서버 이력 로드(localStorage 위 덮어씀), onDone에서 로그인 시 user+assistant append, handleReset이 로그인 시 서버도 clear.

### 검증
- `npm run build` 통과(/login 라우트 추가, 10라우트). e2e(백엔드+프론트 기동): /login 렌더, signup→token→me(c@test.com), /me/history append(201)→get(2개) 정상. 프론트가 하는 호출 전부 통과.

### 커밋 (브랜치 phase-f1c-frontend-auth, 3개)
lib(auth/context/api) / 로그인UI+NavBar+layout / 채팅 서버영속.

### Phase F-1 완료
인증(A) + 유저저장(B) + 프론트(C) 다 됨. SaaS 코어 완성 — 이제 **로그인하면 기기 넘어 대화 유지**.

### 다음
- 관심종목 UI로 이어짐.

## 관심종목(watchlist) 프론트 UI (2026-06-09)

백엔드 `/me/watchlist`(B에서 준비됨)를 프론트 연결. 로그인 시에만 동작.
- **lib/auth.ts**: getWatchlist/addWatchlist/removeWatchlist.
- **lib/useWatchlist.ts**: 로그인 변화 시 서버 로드 + **낙관적 토글**(즉시 UI 반영 → 서버 응답 보정).
- **WatchlistStar**: 종목 ⭐ 토글 — 기술적 분석 탭 종목명 옆. **WatchlistBar**: 채팅 홈 상단 칩 → 클릭 시 `/technical?ticker=`.
- **technical/page**: `?ticker=` 쿼리 진입 시 자동 조회(mount, `window.location.search` — useSearchParams Suspense 회피).
- 검증: build(10라우트), e2e PUT/GET/DELETE 005930·000660 정상.
- 미구현: 다른 탭(재무/전망 등) ⭐ 미배치(기술탭만). 필요 시 후속.

### 다음 (남은 것)
- PWA로 이어짐.

## PWA — 설치형 (비용 0) (2026-06-09)

사용자 합의대로 "앱처럼 홈화면 설치" PWA 추가(앱스토어·계정 불필요). Next 16 docs 확인 후 구현.
- **app/manifest.ts**: `MetadataRoute.Manifest` — name/short_name/`display:standalone`/theme #2563eb/아이콘(192·512·maskable).
- **public/icons/icon-{192,512}.png**: 상승차트+"투자AI" 모노그램(PIL 생성, .venv).
- **public/sw.js**: 최소 SW — **same-origin GET만** network-first+캐시 fallback. **POST/SSE·백엔드 API(타 오리진)는 미처리**(동적 데이터 캐시 방지 — 중요).
- **components/ServiceWorkerRegister**: `NODE_ENV==="production"`에서만 `/sw.js` 등록(dev HMR 충돌 방지).
- **layout**: manifest/appleWebApp/icons 메타 + `viewport.themeColor` + SW 등록 컴포넌트.
- 검증: build(/manifest.webmanifest 라우트), `npm start`로 manifest/sw.js/아이콘 200 + HTML head에 manifest·theme-color·apple-web-app 메타 주입 확인.
- **푸시 알림은 미구현**(VAPID 키 + 서버 푸시 인프라 필요) → 후속. 이번은 설치형 PWA만.

### 다음 (남은 것)
- 실제 배포로 이어짐.

## 🚀 실제 Railway 배포 성공 (2026-06-09)

DEPLOY.md 기반으로 사용자가 직접 Railway에 배포(클로드는 단계별 안내 + 실패 진단). **실제 동작 확인 — 채팅/탭 됨.**

**라이브 URL** (무료 trial $5/30일):
- 프론트: https://radiant-abundance-production-bdf0.up.railway.app
- 백엔드: https://aiagent-production-75ca.up.railway.app (`/health`→ready:true)

**배포 구성** (한 Railway 프로젝트, 2서비스, 같은 repo m2222n/AI_agent):
- 백엔드 서비스: Root Dir `ETF_RAG`, Dockerfile 자동인식, 도메인 포트 8080.
  env: OPENAI_API_KEY, JWT_SECRET, CORS_ORIGINS(=프론트 URL). DB는 첫 부팅 시 Release에서 1.7GB 다운로드(영구볼륨 미설정 → 재배포마다 재다운로드, 현재 감수).
- 프론트 서비스: Root Dir `ETF_RAG/frontend`, Dockerfile 자동인식, 도메인 포트 8080.
  build ARG/env: NEXT_PUBLIC_API_BASE(=백엔드 URL, 빌드타임 baked).

**배포 중 실제로 부딪힌 함정 (다음에 반복 방지):**
1. **fc-cache: not found** → 백엔드 Dockerfile이 `fc-cache -f` 호출하는데 slim 이미지에 fontconfig 없음. `fontconfig` apt 추가로 수정(PR #37, fix-dockerfile-fccache).
2. **Root Directory 필수** → Railway는 repo 루트에서 빌드 시도 → "Add Root Directory"로 백엔드 `ETF_RAG`, 프론트 `ETF_RAG/frontend` 지정해야 Dockerfile 인식. 안 하면 빌드 ~2초만에 실패.
3. **포트 8080 (3000 아님)** → 프론트 Dockerfile `ENV PORT=3000`이지만 **Railway가 $PORT=8080 주입 → Next standalone server.js가 8080 listen**. 도메인 Generate 시 포트를 3000으로 하면 502(라우터3000↔앱8080 불일치). **도메인 포트를 8080으로** 맞춰야 함. 백엔드도 동일(8080).
4. **도메인 직후 잠깐 502** → 라우팅 붙는 데 시간. CORS env 추가 시 백엔드 재배포(DB 재다운로드)로 잠시 502 후 ready.
5. GitHub 2FA로 Railway 가입 → Configure GitHub App에서 repo 권한 부여 필요(처음 "No repositories found").

**아키텍처 메모**: 백엔드 단일 워커(set_retriever 전역). DEPLOY.md의 ETF_DATA_DIR 영구볼륨은 **미적용**(콜드스타트마다 DB 재다운로드 감수 — 사용자 트래픽 적어 OK, 필요시 후속).

### 다음 (남은 것)
- 아래 기능 격차 체크리스트 + F-2 KIS/푸시/유료전환.

## SaaS ↔ Streamlit 기능 격차 체크리스트 (2026-06-10)

사용자가 "Streamlit에 있는데 SaaS에 빠진 것 동일 구현" 요청 → Streamlit UI(src/ui/, 167개 기능) 전수 대조. **우선순위대로 한 벌씩** 진행 합의. 비로그인도 전 기능(로그인 선택제).

**[완료] 채팅 보강 (2026-06-10):**
- ✅ 동적 추천질문(빈 채팅) — `/tabs/movers`(급등/급락/거래대금 TOP) + ExampleQuestions. 데이터 없으면 하드코딩 fallback.
- ✅ 피드백 👍/👎+부정사유 — `/feedback`(익명/로그인) + FeedbackButtons.
- ✅ 에러 재시도 버튼 — 마지막 user 질문 재전송.
- ⏭️ 긴 답변 섹션 접기(expander) — 생략(react-markdown 헤더로 충분, 저가치).
- ⏭️ 기능 카드 그리드(홈) — 생략(NavBar 탭으로 대체됨).

**[완료] 사이드바 신설 (2026-06-10):** `/tabs/overview`(데이터현황+ETF/주식 거래대금TOP+섹터) + Sidebar(데스크톱 좌측, 종목검색, 클릭→기술분석, 투자유의). ⏭️섹터필터/방문자카운터/모바일드로어는 후속. → 섹터필터·방문자 6-10 완료, **모바일 드로워 6-12 완료(아래 Phase F-mobile)**.
**[완료] 기술 분석 탭 보강 (2026-06-10):** `/tabs/intraday`(장중 15분봉) + 11지표 전부(MA120/스토캐스틱/CCI/ADX/일목/OBV/ATR 추가, 모멘텀·추세 2단) + 골든/데드크로스(🟢🔴) + 장중차트 버튼.

**[완료] 비교 탭 보강 (2026-06-10):** ComparisonTable returns 버그 수정(중첩 `returns["1w/1m/3m/1y"]` — 기존 flat key라 항상 "-") + 5기간 수익률 행(1주/1개월/3개월/1년) + 최근 분기 실적 비교표(`getFinancial` 2종목 병렬→FinancialCompare: 매출/영업이익/순이익/마진/YoY). 수익률 막대차트는 백엔드 `comparison_chart_b64`(상대수익률 시계열)로 이미 커버.

**[완료] 재무 탭 조회 기간 선택 (2026-06-10):** 1년/2년/3년/5년(4/8/12/20분기) 세그먼트 버튼 → 선택 시 `getFinancial(ticker, quarters)` 재조회. 종목·기간 state 분리(기간 변경해도 종목 유지). 백엔드 `quarters` 1~200 허용이라 변경 불필요.

**[완료] 전망 탭 Prophet/통계 축 보강 (2026-06-10):** 통계·Prophet 축은 `predicted_return`/`confidence_interval`/`trend` 형태라 기존 `signal`+`key_factors` 렌더로는 **빈 카드**였음(=Prophet 미강조의 실제 원인). `forecastView()` 추가로 예측 수익률·신뢰구간·추세 렌더 + Prophet 카드 보라색 강조(📈). available=false면 "데이터 부족" 표시.

**[완료] 데이터 범위 안내문 (2026-06-10):** `DataRangeNote` 공통 컴포넌트(일별 시세 2014년 4월부터 보유 + 종목별 상장일 차이 + 면책) → 5개 분석 탭(기술/재무/비교/전망/섹터) 하단에 배치. 전망 탭은 기존 중복 면책 문구를 이 컴포넌트로 통합. **탭 간 네비**는 상단 NavBar가 이미 전 탭 전환 제공 → 컨텍스트 점프 버튼은 가치 낮아 보류(종목 state cross-page 전달 복잡도 대비).

**[2차 대조] (2026-06-10):** 첫 인벤토리 누락분 — Explore 2개로 Streamlit↔SaaS 재대조 결과 4건 추가 발견: (1) 방문자 카운터(Streamlit 사이드바엔 있으나 SaaS 없음), (2) 비교 탭 기간 선택(Streamlit selectbox, SaaS 고정 120일), (3) 기술 탭 10년 옵션 누락(Streamlit 5개 vs SaaS 4개), (4) 사이드바 ETF/주식 분리+업종필터. 사용자 요청으로 4건 전부 구현 진행.

**[완료] 기간 선택 보강 (2026-06-10):** 기술 탭 10년(2500일) 옵션 추가 + 비교 탭 기간 선택(6개월~10년) 신설(`days` state→`postComparison(tickers, days)`, 종목 둘 다 선택 시 기간 변경 재조회). 백엔드 technical/comparison 모두 `days` le=2500 이미 허용.

**[완료] 방문자 카운터 (2026-06-10):** 기존 `src/data/visitor.py`(Supabase REST, Streamlit과 공유)를 백엔드에서 재사용 → `POST/GET /stats/visit`(VisitorResponse{daily,total}, record_visit/get_visitor_counts를 threadpool 실행). 프론트 `getVisitor(record)` + Sidebar 표시(👤 오늘/누적, total>0일 때만). **세션당 1회만 POST**(sessionStorage `etfrag.visited`), 이후 GET. Supabase 미설정 시 (0,0)→숨김. SUPABASE_URL/KEY를 .env.example + DEPLOY.md에 추가(Railway 백엔드 env 등록 필요). 테스트 +2(test_api.py).

**[완료] 사이드바 업종 필터 (2026-06-10):** 주식 탭에 업종 드롭다운(`data.sectors`) — 선택 시 `/tabs/overview?sector=` 재조회. 백엔드 `_overview_blocking(top, sector)` — sector 지정 시 **전체 종목 목록**에서 해당 업종 거래대금 TOP(top-20 내 필터 아님). ETF/주식 탭 분리는 이미 존재. lint(setState-in-effect) 회피: 동기 reset을 onChange 핸들러로 이동. 테스트 +1(test_api_tabs). → **2차 대조 4건 전부 해소, Streamlit 패리티 완료.**

**[완료] 방문자 카운터 라이브 검증 (2026-06-10):** Railway 백엔드(AI_agent 서비스, `aiagent-production-75ca`) Variables에 SUPABASE_URL/KEY 등록 → Deploy → `GET /stats/visit` = `{"daily":16,"total":148}` 확인(Supabase 연결 성공). **함정**: ①변수 추가만으론 미적용 — "Apply changes → Deploy" 눌러야 재배포됨(누르기 전엔 구버전이라 0,0). ②Railway Raw Editor의 ENV 형식은 값의 `"..."`를 자동 strip하므로 따옴표 둬도 무방(기존 OPENAI_API_KEY도 동일). Supabase 키는 `sb_publishable_...`(anon/공개키).

**[KIS 계좌 개설] (2026-06-10):** 한국투자증권 **계좌 개설 완료**. 다음 단계 = KIS Developers 앱 등록 → appkey/appsecret 발급 → F-2 실시간 시세 연동. (메모리: project_ai_agent_saas_roadmap.md의 KIS 항목 참조)

**참고**: Streamlit 전수 인벤토리는 이 세션 탐색 결과(167개).

### 다음
- **F-2 KIS 실시간** 착수 가능(계좌 개설 완료 2026-06-10) → KIS Developers 앱 등록·API 키 발급부터. **푸시**(VAPID), 유료 전환($5/월~), 블로그 9편.

---

## Phase F-2: KIS Open API 실시간 현재가 연동 (REST) (2026-06-12, PR #50)

계좌 개설(6-10)에 이어 사용자가 **KIS Developers 앱 등록 + API 키 발급 완료**(`.env`에 KIS_APP_KEY/SECRET/ACCOUNT_NO/ENV 설정됨). 이번엔 **REST 현재가 + 코드/테스트만** (WebSocket·호가·체결은 후속, 프론트 노출/Railway env 등록도 후속).

### 설계: KIS 우선 → yfinance fallback
- 기존 `realtime.py`는 yfinance(15분 지연)뿐 → KIS(실시간)를 우선 시도, 비활성/실패 시 yfinance로 자동 fallback. **realtime 표준 스키마**(price/prev_close/change/change_pct/volume/timestamp/source) 그대로 반환해 상위 코드(도구·UI) 변경 최소화.
- 활성 조건: `KIS_APP_KEY` + `KIS_APP_SECRET` 둘 다 존재(`config.KIS["enabled"]`). 미설정 시 아무 동작 변화 없음(yfinance 그대로).

### 신규/변경
- **config.py**: `KIS` dict — enabled(키 2종 존재), app_key/secret, env(real|vps), **base_url 자동 선택**(real=openapi:9443 / vps=openapivts:29443), timeout 5s, token_margin 600s. `.env.example`에 KIS 4종 안내.
- **src/data/kis_client.py**(신규):
  - `_get_access_token(force)`: OAuth2 `/oauth2/tokenP`(grant_type=client_credentials). **인메모리+디스크 캐시**(`~/.cache/etf_rag/kis_token.json`) + margin 안이면 선제 갱신. **KIS 토큰 재발급 분당 1회 제한**을 디스크 캐시로 회피(프로세스 재시작·멀티프로세스 생존). threading.Lock.
  - `get_current_price(ticker, cache_ttl)`: `GET /uapi/domestic-stock/v1/quotations/inquire-price`, **tr_id=FHKST01010100**, headers(authorization Bearer/appkey/appsecret/tr_id), params(fid_cond_mrkt_div_code=**J**, fid_input_iscd=티커). rt_cd!="0"이거나 HTTP 오류면 None. 5분 인메모리 캐시.
  - `_parse_price_output()`: stck_prpr(현재가)/stck_sdpr(전일종가)/prdy_vrss(전일대비)/prdy_ctrt(등락률)/acml_vol(거래량). **prdy_vrss_sign 4(하한)·5(하락)이면 change/change_pct 음수 보정**.
  - `is_enabled()`, `clear_cache()`.
- **src/data/realtime.py**: `get_realtime_price`에 KIS 우선 분기 추가(`kis_client.is_enabled()` → `get_current_price()` 성공 시 반환, 실패 시 아래 yfinance로).
- **src/llm/tools/analysis.py**: 출처 표기 source 분기 — "한국투자증권 실시간 시세" / "yfinance 15분 지연 데이터".

### ⚠️ 함정 (이번에 실제로 부딪힘)
- **기존 test_realtime.py가 라이브 KIS 호출**: yfinance만 mock하고 KIS는 안 막아서, 실 `.env`에 KIS 키가 있으니 `is_enabled()`=True → 테스트가 진짜 KIS API를 때림(price 134595 같은 실값 반환 → mock 기대값과 불일치로 4개 실패). **수정**: yfinance 전용 테스트 4개에 `patch("src.data.kis_client.is_enabled", return_value=False)` 추가 → 라이브 호출 차단 + 의도(yfinance 경로) 명확화.
- KIS는 **6자리 종목코드만**(시장구분 J로 ETF/주식/ETN 공통) — yfinance의 .KS/.KQ 변환 불필요.

### 테스트 (tests/test_kis_client.py, 22개)
- 활성화 2 / 토큰(발급·인메모리캐시·만료재발급·디스크생존·post오류·필드누락) 7 / 파싱(상승·하락부호·0가·누락) 4 / 현재가(비활성·성공+tr_id검증·캐시히트·rt_cd오류·HTTP오류·토큰실패) 7 / realtime 통합(KIS우선·yfinance fallback·KIS비활성) 3.
- autouse fixture로 디스크 토큰 캐시를 tmp_path로 격리(테스트 간 누수 방지).
- 전체 **671 pass**(로컬 fastapi 미설치로 test_api/api_tabs/auth/user_data 4파일 제외 — CI는 전체 실행).

### 라이브 검증 (2026-06-12 장중, 실 .env 키)
- `_get_access_token()` 토큰 발급 OK(디스크 캐시 파일 생성 확인).
- 삼성전자(005930)·KODEX 200(069500) `get_current_price()` 실시간 현재가 정상(source=kis).
- LangGraph `get_realtime_price` 도구 end-to-end → "한국투자증권 실시간 시세" 출력.

### 커밋 (브랜치 phase-f2-kis-realtime, main에서 분기, 2개)
- `feat(kis)`: KIS 현재가 REST 클라이언트 + config / `feat(kis)`: realtime KIS 우선→yfinance fallback + 테스트 22개.

### 다음
- **배포 시**: Railway 백엔드 env에 KIS_APP_KEY/SECRET/ENV 등록(선택 — 미등록 시 yfinance fallback, 디스크 토큰 캐시는 컨테이너 재시작 시 사라지나 24h 유효라 재발급 부담 적음).
- **후속 코드**: WebSocket 실시간 스트리밍(체결 구독·토큰 자동 갱신), 호가 10단계, 프론트/사이드바 KIS 시세 노출. **F-3 KoELECTRA 감성**, 푸시(VAPID), 유료 전환.

---

## Phase F-mobile: 모바일 사이드바 드로워 + 데이터 탭 반응형 (2026-06-12, PR #51)

사용자 "모바일에서 PC랑 다른 거 해결됐나?" 지적으로 점검. **핵심 격차 발견**: SaaS 프론트 사이드바가 `lg:block`(1024px+)이라 **모바일/태블릿에서 통째로 사라짐** → 데이터현황·ETF/주식 거래대금TOP·업종필터·종목검색→기술분석점프·방문자카운터를 모바일에서 전혀 못 씀. (Streamlit은 모바일 사이드바 동작 → SaaS만 빠진 부분.)

**수정 (PR #51, 커밋 2개)**:
- **드로워**: `Sidebar`에 open/onClose prop. 데스크톱(lg+)은 기존 고정 aside, 모바일은 ☰→좌측 슬라이드 오버레이(배경 딤 클릭/✕/종목선택 시 닫기). 내부 컨텐츠는 `content` 프래그먼트로 추출해 양쪽 재사용.
- `NavBar` ☰ 햄버거(lg:hidden)+onMenuClick. **`ChromeShell`(신규 client 컴포넌트)** — NavBar+Sidebar+본문 감싸고 드로워 open state 보유(서버 layout.tsx에서 클라이언트 상태 분리). layout.tsx는 `<ChromeShell>{children}</ChromeShell>`로 위임.
- **데이터 탭 반응형**: 전망 시나리오 카드 `grid-cols-3`→`grid-cols-1 sm:grid-cols-3`(모바일 스택), 전망/재무 기간버튼 `flex flex-wrap`, 기술 지표카드 `max-[380px]:grid-cols-1`.

**점검 방법**: Explore 에이전트로 5개 탭 페이지 전수 점검 → 표는 이미 `overflow-x-auto`, 차트는 `w-full`로 양호 확인(수정 불필요). 깨지는 건 위 그리드/줄바꿈 4곳 + 사이드바뿐.

**검증**: `npm run build` 통과(9라우트). prod 서버 스모크 — `/` HTML에 ☰(lg:hidden)+데스크톱 aside(lg:block) 동시 존재, 탭 200. 드로워 오버레이는 client open state라 SSR 미출현(정상). CI green.

**참고**: Streamlit 쪽 모바일 CSS(2026-04-23 `styles.py` 768/480 breakpoint)와 **별개** — 이번은 SaaS Next.js 프론트. 두 앱 다 모바일 대응 완료.

### 다음
- WebSocket 실시간(F-2 후속), Railway KIS env 등록, 푸시(VAPID), 유료 전환, 블로그 9편.

---

## Phase F-2 프론트 노출: 기술 탭 실시간 시세 카드 (2026-06-12, PR #52)

PR #50(KIS REST 현재가)을 SaaS 프론트에 실제로 보이게 함. 사용자 "하나씩" 큐의 첫 작업.

**백엔드 `GET /tabs/price?ticker=`**:
- 장중: `realtime.get_realtime_price`(KIS 우선→yfinance 15분 지연). 장 외/실시간 실패: 수집 종가 fallback(`source=close`) → **항상 시세 반환**.
- `PriceResponse`(price/prev_close/change/change_pct/volume/**source**(kis|yfinance|close)/**is_live**/**market_open**/timestamp). `_price_blocking`: `_find_structured_data`로 종목+asset_type 해석 후 분기. realtime 함수는 `_price_blocking` 안에서 로컬 import → 테스트는 `src.data.realtime.*`를 patch.
- 테스트 4개(KIS 실시간/장외 종가/실시간 실패 fallback/404). **api_tabs 24 pass**(ETF_RAG/.venv에 fastapi 있음 — 로컬 실행 가능).

**프론트 기술 탭 시세 카드**:
- `getPrice()` + `PriceData` 타입.
- `PriceCard`(신규): 현재가·등락(상승 빨강/하락 파랑) + **source 배지**(🔴 실시간 KIS / 🟡 15분 지연 yfinance / 종가) + 거래량·시각. **장중 30초 폴링 자동 갱신**, `!market_open` 감지 시 폴링 중단. 종목 헤더 아래 배치.

**검증**: 백엔드 24 pass, 프론트 build 통과. **라이브 양쪽 경로 확인** — 장중(12:38 KST) source=kis 실시간 / 장 마감(19:34 KST) source=close·is_live=false·날짜 포맷 정상. CI green.

**설계 메모**: 사이드바 종목 목록 실시간화는 N콜 부담이라 보류(단일 종목 상세=기술 탭만 실시간). 배포 시 Railway 백엔드 KIS env 등록하면 라이브도 실시간(미등록 시 yfinance/종가).

### 다음
- (남은 "하나씩" 큐) KIS 호가 10단계 → WebSocket 실시간 → 푸시(VAPID) → 유료 전환. + Railway KIS env 등록(사용자), 블로그 9편.

---

## Phase F-2: KIS 호가 10단계 (2026-06-12, PR #53)

"하나씩" 큐 2번째. 현재가(#50/#52)와 동일 패턴 — REST 조회→백엔드→프론트.

**kis_client `get_orderbook(ticker)`**: `FHKST01010200`, `/uapi/.../inquire-asking-price-exp-ccn`, 시장구분 J. **output1**(호가정보; output2는 예상체결)에서 askp/bidp 1~10 가격 + askp_rsqn/bidp_rsqn 잔량 + total_askp_rsqn/total_bidp_rsqn 파싱 → `{asks[10],bids[10],total_ask_qty,total_bid_qty}`. **5초 캐시**(호가는 빨리 변함). 전부 0이면 None. 기존 토큰/캐시/Lock 인프라 재사용(get_current_price와 병렬 구조, _orderbook_cache 별도).

**백엔드 `GET /tabs/orderbook?ticker=`**: `_orderbook_blocking`(종목 해석→KIS 조회). **호가는 KIS만 제공(yfinance 미지원) → fallback 없음** — 미연동/장외/실패 시 404. OrderbookResponse/OrderbookLevel.

**프론트 OrderbookCard**: 매도호가(파랑, 위, API 1단계=최저가라 reverse해서 고가 위로)/매수호가(빨강, 아래) 10단계 + 잔량 비례 막대 + 총잔량. **5초 자동 갱신**, null이면(KIS 미연동/장외) **카드 숨김**. 기술 탭 PriceCard 아래.

**검증**: 백엔드 82 pass(kis_client +8: 파싱 3·조회 5, api_tabs +4). 프론트 build 통과. **라이브**: 005930 asks 322,500(11.3만주)/bids 322,000(5만주)/총잔량 정상. **발견**: KIS는 장 외에도 최근(종가) 호가 스냅샷을 반환 → OrderbookCard가 장외에도 표시됨(의도대로 동작, 무해).

### 다음
- (남은 "하나씩" 큐) KIS WebSocket 실시간 스트리밍 → 푸시(VAPID) → 유료 전환. + Railway KIS env 등록(사용자), 블로그 9편.

---

## Phase F-2: KIS WebSocket 실시간 체결 (2026-06-15, PR #54)

"하나씩" 큐 3번째 — 체결 틱 실시간. REST 폴링(#52, 30초)과 달리 체결 단위 즉시. **온디맨드 구독**(사용자 합의): 종목 볼 때만 KIS WS 연결·구독, 떠나면 해제.

**`src/data/kis_ws.py`(신규) — KisWsManager 싱글턴**:
- approval_key 발급(`{base_url}/oauth2/Approval`, body `grant_type/appkey/`**`secretkey`** — ⚠️ REST 토큰의 `appsecret`과 필드명 다름! 이거 틀리면 발급 실패). REST 토큰과 별개.
- WS URL `ws://ops.koreainvestment.com:21000`(real)/`:31000`(vps). **프로세스당 단일 연결** 공유.
- 종목별 **refcount 구독**(`_subscribers: {ticker: set[Queue]}`) — 같은 종목 N구독 시 KIS 등록 send 1회, 마지막 해제 시 해제 send + 전체 0이면 연결 종료.
- 수신 프레임: `data[0]`이 '0'/'1'이면 실시간(`0|H0STCNT0|<count>|<46필드^...>`), 아니면 JSON(구독응답/PINGPONG→pong). H0STCNT0 체결 파싱(46필드/레코드: 0=코드 1=시간 2=현재가 3=부호 4=전일대비 5=등락률 13=누적거래량, sign 4·5면 음수보정). H0STCNT0은 **암호화 안 됨**(H0STCNI0 통보만 AES) → 복호화 불필요.
- 구독자 `asyncio.Queue(maxsize=100)` broadcast(느린 구독자 드롭). 첫 구독 시 최신 틱 즉시 1건.

**백엔드 `GET /tabs/price/stream`(SSE)**: `_find_structured_data`로 코드 해석→`mgr.subscribe`→tick을 SSE `tick` 이벤트로 push, `request.is_disconnected()`로 끊김 감지→`unsubscribe`. subscribe None(KIS 미연동/연결실패)이면 `unavailable` 1건 후 종료. 15초 timeout마다 `ping` keep-alive. (sse-starlette EventSourceResponse, native async source — threadpool 불필요.)

**프론트**: `streamPrice()`(fetchEventSource, tick/unavailable 콜백, AbortController) + PriceCard 개편 — REST 1회로 기준값(prev_close) 확보 → SSE 틱으로 price/change 실시간 갱신(배지 "🔴 실시간 (KIS)" + animate-pulse). `unavailable`/오류 시 기존 **REST 30초 폴링 fallback**. cleanup에서 abort→백엔드 unsubscribe 트리거.

**함정/결정**:
- **pytest-asyncio 미설치**(repo 전체 미사용) → 새 의존성 추가 대신 테스트에서 `asyncio.run` 대신 **전용 new_event_loop + run_until_complete + 끝나면 set_event_loop(new)**로 구동. Python 3.9의 `asyncio.run`이 현재 루프를 None으로 남겨 다음 테스트 setup이 `get_event_loop()`에서 깨지는 문제 회피.
- `_connect`에서 `get_event_loop()` 금지 → `get_running_loop()`(3.9 호환).
- **`websockets`를 requirements에 명시**(기존 yfinance transitive → 직접 의존이므로).
- 단일 워커 전제 유지(set_retriever 전역과 동일) — WS 매니저도 프로세스 싱글턴.

**검증**: 전체 **741 pass**(kis_ws 9: 파서 4+매니저 5, api_tabs price_stream unavailable 1). 프론트 build 통과. **라이브(월 11:12 KST 장중)**: 005930 체결 틱 실시간 수신(336,500→336,250원 + change/거래량/시각) + 구독 해제 시 WS 연결 정상 종료(`_ws=None`).

### 다음
- (남은 "하나씩" 큐) 푸시 알림(VAPID, 급등/급락/목표가) → 유료 전환. + Railway 백엔드 KIS env 등록(사용자) 시 라이브 실시간(미등록 시 REST fallback), 블로그 9편.

---

## Phase F: 웹 푸시 구독 인프라 (2026-06-15, PR #55)

"하나씩" 큐 4번째 — 푸시 알림. **두 PR로 분할** 중 **A(구독 인프라)**. 범위 합의: 구독+관심종목 일일 알림(자동 발송은 B).

**구조**: 웹 푸시 = ①구독(브라우저→SW PushSubscription→DB 저장) ②발송(트리거→서버 push). 트리거 소스는 **GitHub Actions 일일 수집**(상시 서버 스케줄러 없음 — Railway 단일워커) → 장 마감 후 1회. 구독은 **로그인 유저별**(user_id, 관심종목 알림 대상이라).

**백엔드**:
- `scripts/gen_vapid_keys.py`: VAPID 키쌍 생성(public = applicationServerKey용 raw uncompressed point b64url, private = raw b64url). 1회 고정 — 키 바꾸면 기존 구독 전부 무효.
- `config.VAPID`(public/private/subject, 키 2종 있으면 enabled). requirements `pywebpush>=2`(py-vapid/http-ece/cryptography 끌려옴).
- `models_db.PushSubscription`(user_id FK + endpoint **unique** + p256dh/auth).
- `api/push.py`: `GET /push/vapid-public-key`(공개, 인증X) + `PUT /push/subscribe`(endpoint 기준 upsert 멱등) + `POST /push/unsubscribe`(유저 본인 endpoint만) + `POST /push/test`(내 구독 발송, VAPID 미설정 시 503). **`send_push`/`send_push_to_user` 헬퍼**(WebPushException 410/404 → `_SubscriptionGone` → DB 삭제) — **PR-B 자동발송에서 재사용**. VAPID 미설정 시 발송 graceful no-op.
- main.py include_router(push).

**프론트**:
- `sw.js`: `push` 핸들러(event.data.json()→showNotification{title,body,icon,data.url}) + `notificationclick`(기존 창 focus+navigate / 없으면 openWindow).
- `lib/push.ts`: getVapidInfo + pushSupported + subscribePush(Notification.requestPermission→pushManager.subscribe(applicationServerKey=urlBase64ToUint8Array)→백엔드 PUT) + unsubscribePush + sendTestPush. **함정**: TS strict에서 `applicationServerKey: Uint8Array`가 BufferSource와 충돌 → `as BufferSource` 캐스팅.
- `PushToggle`: 로그인 + VAPID enabled + pushSupported 셋 다일 때만 표시(아니면 null). 구독 토글 + 테스트 알림 버튼. Sidebar에 배치.

**검증**: 전체 **748 pass**(push 7: 공개키 enabled/disabled, 구독 멱등(중복행 0), 해제, test 503/발송 mock, 만료 구독 자동삭제). 프론트 build 통과. (실제 브라우저 푸시 수신은 VAPID env+HTTPS+실기기 필요 — 코드 경로는 mock+빌드로 검증.)

**사용자 액션(배포 시)**: `python scripts/gen_vapid_keys.py` → Railway 백엔드 env `VAPID_PUBLIC_KEY/PRIVATE_KEY/SUBJECT`. 미등록 시 토글 숨김(무관).

### PR-B 완료 (아래)

## Phase F: 관심종목 일일 자동 푸시 알림 (2026-06-15, PR #56)

푸시 **B(자동 발송)**. A(#55)의 `send_push_to_user` 재사용. 트리거=백엔드 엔드포인트(합의), 임계=**±5%**.

- `config.CRON_TOKEN`(배치 보호) + `WATCHLIST_ALERT_THRESHOLD`(5.0).
- `push.run_watchlist_alerts(db)`: **구독 있는 유저**(distinct PushSubscription.user_id)별 관심종목 → `_find_structured_data(t)`로 당일 등락률 → `abs(pct) >= THR`만 등락 큰 순 정렬→1건으로 묶어 push("삼성전자 +6.2%, …" 상위 5 + "…"). url=/technical.
- `POST /push/run-watchlist-alerts`: **X-Cron-Token** 헤더 보호(`CRON_TOKEN` 미설정 시 403, 토큰 불일치 403). `WatchlistAlertResponse{users_notified,pushes_sent,movers}`.
- `daily-collect.yml`: 커밋·푸시 후 트리거 스텝 — `curl -X POST $PUSH_ALERT_URL -H X-Cron-Token`. **함정**: step `if: env.X` 가 step-level env(secret) 못 읽음 → `if` 빼고 스크립트 안에서 `[ -z "$VAR" ] && skip`. `continue-on-error`(수집 본작업 무관).
- 테스트 4개(토큰 없음 403, CRON_TOKEN 미설정 403, 급등 종목 발송+payload "삼성전자" 검증, 임계 미만 미발송). 752 pass.

**알려진 한계**: 백엔드는 **부팅 시 로드된 deploy/DB 스냅샷**으로 등락률 판단 → 당일 최신 반영하려면 재배포/데이터 reload 필요(후속). 무료 티어 재시작+keep-alive로 대체로 최근값.

**사용자 액션(배포 시)**: GHA secret `PUSH_ALERT_URL`(=백엔드/push/run-watchlist-alerts) + `CRON_TOKEN`(랜덤) / Railway 백엔드 env `CRON_TOKEN` 동일값(+#55 VAPID).

### 다음
- **유료 전환**(구독 결제) 또는 블로그 9편. KIS/VAPID/CRON Railway env 등록(사용자). "하나씩" 큐의 푸시까지 완료.

---

## 코드 점검 라운드 (2026-06-15, PR #57)

PR #50~#56(~972줄, KIS REST/WS + 푸시) 점검. **실버그 1건 발견·수정**, 나머지 pyflakes 클린 + 정독 결과 추가 이슈 없음(2026-06-04 라운드의 "LLM 오판" 교훈대로 실제 코드 읽고 검증한 것만 보고).

**버그(kis_ws 재연결)**: `_recv_loop`가 네트워크 오류로 죽으면 `_ws=None`이나 `_subscribers`(구독자 큐)는 유지 → 이후 새 `subscribe()`가 재연결하는데 기존 종목은 `first=False`라 H0STCNT0 register를 새 소켓에 **재전송 안 함** → 재연결 후 그 종목 **틱 영구 끊김**(큐만 들고 15초 ping만 받으며 무한 대기). **수정**: `_connect()`가 (재)연결 성공 직후 `_subscribers` 전 종목 재등록(신규는 _connect 뒤 추가라 중복 없음). 회귀 테스트(death→새 subscribe→기존 종목 register 검증, 수정 제거 시 fail 확인). 753 pass.

### 다음
- **유료 전환**(구독 결제) 또는 블로그 9편. KIS/VAPID/CRON Railway env 등록(사용자).

---

## Phase F-3: 로컬 금융 감성 분석 (2026-06-16, PR #58)

뉴스 감성 분석을 로컬 모델로 — GPT 비용 0 + 데이터 외부 미전송. **결정**: 파인튜닝 대신 **사전학습 금융 모델**(`snunlp/KR-FinBert-SC`, 3-class neg/neu/pos) 즉시 사용 + **선택적 설치(torch 기본 미포함) + GPT fallback**(배포 경량).

**핵심 설계(하이브리드)**: GPT-4o-mini가 기존에 **감성 분류 + 요약**을 함께 함. 로컬 분류 모델은 라벨만 줌(생성 불가) → 분류는 로컬(있으면), **요약/키워드는 GPT 유지**.

- `src/data/sentiment.py`(신규): transformers `pipeline("text-classification")` lazy 싱글턴. **transformers/torch 미설치·로드 실패 시 `classify_sentiments`→None**(`_pipeline=False` 캐시) → 호출자 GPT fallback. 영문/`LABEL_n`(0=neg/1=neu/2=pos) → 긍정/부정/중립 매핑. top_k=1, truncation max_length=256.
- `news.analyze_sentiment_batch`: `_local_classify`(제목+요약100자) 우선 → 있으면 GPT 프롬프트는 요약/키워드만(sentiments 제외), 없으면 기존 GPT 분류 프롬프트. **GPT 실패해도 로컬 감성은 보존**(요약만 누락 메시지). `sentiment_source`("local"/"gpt") 필드 추가. `_overall()` 헬퍼로 긍/부/중→전체 판정 추출.
- `financial.py`: 뉴스 도구 출력 전체 감성에 `(로컬 모델)` 표기.
- `config.SENTIMENT`(enabled=`LOCAL_SENTIMENT!=0`, model). requirements/.env.example 선택 설치 안내(transformers/torch 주석).

**검증**: 전체 **766 pass**(sentiment 13: 라벨매핑 3 + 미설치/비활성 None 3 + pipeline mock 분류/dict형/길이불일치/추론오류 4 + news 하이브리드 3경로(로컬사용·GPT실패시 로컬보존·로컬없으면 GPT)). 기존 news 17 무회귀(테스트 환경 transformers 없음 → None → GPT 경로 유지). pyflakes 클린.

**사용자 액션(로컬 모델 켜기)**: requirements의 transformers/torch 주석 해제·설치 → 자동 로컬 분류(첫 호출 ~400MB 다운로드). 안 하면 기존 GPT. (Railway 배포 시 메모리·이미지 부담 고려 — 무료 티어는 GPT 유지 권장.)

### 실배포 검토 결론 — GPT fallback 유지 (2026-06-26, ToDo 6)
**결정: 프로덕션은 GPT-4o-mini 유지, torch/transformers 미설치.** 근거: 백엔드가 이미 full DB 1.8GB + FAISS 인덱스로 메모리가 큰데, KR-FinBert-SC(BERT-base ~420MB 모델)는 CPU 추론 시 +1~1.5GB RSS → Railway Hobby에서 OOM 위험·비용 상승. 뉴스 감성은 건당 극소액 GPT로 충분(요약/키워드도 어차피 GPT 하이브리드). 코드는 그대로 두고(선택적 설치 경로 유지), 로컬 개발에서만 필요 시 활성화. **추가 코드 작업 없음 — 검토만 완료.**

---

## RAG 품질: 신규 도구 평가 커버리지 + 실버그 2건 (2026-06-18)

"Hit Rate 100%가 진짜 천장인가, 측정 안 된 영역인가" 검증. 최근 3개월 추가한 도구(predict_price_outlook/get_stock_news/analyze_sector)가 eval 172개에 한 번도 안 들어가 응답 품질 사각지대였음.

- **eval 커버리지**: forecast 8 + news 6 + sector 6 = 20개 추가(172→192). forecast가 기존 `technical`로 라벨돼 stratified 샘플링에서 신규 도구 누락되던 것도 별도 유형으로 분리. `run_eval.py --types a,b,c` 필터 옵션 신설.
- **retrieval은 천장 맞음**: 192개 + 신규 20개 모두 Hit Rate 100%, 신규 유형도 **rank-1 정확**. 검색은 문제 없었음.
- **진짜 사각지대 = 신규 도구 응답 품질(RAGAS)**. 신규 20개 RAGAS에서 AR 0.501(전체 0.709 대비 낮음) → **실버그 2건 발견**:
  1. **analyze_sector 통속 업종명**: "자동차"는 KRX 분류에 없음(공식명 "운송장비·부품") → "현대차 섹터 밸류에이션" 질문이 빈 응답(AR=0.0). `_SECTOR_ALIASES`(자동차/반도체/바이오/2차전지/철강 등 → KRX 29개 공식명) 추가. 종목명("현대차")이 별칭("차")에 안 끌려가게 역인덱스 종목 가드.
  2. **news RSS SSL**: feedparser 기본 경로가 시스템 CA 미설치 환경(macOS Python)에서 `CERTIFICATE_VERIFY_FAILED` → 뉴스 **0건** → 감성 분석 전체 무력화(삼성전자도 0건). `_fetch_feed`가 certifi CA 번들로 직접 fetch 후 bytes 전달, 실패 시 기존 경로 fallback. requirements certifi 명시. **Railway(Linux)는 정상이었을 수 있으나 환경 무관 견고화.**
- **효과(RAGAS news+sector 재측정)**: **AR 0.501→0.747(+0.246, +49%)**, F 0.874→0.895. 테스트 766→**771**(sector 별칭 3 + news SSL 2). 잔존: "NAVER 뉴스 요약" AR=0.0이나 F=1.0(RAGAS 요약형 역질문 측정 한계, 도구 정상) / "현대차 섹터" AR=0.28(빈 응답은 해소, 프롬프트 개선 여지).
- 커밋(브랜치 rag-eval-newtools-coverage, 2개): fix(tools) 실버그2 + test(eval) 커버리지. **교훈: Hit Rate 100%는 retrieval만 봄 — 도구 응답 품질은 RAGAS로만 잡힘. 신규 도구 추가 시 eval 유형도 함께 추가할 것.**

### 후속: 현대차 섹터 AR 프롬프트 개선 (2026-06-18, PR #62 머지)

위 5차에서 "현대차 섹터" 빈 응답(별칭 미스)은 해소됐으나 AR=0.28 잔존 — 원인은 빈 응답이 아니라 **답변 구조**였음. `analyze_sector` 종목 경로가 보유 ETF 목록(최대 15개)을 먼저 길게 출력하고 정작 핵심인 `[업종]`+밸류에이션 백분위 위치를 맨 뒤에 둬서, "섹터 내 밸류에이션 위치" 질문의 핵심 정보가 묻혔음.

- `analyze_sector` 종목 경로: `[업종]`/밸류에이션 백분위를 **답변 상단**으로, 보유 ETF 목록을 그 뒤로 재배치.
- docstring에 "특정 종목의 업종 내 상대 위치를 물으면 종목명으로 호출 → 그 종목의 업종/PER/PBR/배당/시총 백분위 반환. 섹터명으로 호출하면 종목 목록만 나옴" 안내 추가(LLM 인자 선택 개선).
- 회귀 테스트 `test_analyze_sector_valuation_before_etf_list`(`[업종]`이 `보유한 ETF`보다 앞서는지). sector 테스트 28개 + 전체(API 제외) 708개 통과.
- 브랜치 sector-valuation-ordering → PR #62 squash 머지.
- **RAGAS 재측정(`run_eval.py --types sector`, eval_20260618_151255)**: sector AR **0.845**(이전 5차 신규20개 합산 0.501, 그중 현대차 0.28이 발목이었음), F 0.946, CR 1.000, Hit Rate 100%(6/6). **답변 구조 재배치만으로 sector 답변 관련성이 크게 올랐음을 정량 확인.** 교훈: 빈 응답이 아니어도 핵심 정보의 답변 내 위치가 RAGAS AR을 좌우함.

### 코드 점검 라운드 (PR #58/#61/#62) — 2026-06-18

PR #57 이후 머지된 변경(F-3 로컬 감성 #58 + RAG 품질 #61 + sector 재배치 #62, 코드 559줄)을 점검. 직전 6-04/6-15 교훈("LLM 오판 기각, 실제 코드 검증분만") 적용 — 의심점 4개를 실제로 검증하고 모두 안전 확인. **실버그 0건.**

- `sentiment._to_korean`: `LABEL_n`/소문자/대문자 라벨 전부 2단계 `.get()` 조회로 커버 ✓
- `news._fetch_feed`: certifi 직접 fetch 실패 시 feedparser 기본 경로 fallback, 이중 try/except ✓
- `analysis` 별칭 가드: 종목명("현대차")이 짧은 별칭("차")에 안 끌려감 — 전체 일치 `.get()`만 + `is_known_stock` 가드 ✓
- **`_SECTOR_ALIASES` 값 36개 ↔ 실제 KRX DB 업종명 29개 대조: 전부 정확 일치(오타 0)** + `alias in _sector_index` 이중 가드 ✓
- 관련 테스트(news+sentiment+sector) 60개 통과. 기능 추가 아님, 점검만.

### Railway 유저 DB 영구화 (Postgres 연결) — 2026-06-18 (사용자 작업, 진행 중)

"유료 전환" 의미 정리 중 발견: Railway 백엔드(서비스명 `AI_agent`, URL `aiagent-production-75ca.up.railway.app`)에 **`DATABASE_URL` 환경변수가 없었음** → 유저 DB가 컨테이너 내부 SQLite(`etf_rag_users.db`)로 저장돼 **재배포마다 회원/관심종목/대화이력 소실** 상태였음(DEPLOY.md:33에 경고 기록돼 있던 미완 항목 "영구볼륨").

- **조치(사용자가 Railway 대시보드에서 직접):** 프로젝트 `skillful-presence`에 **PostgreSQL 플러그인 추가**(postgres-volume 영구 디스크 자동 포함) → `AI_agent` 서비스 Variables에 `DATABASE_URL = ${{Postgres.DATABASE_URL}}`(자동 참조) 추가 → 변수 추가 시 Railway가 자동 재배포 시작.
- 코드는 이미 Postgres 지원(`config.py:28` DATABASE_URL 미설정 시 sqlite, 설정 시 postgresql / `api/db.py` 동일 Engine API / `init_models()`가 부팅 시 `create_all` 자동 — Alembic 마이그레이션은 후속). **코드 변경 0, Railway 설정만.**
- **검증 남음:** 재배포 로그에서 `사용자 DB 테이블 준비 완료 (postgresql)`(db.py:34) 확인 + 회원가입→관심종목 추가→재배포→데이터 유지 확인.
- JWT_SECRET은 이미 설정돼 있었음(👍). 프론트 서비스명 `radiant-abundance`.
- **Railway 상태:** trial 크레딧 **$2.42 / 22일 남음**. 소진되면 서비스 정지 → Hobby($5/월) 전환 필요. Postgres 추가로 크레딧 소모 약간 가속.

### 후원(기부) 기능 — 결정만, 보류 (2026-06-18)

프리미엄 구독(유료화)은 **접음**(틈틈이 만든 개인 앱, 결제 연동 ROI 안 맞음). 대신 **후원 버튼**으로 — 단 "전환" 아니라 "있어도 그만" 톤. **타깃=친구+포트폴리오 방문자**. **결정: BMC 버튼 공개로 두되 클릭 시 Buy Me a Coffee(해외카드)+토스 송금(국내) 둘 다 안내**(친구는 토스, 채용자/방문자는 BMC). 계좌번호 직접 노출은 금지(포트폴리오·불특정 공개라 부적합+프라이버시). **위치=사이드바 하단 구석**(Sidebar.tsx 투자유의 문구 위/아래). 링크는 `NEXT_PUBLIC_DONATE_URL` env placeholder로 빼두고 비어있으면 자동 숨김. **BMC는 후원자 가입 불필요(받는 사람만 1회 가입), 정산은 페이팔 경유**. **사용자가 "해줘" 할 때 구현**(우선 본인 검증 먼저).

### 로그인 기능 보강 — 비번변경 + 탈퇴 + 닉네임 (2026-06-18, 브랜치 phase-f-account-management)

회원가입 후 계정 관리 기능. **범위 합의:** 비번변경/탈퇴/표시용 닉네임 구현, ID찾기는 "이메일=ID" 안내로 대체, 비번찾기(이메일 재설정)는 메일 인프라 필요 → 후속 보류(보안질문 방식은 보안저하라 안 함).

- **백엔드** (`api/`):
  - `models_db.User`에 `nickname`(VARCHAR40, nullable) 추가. `db.py` `init_models`에 `_migrate_add_columns()`(inspector로 컬럼 존재 확인 후 `ALTER TABLE ADD COLUMN` — create_all이 기존 테이블에 컬럼 추가 못 하는 것 보완, Alembic 미도입 환경용 멱등 마이그레이션).
  - `auth.py`: `PUT /auth/password`(현재 비번 검증+기존과 동일 거부→204), `PUT /auth/profile`(닉네임 strip+공백거부→UserResponse), `DELETE /auth/me`(비번 재확인 후 Watchlist/ChatHistory/PushSubscription 명시 삭제→계정 삭제, FK cascade 미설정이라 자식 먼저). `/auth/me`·UserResponse에 `nickname` 추가(`_display_nickname`: 미설정 시 이메일 local-part fallback).
  - models.py: PasswordChangeRequest/ProfileUpdateRequest/AccountDeleteRequest. **테스트 13개 추가(test_auth 8→21, 전체 통과 — 로컬 fastapi/bcrypt/PyJWT 설치 후 검증).**
- **프론트** (`frontend/`):
  - lib/auth.ts: AuthUser에 nickname + changePassword/updateNickname/deleteAccount. AuthContext에 `refresh()`(닉네임 변경 후 user 재동기화).
  - **`/account` 페이지 신설**(닉네임/비번변경/탈퇴 3섹션, 비로그인 시 로그인 안내). NavBar 우측이 이메일→**⚙️ {nickname}** 클릭 시 /account. tsc 통과.
- **함정:** `init_models` 마이그레이션은 inspector 기반(sqlite/pg `ADD COLUMN IF NOT EXISTS` 미지원 회피). 방금 만든 Postgres는 create_all로 nickname 포함 생성되나, 기존 sqlite/가입자 DB는 이 마이그레이션이 보정.

### UI 개선 요청 4건 (2026-06-18, 사용자 "하나씩") — #1~3 완료, #4 보류
1. **'티커'→'종목코드' (PR #64)**: 화면 노출 문구만 교체(컴포넌트명/변수명 코드 식별자는 유지). 프론트 TickerSearch 기본 placeholder + 재무 placeholder, Streamlit `_ticker_input` placeholder + 기술분석 caption.
2. **재무제표 탭 (PR #65)**: ETF 재무제표 없음 → **주식만 자동완성**(`get_available_tickers(asset_type)` + `/tabs/tickers` asset_type 쿼리 `^(stock|etf)$` + `searchTickers(q,limit,assetType)` + `TickerSearch` assetType prop, 재무탭 assetType="stock") + **10년(40분기)** + **직접설정**(년→분기 ×4, 1~12년). 테스트 api_tabs 29→31.
3. **비교분석 탭 (PR #66)**: 상대수익률 기간 **직접설정**(년→영업일 ×250, 1~10년). 백엔드 days 재사용(변경0).
4. **섹터분석 탭 (PR #68 완료)**: 1일 디폴트 스냅샷 유지 + 업종 선택 후 기간(1주~10년) 선택 시 **그 기간~현재 시총가중 지수 시계열 차트**+구간 수익률. **결정=시총 상위 20종목 가중지수**(대형주 지배라 대표성 충분, 전기전자 314종목도 ~0.6초). `get_closes_batch`(IN절 배치) + `_sector_trend`(기준일=100, 중간상장 제외) + `generate_sector_trend_chart` + `/tabs/sector?period=`. 직접설정은 백엔드 고정옵션이라 제외(1일~10년 버튼). 테스트 9개. **데이터 특성**: 이 환경 주가가 1년 수백% 등락(가상/시뮬값 추정)이나 계산은 정합(가중평균∈구성종목 수익률 범위).

### 사용자 검증 완료 (2026-06-19~23)
- **유저DB 영구화**: curl 라이브 검증(회원가입201→로그인→탈퇴204→재로그인401) 성공. 계정/관심종목 재배포해도 보존.
- **주가DB malformed (PR #67)**: Release 파일 자체는 정상, Railway 다운로드/해제 중단+무결성 미검사가 원인 → ensure_db 무결성검사 추가. 재배포 후 복구 확인(기술분석 250일 정상).
- **git push 함정**: HTTP/2로 HTTP400/disconnect 반복 → `git -c http.version=HTTP/1.1 -c http.postBuffer=524288000 push`로 우회(와이파이 불안정 시 재현).

### 가상투자(모의투자) 탭 (2026-06-23, PR #69)
로그인 유저가 **가상 현금 1억**으로 실제 시세 기반 모의투자. **결정: 체결가=현재가 / 초기 1억 고정 / 범위=MVP+랭킹 다.**
- **백엔드** `api/paper.py`(`/me/paper/*`, get_current_user 뒤 동기 def):
  - DB 4모델(`models_db.py`): `PaperAccount`(user_id unique, cash BigInteger, 1억 자동생성) + `PaperHolding`(ticker, qty, avg_price Float, user+ticker unique) + `PaperTrade`(side buy/sell, qty, price, amount, realized_pnl) + `PaperSnapshot`(date, total_value — 일별 차트/랭킹용, **일별기록 cron 미구현**). 금액 정수 원(KRW). 새 테이블이라 create_all 자동, _migrate 불필요.
  - 매수: 잔고 확인→평단가 가중평균(`(평가+신규)/총수량`) / 매도: 보유 확인→실현손익 `(price-avg)*qty`, 전량매도 시 holding 삭제.
  - **체결가 = `api.tabs._price_blocking(q)` 재사용**(종목명/코드 해석 + 장중 KIS/yfinance, 장외 수집종가). 수수료/세금 미반영, 공매도·미수 불가.
  - `GET /portfolio`(평가손익) · `POST /buy` · `POST /sell` · `GET /trades`(최근200) · `POST /reset`(보유·내역 삭제+현금 1억) · `GET /ranking`(전 유저 total_value 정렬, 상위50+본인, 종목별 현재가 캐시). **계좌 미생성 유저(가상투자 한 번도 안 함)는 랭킹 제외.**
  - 테스트 `test_paper.py` 15개(매수/매도/평단가 가중/잔고부족/전량매도/실현손익/리셋/랭킹/인증). **전체 816 통과**(로컬에 fastapi/bcrypt/PyJWT 설치돼 API 테스트도 로컬 실행됨).
- **프론트** `/invest`: 자산요약(총자산/수익률/평가손익/현금) + 주문(TickerSearch+수량+매수/매도) + 보유현황 표 + 수익률 랭킹(본인 하이라이트) + 거래내역 + 계좌 초기화. NavBar "💰 가상투자" 탭. 비로그인은 로그인 안내. lib/auth.ts에 paper API(getPortfolio/buyStock/sellStock/getTradeHistory/getRanking/resetPaper).
- KIS env가 Railway 백엔드에 없으면 장중에도 yfinance/종가로 체결(기능 정상).

### 가상투자 수익률 추이 차트 — 일별 스냅샷 (2026-06-23, PR #70)
가상투자 평가액을 일별 스냅샷으로 누적 → 수익률 추이 라인.
- **기록 2경로**: ①거래 직후 `_snapshot_after_trade`(당일 스냅샷 upsert, total_value 계산, 실패해도 거래 무영향) ②`POST /me/paper/snapshot-all`(X-Cron-Token, 전 유저 — 거래 안 한 날도 시세변동 반영). 종목별 현재가 1회 캐시. **`daily-collect.yml`에 트리거 스텝**(PAPER_SNAPSHOT_URL/CRON_TOKEN secret, 미설정 skip — 관심종목 알림 #56과 동일 패턴).
- `PaperSnapshot(user_id, date YYYYMMDD, total_value)` upsert(같은 날 최신값). `_today_kst()` KST 기준. `GET /me/paper/history`(본인 시계열 + `generate_paper_trend_chart` 0%=원금 기준 수익률 라인, financial.py). reset 시 스냅샷도 삭제+1억 시점 재기록.
- 프론트 `/invest`: 자산 요약 아래 추이 차트(스냅샷 2일+ 누적 시 표시). lib/auth getPaperHistory.
- 테스트 +5(history 빈/거래시 기록/reset 초기화/cron 토큰 403/snapshot-all 전유저). **전체 821 통과**.
- **사용자 후속(선택)**: Railway env `CRON_TOKEN` + GHA secret `PAPER_SNAPSHOT_URL`(=`{백엔드}/me/paper/snapshot-all`) 설정 시 매일 자동 스냅샷. 미설정이어도 거래 시점 스냅샷은 쌓임.

### 가상투자 계좌 초기화 = 라운드 결산 (2026-06-24, PR #71)
"초기로 돌아가기"는 이미 `/reset`에 있었으나 사용자 요청대로 **①확인 강화 ②기록 보존 ③기간·종목별 수익 기록** 추가. **결정: 라운드 결산 후 새출발 단일 모드**(현금만 리셋은 보유 유지 시 총자산 1억 초과→수익률 이상이라 기각).
- **초기화 동작**: 거래 있던 라운드면 결산 저장(현재 total_value, 종목별 손익) → 보유/내역/스냅샷 비우고 현금 1억 + `started_at` 갱신(새 라운드).
- **DB**: `PaperRound`(round_no 유저별 1,2,3 / started·ended_at / initial·final / return_pct / trade_count / summary=종목별 손익 JSON Text) + `PaperAccount.started_at`(NOT NULL, `_migrate_add_columns`에 멱등 추가 — 기존 행은 created_at으로 채움).
- **종목별 손익**(`_round_symbol_pnl`): 실현=종목별 매도 realized_pnl 합 / 미실현=현재 보유 (현재가-평단가)*qty / total=실현+미실현, total 내림차순.
- **확인**: `ResetRequest.confirm`이 "초기화"여야 진행(서버 400 가드). 프론트는 `confirm()` 팝업→**모달**(설명+"초기화" 입력+취소, Enter 제출).
- `GET /me/paper/rounds`(최신순, summary JSON→RoundSymbolPnl 파싱, 손상 시 빈목록). 프론트 "📚 지난 성적" 섹션(`<details>` 라운드별 펼침: 기간·거래수·수익률·최종자산 + 종목 실현/미실현/합계 표).
- 테스트 +6(결산 저장, 종목별 실현·미실현 정확도, round_no 증가, 거래없음 무기록, 확인문구 400, reset 시 _price_patch 안에서 호출). **전체 825**.

### 시세 부족 신규 종목 자동완성 제외 — 기술 #72 + 전망 #73 (2026-06-24)
사용자 발견: 0192L0(RISE SK하이닉스레버리지) 자동완성엔 뜨나 기술분석/전망 "데이터 없음". **원인=상장 19거래일. 버그 아님.** 자동완성=종목 메타 기준 / 분석=과거시세 기준이라 괴리. **탭별 최소 시세 다름**: 기술 20거래일(`_summary.py` `len(ohlcv)<20→None`) / 전망 **60거래일**(`predictor.py:346` `min_required=max(60, horizon+60)`).
- `get_low_history_tickers(min_days)`(_read.py): 880만행 GROUP BY는 14.5초 → `instruments.first_seen` 최근(min_days*3 달력일) 종목만 후보로 좁혀 거래일 카운트 → 0.02초.
- `/tabs/tickers?min_days=`(min_days별 분리 5분 캐시 `_low_history_set`={min_days:(set,ts)}, 기본 0=제외 안 함). `searchTickers(q,limit,assetType,minDays)` + `TickerSearch minDays` prop. **기술탭 minDays=20 / 전망탭 minDays=60** + 각 안내문(비교/재무는 영향 없음).
- 테스트 +3(제외/미제외/캐시 min_days별 분리). 전체 828.

### 영문 대문자 포함 티커 조회 실패 실버그 (2026-06-24, PR #74)
사용자 발견: 0162Z0(RISE 삼성전자SK하이닉스채권혼합50) 자동완성엔 뜨나 기술분석 "데이터 없음". #72(시세부족)인 줄 알았으나 **시세 82행 충분 → 진짜 버그**. **원인: 신형 ETF 티커 영문 대문자 포함(0162Z0/0192L0)인데 `_state._build_data_index`가 티커를 원본대소문자로 키(`index[ticker]`) 저장, `_find_structured_data`는 query `.lower()` 조회 → '0162z0'≠'0162Z0' 정확·부분 매칭 모두 실패→None.** 이름조회는 됐으나 자동완성은 티커를 넘겨 실패(숫자만 티커는 무영향이라 미발견).
- 수정: `_build_data_index` `index[ticker.lower()]=item`(이름은 이미 .lower()) + `_helpers._fallback_deploy_lookup` 티커 비교도 `.lower()`.
- 회귀 테스트 `test_find_structured_data.py` 5개(대/소문자 티커·숫자 티커·이름·미존재). 전체 833.
- **교훈: 티커에 영문 포함 종목 있음 → 인덱스 키와 조회 키의 정규화(.lower()) 일치 필수.** 티커로 해석하는 전 경로(기술/전망/비교/가상투자) 영향.

### 가상투자 주문 UX (2026-06-24, PR #75)
종목 선택 시 현재가 + 전날대비 등락률(괄호, signColor) 표시(`getPrice`/tabs/price 재사용, 장외 '종가' 배지) + 금액 비율 버튼 10/25/50/100%(`setQtyByRatio`: 현금×비율/현재가 floor) + 예상 체결금액(수량×현재가). 프론트 전용(invest/page.tsx), 백엔드 변경 없음. tsc 통과.

### Railway 유료 전환 완료 (2026-06-24, 사용자)
trial($5 일회성) → **Hobby $5/월**(종량제, $5 포함+초과청구). 사용량 상한: **Compute Hard $15**(자동정지=폭주방어)/Email $8. **서비스 영구 유지**(친구 URL 계속 동작)+유저DB Postgres 영구보존. ⚠️백엔드 메모리 커서 $5 초과 가능 → Usage 탭 Current Usage 모니터링 권장. 라이브: 프론트 radiant-abundance-production-bdf0 / 백엔드 aiagent-production-75ca.

### 프로덕션 점검 + 코드 점검 라운드 (2026-06-25)
**① 프로덕션 라이브 점검 — 전부 정상.** 백엔드 health `ready:true`. **full DB 안착 확인**(삼성전자 /tabs/technical days=2500 → data_days=2500, first_date 2016-04-11, last_date 2026-06-23 — 영속볼륨 #84 살아있고 기간가격 버그 해결). 실시간시세 장외 종가 fallback 정상. **유저DB Postgres 영구화 라이브 검증**(curl 회원가입201→로그인→me200→탈퇴204→재로그인401, 테스트 계정 정리).

**② 실버그 1건 발견·수정 (PR #86 머지).** 점검 중 `DELETE /auth/me`(회원 탈퇴)가 연관 데이터 중 Watchlist/ChatHistory/PushSubscription 3개만 삭제하고 **나중에 추가된 가상투자(#69~71) 5개 테이블(PaperAccount/Holding/Trade/Snapshot/Round)을 cascade 목록에서 누락** → 탈퇴 후 같은 이메일 재가입 시 옛 보유종목/평가액이 고아로 남던 버그. auth.py에 Paper* 5개 명시 삭제 추가 + 회귀 테스트(매수→탈퇴→재가입 시 holdings=[], cash=1억). 모델에 FK cascade 미설정이라 기존 패턴(명시 삭제)대로. **교훈: 유저 연관 테이블을 나중에 추가할 때 탈퇴 cascade 목록 갱신 필수.**

**③ 코드 점검 라운드 — Explore 3개 병렬(가상투자/시세·시장구분/DB·볼륨·마이그레이션).** 에이전트가 "진짜 버그" 8건 보고 → **6-04 LLM 오판 교훈대로 직접 코드 재검증 → 치명 버그 0건.** 기각 내역:
  - 매수/캐시/다층TTL 동시성 race 3건 → **단일 워커 전용**(Dockerfile CMD에 --workers 없음, 주석 "단일 워커 전용: set_retriever 프로세스 전역") → 발생 불가.
  - `_migrate` commit 누락 → SQLite DDL 자동 커밋 + 조건부 멱등(if not in cols) + test_database 멱등 테스트 통과 → 기각.
  - market trailing space → market은 하드코딩 리터럴 `["KOSPI","KOSDAQ"]`이라 구조적 불가 → 기각.
  - yfinance candidates 빈 경우 .KS 고착 → last_volume>0 우선 로직 정상, 0원/None 방어됨 → 기각.
  - **경미 개선 1건 채택**: `realtime._market_suffix_from_db`의 `_db_market_map`이 첫 로드 실패 시 `{}`로 영구 고착(`if _db_market_map is None` → `if not _db_market_map`로 변경, 영속볼륨 환경서 DB 늦게 준비될 때 시장구분 영구 누락 방지). **✅ PR #87 머지 완료**(2026-06-25): 수정 + `_market_suffix_from_db` 테스트 7개(매핑/1회로드/빈맵 재시도 회귀/예외 후 재시도) + 기존 krx_to_yfinance fallback 테스트 4개에 `_market_suffix_from_db` None patch 추가(로컬 DB가 yfinance fallback 경로를 가리던 사전 존재 격리 결함 보강). 전체 845 통과.
  - Content-Length 누락 시 부분다운로드 미감지 → 이후 quick_check가 잡으므로 스킵.

### 다음 (사용자 지시 2026-06-25: 후원/블로그는 요청 시까지 보류, 개발 우선)
- ToDo 1~10 순차 진행 중: ①doc정리 ②MEMORY 다이어트 ③KIS env ④푸시/스냅샷 env ⑤KOSDAQ 백필 ⑥F-3 로컬감성 실배포 ⑦관심종목⭐ 확대 ⑧가상투자 고도화 ⑨RAGAS 잔존 ⑩코드점검(#69~#86)

## ToDo 1~10 일괄 처리 완료 (2026-06-26, PR #88~#92)
사용자 "1~10 순서대로 다 하자" 지시로 하루에 처리. **상세: `memory/project_ai_agent_todo_round_20260626.md`.**
- ①doc정리 ②MEMORY 43KB→8KB(PR별 상세 timeline_detail.md 분리)
- ③④ **env 진단 스크립트(PR #88)** `scripts/check_prod_env.py` — 진단: VAPID 미등록, KIS 장중확인필요, CRON 정상. 등록은 사용자 Railway 작업
- ⑤ **KOSDAQ 백필(PR #89)** — 진짜원인=KRX 로그인 누락(외부장애 아님). ensure_krx_login 추가→KOSPI2096+KOSDAQ1822. 빈값797=상폐
- ⑥ **F-3 로컬감성 = GPT fallback 유지 결정**(Railway 메모리 제약, 코드 변경 0)
- ⑦ **관심종목⭐ 재무/전망/비교 탭 확대(PR #90)**
- ⑧ **가상투자 고도화(PR #91)** — 비중 SVG 도넛(PortfolioPie 프론트전용) + 거래통계(/stats 승률·손익비) + 배당정산(/dividend 연DPS×수량 라운드당1회, last_dividend_at 마이그레이션, get_latest_dps). 배당 데이터한계=pykrx DPS는 TTM 반복값이라 배당락 없음→예상연간배당 수동정산
- ⑨ **RAGAS 재측정** — forecast+news 14개 실측 **F=0.988·CR=1.000·Hit100%·AR=0.711**(eval_20260626_113538). AR은 요약형 역질문 측정한계가 평균 누름(도구 정상). 코드 수정 불필요
- ⑩ **코드점검(PR #92)** — Explore 3개 병렬→직접 재검증. 채택2: dividend started_at None비교 방어 + app.py download_db 하드코딩경로→config.DB_PATH(ETF_DATA_DIR 정합). 기각: avg_loss음수(의도)·시세/티커(#74/#83 기수정)·DB/마이그레이션 정상·동시성(단일워커 불가)
- **전체 851 통과.** push 함정 HTTP/1.1 우회 또 사용.

## 세션 후반 (2026-06-26, PR #93~#100)

### KIS env 라이브 검증 → 해외 IP 403 확정 + 백오프 (PR #93)
사용자가 Railway 백엔드에 KIS env 4종 등록·재배포했으나 장중에도 `source=yfinance`. 로그 `KIS 토큰 발급 실패: 403 Forbidden ... /oauth2/tokenP`(11분 간격 2회 → 분당제한 아님). 로컬(한국 IP)은 정상 발급 → **KIS가 해외(Railway 미국) IP 차단**. KIS Developers 포털에 **앱별 IP 등록 기능 없음** 확인 → 사용자가 풀 방법 없음. **결론: 프로덕션은 yfinance 15분 지연 유지(KIS는 로컬 전용).** 개선: `kis_client._get_access_token` 발급 실패 시 30분 백오프(`_token_fail_until`, `>=`아닌 `<`now 가드)로 매 요청 403 제거. 웹 푸시(VAPID)는 사용자가 "알림 귀찮음"으로 안 켜기로 결정(키 생성만, Railway 미등록). 상세: `memory/project_ai_agent_kis_prod_ip_block.md`.

### 가상투자 보유기간 + CSV (PR #94)
보유 종목에 since(현재 보유 진입일, 재진입 시 재진입일 — `_holding_since_map` 누적수량 추적)·holding_days. 거래내역 CSV 내보내기(클라이언트, BOM+이스케이프). 거래내역 표 실현손익 컬럼. 테스트 +3.

### UX 다듬기 → 공통 Feedback 컴포넌트 (PR #95)
Explore 조사 후 공통 `components/Feedback.tsx`(Spinner/Loading/ErrorText/Notice/EmptyState) 도입. 5개 데이터탭 로딩→스피너, 인라인 에러→ErrorText, invest 빈상태→EmptyState, account 중복 Notice 제거, 채팅 상태줄 aria-live. 다크모드는 별도(범위 밖).

### 프론트 단위 테스트(Vitest) + 다크모드 → 다크 롤백 (PR #96·#97)
- **PR #96**: Vitest+jsdom+Testing Library 첫 도입(`npm test`). labels/followup/Feedback 테스트 17개. 다크모드(class 토글 `@custom-variant dark` + ThemeToggle + FOUC 방지 + 주요 면 dark:).
- **PR #97**: 사용자 피드백 "사이드바 종목 등 다크에서 가독성 저하" → **다크모드 롤백(라이트 고정)**. ThemeToggle 삭제 + 진입점만 제거(dark: 클래스는 .dark가 안 켜져 무해 비활성). **단위 테스트는 유지.**

### 🔍 데이터 수집 누락 진단·해결 (PR #98·#99) — 상세 `memory/project_ai_agent_data_gap_20260626.md`
사용자 "데이터 수집 누락된 것 같다". **2건(별개):**
- **A. 프로덕션 DB 6/23에 굳음 (PR #98)**: daily-collect 매일 success·Release 6/25 최신인데 프로덕션(영속볼륨)이 6/23 DB 고수. 원인=`ensure_db`가 무결성·full depth만 보고 **날짜 신선도 안 봄**. 수정: `_is_fresh_enough`(최신 daily_prices.date가 `DB_MAX_STALE_DAYS` 기본 3일 `>=`면 stale→재다운). 평소 1~2일 지연 통과(콜드스타트 유지). **재배포 시 6/25로 교체.**
- **B. 로컬 6/22(월)·6/25(목) 주식 0 (PR #99)**: ETF 개별지표 수집이 ConnectionReset로 수시간 지연→주식 단계 미도달. **진짜 문제=`verify_and_recover.find_missing_dates`가 `COUNT(ticker)<500`만 봐서 ETF만 1140개여도 정상 통과→부분누락 방치.** 수정: ETF/주식 instruments.type 분리 카운트(하한 ETF 500/주식 1500). 로컬 6/22·6/25 주식 2875개씩 보충 복구. 테스트 5개.
- **갭 점검**: GitHub Actions(프로덕션용 collect_full.py)는 이미 deploy JSON 검증(ETF<500 or 주식<1000이면 exit 1→watchdog 재트리거)으로 보호됨 → **프로덕션 경로는 원래 OK, 로컬 launchd 검증만 약했던 것.** 외부 수집 실패(원인1)는 근본 차단 불가지만 검증이 잡아 자동 복구.
- **교훈**: 검증은 종목 수 아닌 ETF/주식 분리, 영속볼륨은 날짜 신선도 검사 필수, stale 경계는 `>=`. (초기 "6/22 일요일 오수집" 오진단=요일 계산 실수, 6/22는 월요일)

### 가상투자 보유종목 클릭→주문 + 채팅 관심종목 종목명 (PR #100)
- /invest 보유 종목 행 클릭 → 주문 영역에 채움(현재가 조회)+스크롤. 바로 추가매수/매도.
- 채팅 WatchlistBar 티커→종목명 표시(`getWatchlistDetail` 재사용, 티커 fallback).

### 나이대(선택) 수집 + ID/비밀번호 찾기 안내 (PR #101)
- **나이대(age_group)**: 사용자 요청 — 회원가입 시 나이대만(이름·성별 X). **개인정보 최소화** 판단: 분류정보(10대~70대 이상 7버킷)라 식별 불가·PIPA 부담 낮음, 선택 입력. 맞춤 추천 대비.
  - `User.age_group` 컬럼 + 멱등 마이그(nickname 패턴). Signup/ProfileUpdate/UserResponse에 age_group(허용값만 저장·그 외 무시, profile은 None=미변경). `AGE_GROUPS` 상수 백엔드·프론트 일치.
  - 프론트: 회원가입 폼 나이대 select(선택), 계정설정 '프로필'(닉네임+나이대 통합). `updateNickname`→`updateProfile(nickname, ageGroup)` 확장(+하위호환 별칭). 테스트 +4.
- **ID/비밀번호 찾기 = 안내 방식(메일 인프라 없이)**: 이 서비스는 **이메일=아이디**라 ID찾기는 기능 아닌 안내로 충분. 비번 재설정 메일은 SMTP 인프라 필요→보류 유지. 로그인 화면에 "아이디·비밀번호 찾기" 토글 안내(ID=이메일 / 비번=로그인 시 계정설정 변경, 분실 시 문의). **메일 인프라(Resend/SendGrid free)는 사용자가 원하면 후속.**

## 2026-07-06~10 세션 (운영장애 복구 + Alembic + 코드점검)
상세 메모리: `memory/project_ai_agent_krx_pw_expiry.md`, `memory/project_ai_agent_prod_db_refresh.md`, `memory/project_ai_agent_text_to_sql_idea.md`, `memory/project_ai_agent_app_cost.md`.

- **KRX 비번 만료로 자동수집 멈춤 (7/6)**: Daily KRX Collection이 "패스워드 변경 필요"로 실패(3회 재시도 전부). 원인=KRX 계정 비번 만료 정책(코드 무관). 로그인 화면에서 "90일 연기" 선택→기존 비번 유지→`gh workflow run daily-collect.yml` 수동 재실행으로 복구. **~2026-10-04경 재발 예정**. 주말(토·일 휴장)은 데이터가 직전 금요일자인 게 정상 — 함정 주의.
- **프로덕션 DB stale 근본해결 (7/10, PR #107)**: 수집·Release DB는 최신인데 라이브 백엔드가 7/7에 멈춰 서빙. 원인=`ensure_db`(신선도검사)가 **부팅 시에만** 호출되는데 keep-alive가 재부팅을 막아 볼륨 DB가 굳음. 해결: **`POST /admin/refresh-db`**(`api/admin.py`, X-Cron-Token) — DB+WAL/SHM 삭제→ensure_db 재다운로드→`technical.reset_db_connection()`(삭제된 옛 inode 핸들 잡는 싱글톤 close+캐시clear, **가장 위험한 함정**)→run_init 재실행. daily-collect가 Release 갱신 직후 알림/스냅샷보다 먼저 트리거. **CRON_TOKEN이 원래 GitHub·Railway 양쪽에 없어 기존 알림/스냅샷도 그동안 skip돼 왔음** → 신규 토큰 생성해 양쪽 동일값 등록(+REFRESH_DB_URL/PUSH_ALERT_URL/PAPER_SNAPSHOT_URL). cron 3종 라이브 검증 완료. 함정: Railway env 저장 후 재배포(Active) 실제 반영 확인 필수.
- **Alembic 마이그레이션 도입 (PR #109)**: 수동 `_migrate_add_columns`(ALTER 4건 누적) → 정식 Alembic. `alembic/env.py`가 `config.attributes["connection"]`로 외부엔진 주입(부팅 시 db.engine 재사용→테스트 StaticPool 엔진과 연결 유지). `run_migrations`: alembic_version 있으면 upgrade / users만 있으면 **stamp head**(기존 라이브 DB, DDL 0건·데이터 무손상) / 빈 DB면 upgrade. **API_SKIP_INIT=1(테스트)은 Alembic 없이 create_all**(894 경로 불변). 실패 시 create_all fallback. ci.yml drift 게이트(`alembic check`)로 모델-리비전 정합. 초기 리비전==create_all 스키마 완전일치 실측. 3분기 실측 검증(기존DB stamp 시 데이터 보존 확인).
- **가상투자 진입일 tz 실버그 (PR #109, 커밋 분리)**: `_holding_since_map`이 naive datetime(sqlite 반환)에 `.astimezone(KST)` 직접 호출→시스템 로컬시간 오해→UTC 자정 근처 체결 진입일 하루 어긋남. `_to_kst` 헬퍼(naive는 UTC로 못박음)로 수정. Postgres는 원래 정상. 표시용만 영향. **PR #93~#108 코드점검 라운드**에서 발견(발굴 에이전트 후보 3건 중 직접 재현·검증으로 1건만 실버그 확정, 2건 기각 — 주말재다운로드=의도된 트레이드오프, PDF티커=현재 발생불가).
- **`/tabs/news` 통합 테스트 (PR #108)**: 뉴스탭(#104) 엔드포인트 계층 커버리지 갭(0건) 메움. 정상/종목미해석/빈시계열/max_articles 검증. 테스트 +5.
- **검토 후 제외/보류**: ①실제 투자설명서 PDF — 파이프라인은 합성샘플로 검증 완료(PR #103), 실제 투입은 한글PDF 파싱(스캔·표·CID 조용히 실패)+저작권+대량시 이미지비대화로 **효용 낮다 판단→보류**. ②Text-to-SQL(KAIST 발표 메모) — 가치중복+"실행되는데 틀린SQL"이 신뢰성 정체성과 충돌+Ollama/7B가 Railway 부적합→**제외**(유료화·별도프로젝트 시 재검토, 정형DB 전제는 완비). ③앱화 비용 산정만(개발 보류): 이미 PWA, 스토어등록은 Capacitor 래핑 초기$124+Apple $99/년.
- 테스트: 882→**895** (refresh-db +7, news +5, tz +1 등).

### 가입자 통계 + 성별 + 비밀번호 재설정 (2026-07-10, PR #114~116)
상세 메모리: `memory/project_ai_agent_gender_pwreset_20260710.md`.
- **가입자 통계 #114**: `GET /admin/stats`(X-Cron-Token) — 가입자/닉네임/나이대/성별/가상투자/방문 집계. 라이브 조회 **가입자 1명(본인, 30대)·방문 242**. 랭킹은 참가자 1명이라 의미 약하나 "지금은 그대로 두기"(사용자 결정).
- **성별 필수 #115**: `User.gender` + **Alembic 정식 마이그레이션(첫 실전 DDL — 라이브 Postgres에 upgrade head로 컬럼 실제 추가 성공, #109는 stamp만이었음)**. GENDERS(남/여/기타/선택안함), signup 필수(누락422·미허용400)·profile 선택변경. 프론트 가입폼 필수 select+계정설정. 기존 signup 테스트 전부 gender 반영.
- **비밀번호 재설정 #115**: 단기 JWT(purpose=pwreset,30분), api/email.py Resend(httpx, 키없으면 no-op), request(항상202 열거방지)·confirm(만료·위조·액세스토큰 400), 프론트 /reset. 
- **⚠️ Resend 무료 도메인 제약(라이브 로그 확정)**: onboarding@resend.dev는 **가입계정 본인에게만 발송**, 타 수신자 **403 "테스트 도메인 제한"**. 코드·설정·발송 전부 정상, Resend 정책만 막음(기능결함 아님). 모든 사용자 발송하려면 **직접 구매 도메인 인증**(Railway 서브도메인은 DNS 제어 불가). 도메인 없어도 가입·로그인·전기능 정상, 비번재설정 발송만 본인계정 제한.
- **결정 #116**: 가입자 1명이라 도메인 지금 안 삼. **코드/엔드포인트/`/reset`/auth함수 전부 보존**, 로그인 화면 비번찾기 UI만 "메일 서비스 준비 중" 안내로 되돌림. 도메인 인증 시 RESET_EMAIL_FROM env + login UI만 되살리면 즉시 전체 동작.
- env: RESEND_API_KEY/FRONTEND_BASE_URL(GitHub secret + Railway 등록). 테스트 895→**907**(성별4+비번찾기4).

### 프론트 버그 수정 + 백엔드 리팩터링 (2026-07-10, PR #110)
상세 메모리: `memory/project_ai_agent_refactor_20260710.md`.
- **프론트 실버그 3건**(코드점검 첫 라운드→직접검증): ①관심종목 소실 — `add/removeWatchlist`가 실패 시 `[]` 반환→토글 1회 실패(토큰만료 등)로 `setTickers(new Set([]))`가 되어 관심종목 화면에서 전부 사라짐. 실패 시 `null` 반환+낙관적 상태 유지로 수정. ②데이터탭 5종(technical/outlook/comparison/financial/sector) stale response race — 빠른 종목/기간 전환 시 이전 응답이 최신 덮어씀. 요청 순번(useRef) 가드. ③PriceCard change_pct 미포맷(.toFixed(2)). 검증 tsc+Vitest17+build14.
- **백엔드 리팩터링**(진단→안전·고가치순, 895 전부 green 유지): ①미사용 import/변수 청소(pyflakes clean) + `/tabs/news` 도달불가 404분기 제거. ②cron 토큰검증 3곳(push/paper/admin) 복붙→`deps.verify_cron_token` 공통 Depends. ③테스트 `_reset_sse_global`(7곳)+`client` StaticPool fixture(4곳)→conftest 통합(~100줄↓). ④tabs `(data or {}).get` 패턴 4곳→`_ticker_name` 헬퍼. ⑤paper ranking `db.get(User)` N+1→`select(User).in_(ids)` 배치.
- **비권장(안 함)**: predictor/collector/agent 파일분할(응집도 좋아 이득<리스크), 멀티워커 대응(단일워커 전제).
- **교훈**: conftest 공통화 중 test_push가 본문에서 `db.SessionLocal()` 직접 쓰는 걸 놓쳐 import 제거→테스트가 즉시 NameError로 잡음(동작보존 안전망 실증).
- **배포 후 라이브 검증**: 백엔드 재배포(502→200) + 5계층 정상 확인, 리팩터링이 라이브 무해. 프론트 재배포는 무중단. **일시적 502 관찰됨(코드 문제 아님)** — 재배포/유휴 재시작 시 `run_init`(full DB 1.8GB+FAISS 빌드)에 수십초~1분 걸려 그동안 `/health` 502→프론트 "백엔드에 연결할 수 없어요". 자동 회복(14:51 확인), 새로고침이면 됨. 영속볼륨으로 완화됐으나 재시작 자체는 가끔 발생. 계속 502면 크래시 의심(로그 확인).

## 임베딩 비교 정식화 + RAG CI 게이트 (2026-06-29, PR #102)
상세: `memory/project_ai_agent_embedding_ragas_ci.md`.
- **임베딩 비교**: `exp_embedding_ab.py`에 BGE-M3(한국어 특화 로컬) 추가, 리포트 `eval/EMBEDDING_COMPARISON.md`. 실측 dense_only MRR small 0.49/large 0.87(압도)/bge-m3 0.58. **full 파이프라인 셋 다 천장 1.0 → 현행 small 유지**(하이브리드가 임베딩 약점 메움). dense↑(PDF) 시 large. 함정: torch<2.6 .bin 차단→safetensors revision 고정, MPS OOM→cpu.
- **RAG CI 게이트**: `run_eval.py --min-hit-rate`(미달 exit1) + ci.yml `rag-eval` job(OPENAI_API_KEY secret 있을때만, 없으면 skip→green). `--no-llm --min-hit-rate 0.90`로 검색 회귀 감지. RAGAS full은 CI 제외(유료·비결정). PR #102 CI에서 rag-eval skip→SUCCESS 확인. **사용자: OPENAI_API_KEY secret 등록 시 게이트 자동 활성화.**
- **어필**: 측정 기반 RAG 엔지니어링(임베딩 정량 비교 + 검색 품질 자동 회귀 방어).

## 모바일 앱화 — Capacitor 래핑 iOS+Android (2026-07-15, 브랜치 feat/ios-capacitor, 미머지)
상세 메모리: `memory/project_ai_agent_ios_app.md`. 빌드 가이드: `frontend/IOS_APP.md`(iOS+Android 섹션).
- **계기**: 친구 재우(IT 비전공자, Windows 노트북)가 관심 → "빨리 올려 홍보·피드백" 목적(그래서 투자도). 정태민은 포트폴리오. 앱명 후보 주선생(확정·변경가능)/주교수/영차.
- **⚠️ 장비 제약(방향을 결정한 핵심)**: 태민 맥 = **MacBook Pro 16" 2019 Intel i7, macOS 14.8.7, 회사 업무용**. macOS 업그레이드 함부로 불가(업무툴/VPN/보안 깨질 위험·롤백 어려움). 최신 Xcode=macOS 15↑ 필요 → **iOS 시뮬레이터/빌드 지금 불가**(이 맥 상한은 macOS 15, 그 위 macOS 26은 Intel 지원종료). 재우는 Windows라 iOS 개발 불가(애플 정책). 둘 다 아이폰 유저. **맥 업글은 6000 회사서버와 무관**(SSH 클라이언트일 뿐).
- **PWA 이해(사용자와 정리)**: "홈화면 추가" = 라이브 URL(`radiant-abundance...`) 전체화면 실행일 뿐, 기능은 URL과 동일. 둘이 쓰기엔 PWA/URL로 충분하나 홍보·검색노출·푸시는 App Store 앱만의 강점. 라이브 URL 정상(프론트/백 200 확인).
- **결정(방향 전환)**: ①지금은 **URL/PWA로 홍보 시작**(무료·당장, 재우 메시지 초안 세션에 있음) ②**안드로이드 앱 우선**(이 맥+Android Studio로 가능, macOS 업글·윈도우·공기계 다 불필요, 에뮬레이터 테스트) ③iOS는 개인맥/새맥 생기면. Google Play $25(평생1회) vs Apple $99/년.
- **설계(Apple 4.2 회피)**: 원격 URL 래퍼 금지 — Next.js `output:"export"` 정적 번들을 기기 내장(`capacitor.config.ts` webDir=out, **server.url 미설정**), 데이터만 라이브 백엔드 fetch. 앱이 순수 클라 SPA(모든 페이지 `'use client'`, SSR/서버컴포넌트/route.ts/next-headers 전무, 이미지 일반 `<img>`)라 export 전환 무리 없음.
- **1단계 export 전환**: `next.config.ts` — `BUILD_TARGET=static`이면 `output:"export"`, 기본 `standalone` 유지 → **웹(Railway)/앱 한 코드베이스**. `images.unoptimized:true`. `package.json` `build:static`이 라이브 백엔드 URL 빌드타임 주입(`.env.local`의 localhost 이김 확인). **함정: `manifest.ts`에 `export const dynamic="force-static"` 필수** — 없으면 `/manifest.webmanifest` 동적 라우트가 export 빌드를 막음(standalone엔 무해). 15라우트 전부 정적 프리렌더, Suspense 이슈 없었음(Next16이 useSearchParams 자동 처리).
- **2단계 Capacitor**: v8(8.4.2). `npx cap add ios` → **SPM 기반이라 CocoaPods 불필요**(v8 특징, Package.swift로 플러그인 통합). 플러그인 4개(app/network/splash-screen/status-bar) v8 통일. `ios/.gitignore`가 빌드산출물(App/App/public·DerivedData·Pods) 자동 제외 → Xcode 프로젝트·SPM·자산 25파일만 커밋.
- **3단계 CORS**: `api/main.py`에 `_capacitor_origin_regex()` 헬퍼 — CORS_ORIGINS가 특정 origin으로 제한돼도 Capacitor 앱 origin을 regex로 허용. **iOS는 `capacitor://localhost`, Android WebView는 `http://localhost`(포트 없음)** 로 서로 달라 regex `^(capacitor://localhost|http://localhost)$`로 둘 다 매칭(Next dev `:3000`은 포트로 구분·제외). 인증이 Authorization 헤더라 credentials 무관. **Python 3.9라 `list[str]`/`str|None` 금지** → `List`/`Optional`. 테스트 3개.
- **4단계 4.2 마감**: `OfflineBanner.tsx`(네이티브=@capacitor/network, 웹=navigator.onLine → 오프라인 시 흰화면 대신 배너, safe-area-inset 대응) + `NativeAppInit.tsx`(StatusBar 스타일+SplashScreen.hide, `Capacitor.isNativePlatform()` 가드 + 동적 import로 웹 번들 오염 방지) + `layout.tsx` 배선 + 앱명 "주선생"(metadata/manifest). 아이콘/스플래시 `@capacitor/assets generate --ios`(소스 `frontend/assets/icon.png`=기존 512 복사).
- **Android 플랫폼 추가**(방향 전환 후): `@capacitor/android` v8 + `npx cap add android` → `android/`(4플러그인·아이콘/스플래시 74개·`android/.gitignore`가 `*.apk/*.aab/build/`·복사 웹자산 제외, 소스 77파일만 커밋). iOS와 `out/` 번들·appId·앱명 "주선생" 공유. iOS도 별도도구 없이 됐듯 Android도 CocoaPods류 불필요.
- **검증**: build:static(out/) + standalone(server.js, 웹 회귀 없음) 양쪽 OK. 백엔드 56+프론트 Vitest 17 통과. `cap sync ios`/`cap sync android` 성공. 커밋 5개(iOS feat/docs 3 + android feat + cors fix).
- **다음(사용자 몫)**: **Android 우선** — Android Studio 설치(무료, 이 macOS 14에서 OK)→`cap open android`→에뮬레이터(가상 갤럭시) Run. 공기계는 실기기 최종점검/실사용 때만(선택, 개통 불필요, 에뮬레이터로 대체). 절차 `frontend/IOS_APP.md` Android 섹션. **Google Play 제출 전**: 번들ID 확정·$25(평생1회)·**2026 신규 개인계정은 테스터 12명 14일 연속 옵트인 필요**·keystore/AAB. **iOS는 보류**(개인맥/새맥 생기면: Xcode설치→시뮬).
- **안드 배포 3경로(개념)**: ①에뮬레이터(맥 안 가상폰, 아이폰선 불가) ②진짜폰 USB ③**APK 직접배포**(Play 안 거치고 카톡/링크로 갤럭시에 설치, 심사·$25·테스터12명 skip — 홍보 초기 유용하나 "출처불명" 경고+검색노출/신뢰 없음). 우리 앱은 특수 HW 안 써 에뮬로 충분.

---

## 🎉 안드로이드 에뮬 실행 성공 + CORS 실버그 (2026-07-31 16:36~17:36)
상세 메모리: `memory/project_ai_agent_ios_app.md`. **앱이 실기기(에뮬)에서 완전 작동 실증 — Intel 맥에서 Capacitor 안드로이드 빌드·실행 가능 확인**(iOS는 CPU 제약으로 막혔지만 안드는 됨).

### Android Studio 환경 구축 (GUI 절차 — 재현용)
- 팝업 3개 순서: ①**Trust Project** ②**macOS 로컬네트워크 접근 "허용"**(Tahoe 표준, 실기기/에뮬 탐색용) ③**Gradle JVM 비호환** — AS 기본 JVM 25가 프로젝트 Gradle 8.14.3과 안 맞음(요구 8~24) → 제시된 **"Use JVM 21" 원클릭**으로 해결(`Open JVM settings` 수동설정 불필요).
- **Device Manager 위치(Android Studio Quail 3)**: 상단 기기 드롭다운엔 **없음**(Pair Devices/Troubleshoot만) → **Double Shift → "Device Manager"** 또는 View→Tool Windows. 버전마다 달라 헤맴 — 다음에 바로 이 경로로.
- **AVD**: Pixel 8 / **API 34**(UpsideDownCake, Android 14) / Google Play / **x86_64**(Intel 맥이라 arm64 아님, 1.4GB 다운로드). API 37(CinnamonBun)·"16KB Page Size" 실험 이미지는 회피(너무 최신/특수).
- AS 업그레이드 권유 알림(AGP 8.13.0, Gradle Daemon toolchain)은 **전부 무시**. 원칙: **"지금 빌드되는 상태를 건드리지 않는다"** — 목표는 앱 출시지 최신 도구 맞추기가 아님.
- ▶ Run → 첫 에뮬 부팅 1~3분(Intel이라 더 느림) → 자동 빌드·설치·실행. **debug APK 5.0MB** 생성(`android/app/build/intermediates/apk/debug/`).

### CORS 실버그 — 기존 메모리 가정이 틀렸던 사례 ⚠️
- **증상**: 앱은 떴는데 "백엔드에 연결할 수 없어요"/"연결 오류". 라이브 `/health` 200·번들 URL 주입 정상이라 앱/에뮬 문제로 보였음.
- **진단 경로**: 에뮬 ping 정상(DNS OK — `time` 값이 이상한 건 에뮬 시계버그일 뿐)·에뮬 Chrome도 접속됨 → 네트워크 아님. 에뮬엔 **`curl` 없음**. **`adb logcat`이 결정적 증거**: `Access to fetch ... from origin 'https://localhost' has been blocked by CORS policy`.
- **원인**: **Android 14 최신 WebView origin이 `https://localhost`(s 붙음)** 인데 코드는 `http://localhost`만 허용. 기존 CLAUDE.md/메모리에 "Android WebView origin은 http://localhost"라 적어뒀던 게 **실측으로 틀린 것 확인** → regex를 `^(capacitor://localhost|https?://localhost)$`로 확장(Next dev `:3000`은 포트로 구분·제외).
- **교훈**: WebView origin 같은 **런타임 값은 훈련지식/기존 메모리 가정이 아니라 logcat 실측이 진실**. (이번엔 에이전트 오판이 아니라 **진짜 버그**였고 로그로 확증 — "LLM 점검 오판" 교훈과는 구분.)
- **배포가 복잡했던 이유(중요)**: 프로덕션 main에 **Capacitor CORS 코드 자체가 없었음**(`_capacitor_origin_regex`는 7/15 feat 브랜치에서 처음 생긴 것·main 미머지). feat의 `eb02564`를 **cherry-pick 시도 → main.py·test_api.py 둘 다 충돌**(얹힐 토대가 없어서) → `--abort` 후 **main에 CORS 지원 직접 이식**(`List` import + 함수 + 미들웨어 `allow_origin_regex` 배선 + 테스트 2개) = `cdc36a5`. 결과적으로 같은 수정이 feat(`eb02564`)·main(`cdc36a5`) 양쪽에 별도 존재 → **8/01 머지 충돌의 원인이 됨**.
- **프로덕션 반영 실증**: push 후 **약 5분(폴링 18회)** 뒤 적용. `Origin: https://localhost` → `access-control-allow-origin: https://localhost` 200, `capacitor://localhost`도 200(iOS 대비 완료). 앱 재실행 후 **logcat CORS 에러 0건** + `{"connected":true,"connectionType":"wifi"}`.
- **최종 실증**: 에뮬 앱에서 "삼성전자 기술적 분석해줘" → **RAG 정상 답변**(MA 5/20/60/120·RSI 33.6·MACD·볼린저, gpt-4o-mini 표시), 상단 초록 "준비 완료".
- **유용한 명령**: `export ANDROID_HOME=$HOME/Library/Android/sdk`; `$ANDROID_HOME/platform-tools/adb logcat -d | grep -iE 'CORS|Capacitor/Console'`; `adb logcat -c`(클리어 후 재현이 진단에 효과적). **`adb shell ping`은 `timeout 15` 필수** — 안 걸면 무한대기로 툴 2분 타임아웃(실제로 당함).

## 머지 + /privacy 라이브 + 콜드스타트 UX (2026-08-01)
### feat/ios-capacitor → main 머지 (커밋 `ca45449`)
- **계기**: `/privacy`가 브랜치에만 있어 **라이브 404** — Play Console 제출 필수 URL이라 머지가 선행 조건.
- **충돌 2건 해소**(위 CORS 이중 커밋이 원인): ①`api/main.py` 주석 충돌 + **미사용 상수 `CAPACITOR_ORIGIN` 제거**(grep으로 정의 1줄뿐·regex가 대체한 죽은 코드) ②`tests/test_api.py` 같은 테스트가 양쪽에 다른 문구로 존재 → **합집합 정리**(브랜치에만 있던 통합테스트 `test_capacitor_origin_allowed_in_cors_response` 살림).
- ⚠️ **진단 과정 정정**: `git merge-tree`(구 syntax) 출력을 잘못 읽어 "충돌 없음"으로 판단했다가 실제 머지에서 충돌 2건 발생. **merge-tree 구문법 출력은 충돌 판정 근거로 부적합** — 실제 `git merge` 시도가 진실.
- **검증**: 백엔드 **911 passed**(895→911, 머지로 증가) / 프론트 tsc 0 / Vitest 17 / `build:static` **16라우트**(privacy 포함).
- **앱 번들 갱신**: 어제 APK엔 privacy 없었음(당시 `out/`이 14라우트 구버전) → `cap sync android`로 반영.
- **라이브**: `/privacy` **404→200**(내용·문의처 렌더 확인). 배포 중 백엔드 502→200 자동회복(콜드스타트 정상 케이스, 폴링 확인).
- **✅ Play용 개인정보처리방침 URL 확보**: `https://radiant-abundance-production-bdf0.up.railway.app/privacy`
- main이 feat보다 18커밋 앞섬 → **이후 작업은 main에서**(feat 브랜치 역할 종료, 삭제 미정).

### 콜드스타트 UX 개선 (브랜치 `fix/coldstart-ux`, 커밋 `b10ab89`, 미머지)
- **문제**: `streamChat`의 `onerror`가 **모든 실패를 "연결 오류가 발생했어요"로 뭉뚱그리고 즉시 포기**. Railway 유휴 재시작(`run_init`: full DB 1.8GB + FAISS) 중 502는 잠시 후 되는데도 실패로 보임 → **에뮬에서 2회 재현**, 스토어 신규 사용자의 첫인상이 됨.
- **수정** (`lib/api.ts`·`lib/types.ts`·`app/page.tsx`):
  - 재시도 가능 코드(408/425/429/500/502/503/504)이고 **아직 토큰 미수신**이면 콜드스타트로 간주 → **4초 간격 5회 자동 재시도**(최대 ~20초).
  - **`gotData` 가드**: 토큰을 한 번이라도 받은 뒤 실패는 재시도 금지(답변 중복/뒤섞임 방지) → 문구도 "답변이 중간에 끊겼어요"로 분기.
  - **abort 연동**: 취소 시 예정된 재시도도 취소(`ctrl.signal.aborted` 체크).
  - **`onStatus` 콜백 신설**(StreamCallbacks): 재시도 중엔 에러(빨간 문구) 아니라 **"서버를 깨우고 있어요… (n/5)"** 진행 상태로 표시.
  - health 폴링: 초반 실패는 **"서버를 깨우고 있어요 (최대 1분)"**, 10회(≈30초) 초과 시에만 연결 실패 단정.
  - 문구 통일 **"백엔드"→"서버"**(사용자에게 내부 용어 노출 제거).
- **검증 2층 (mock만 믿지 않음 — 과거 교훈)**: mock 4개(재시도/소진/비콜드스타트/abort) + **실제 HTTP 1개** — 가짜 백엔드(첫 2회 502→이후 정상 SSE, `scratchpad/fake502.py`)에 진짜로 붙어 답변 도달 확인(8초=실제 대기 2회). 프론트 **22 passed**(17→22), tsc 0, build:static 16라우트.
- ⚠️ 한계: Playwright 없어 **브라우저 육안 확인 미실시**. 단 `onStatus`→`patchLastAssistant({status})`는 기존 도구 상태줄과 동일 경로라 렌더는 검증된 경로.
- **미배포** — 머지·배포 시 라이브 웹 + 다음 APK 빌드에 함께 반영.

## 📸 블로그 9편(Phase G 앱화) 스크린샷 체크리스트 — 포스팅 완료까지 유지
사용자 요청(2026-08-01): **앞으로 스크린샷 찍어두면 좋은 것을 미리미리 알려줄 것.** 블로그 포스팅 완료 시까지 이 목록 유지·갱신. 상세 메모리: `memory/project_ai_agent_blog9_screenshots.md`.

**⚠️ 지금 안 찍으면 다시 못 찍는 것(1회성·최우선)**
| # | 장면 | 왜 필요 | 시점 |
|---|---|---|---|
| S1 | **Play Console 등록/결제 $25 화면** | 1회성, 지나가면 재현 불가 | Play 등록 시 |
| S2 | **keystore 생성 터미널 출력** (비번 입력칸은 가림) | 1회성. "가장 조심" 서사의 핵심 | keystore 작업 시 |
| S3 | **테스터 12명 14일 옵트인 진행 화면**(인원/일수 카운터) | 2026 신규계정 최대 허들. 진행 중에만 존재 | 테스트 트랙 운영 중 |
| S4 | **AAB 업로드·심사 제출/승인 화면** | 1회성. 편의 결말 | 제출 시 |
| S5 | **스토어 실제 등록 페이지**(주선생 공개된 모습) | 편 마무리 대표 이미지 | 출시 후 |

**이미 확보됨(재현 가능하나 있으면 좋음)**
- ✅ Gradle JVM 비호환 팝업("Use JVM 21") — 삽질 서사용, 확보
- ✅ Device Manager AVD 생성(Pixel 8/API 34) — 확보
- ✅ 에뮬에 앱 첫 실행 성공 화면 — 확보
- ✅ **"연결 오류" 떴던 화면** — 콜드스타트/CORS 편의 before. **버그 화면은 고치면 못 찍음 → 확보해둔 게 다행**
- ✅ **CORS 수정 후 RAG 정상 답변 화면**(RSI 33.6 등) — after 대비

**아직 안 찍었고 지금 찍을 수 있는 것(권장)**
| # | 장면 | 용도 |
|---|---|---|
| S6 | **`adb logcat` CORS 에러 원문** 터미널 | "logcat이 결정적 증거" 대목. 지금 재현 가능(CORS regex 임시 되돌리면) — 다만 굳이 안 해도 로그 텍스트는 이 문서에 보존됨 |
| S7 | **콜드스타트 "서버를 깨우고 있어요" 상태 표시** | 개선 after. **배포 후 유휴 상태에서 첫 요청 때만 보임 → 놓치기 쉬움** |
| S8 | **라이브 `/privacy` 페이지** | 개인정보 동의 대목 |
| S9 | **회원가입 동의 체크박스**(미동의 시 버튼 disabled) | 3중 차단 설명 |
| S10 | 에뮬에서 8탭 각각(기술/재무/비교/전망/섹터/뉴스/가상투자) | "앱에서도 전 기능" 근거. 여유 있을 때 |
| S11 | Android Studio 프로젝트 트리(capacitor 플러그인 4개 보이는 상태) | 래핑 구조 설명 |

**촬영 팁**: 에뮬 스크린샷은 Device Manager 카메라 아이콘 또는 `adb exec-out screencap -p > shot.png`. Play 스토어 등록용 스크린샷(폰 2장+)은 어차피 필요하니 **S10 찍을 때 같이** 확보하면 일이 줄어듦.

### 📌 다음 ToDo (사용자 결정으로 보류)
1. **keystore 생성** (`ANDROID_RELEASE.md` 5단계) — `keytool -genkey -v -keystore ~/jusunsaeng-release.keystore -alias jusunsaeng -keyalg RSA -keysize 2048 -validity 10000`. **사용자가 직접 입력해야 하는 작업**(비밀번호가 대화 로그에 남으면 안 됨·분실 시 앱 업데이트 영구 불가). ~~이후 제 작업분 = key.properties + build.gradle 서명 배선~~ → **2026-08-20 완료**(아래 참조).
2. ~~`fix/coldstart-ux` 머지·배포~~ → **2026-08-03 머지 완료**(`f2faf09`).
3. ~~아이콘 1024~~ → **2026-08-20 완료**. 스크린샷 2장+·Play 등록 $25·**테스터 12명 14일 옵트인(실질 최대 허들)**.

---

## 릴리스 서명 배선 + AAB 파이프라인 검증 (2026-08-20, 브랜치 `chore/android-signing-prep` `7867fc7`, 미푸시)

**세션 성격**: 17일 공백 후 복귀. 개발은 8-03 이후 멈춰 있었고 그 사이 커밋 17개는 **전부 자동 데이터 수집**(`chore: update deploy data`). keystore(사용자 직접 작업) 앞뒤로 내가 할 수 있는 준비를 마무리.

### 복귀 시 상태 점검 (전부 정상)
- 로컬 main이 origin보다 **17커밋 뒤**였음 → `git pull --ff-only`로 동기화. 17개 전부 자동수집분(신규 개발 0).
- 라이브: 백엔드 `/health` 200, 프론트 `/` 200, **`/privacy` 200**(Play 제출용 URL 유효 유지).
- 데이터 최신일 **20260819**(ETF 769·주식 1843), GitHub Actions 자동수집 **5/5 success**(8-15~19).
- **의미**: 17일간 무개입으로 자동수집·라이브가 유지됨 → 포트폴리오에서 "만들었다"가 아니라 **"운영했다"**의 근거. 블로그 9편에 쓸 만한 사실.

### ⚠️ 보안 이슈 1건 실제 발견·수정 (이번 세션 최대 수확)
- **Capacitor 안드로이드 템플릿의 `.gitignore`는 keystore 줄이 주석 처리돼 있음**:
  ```
  # Uncomment the following lines if you do not want to check your keystore files in.
  #*.jks
  #*.keystore
  ```
  게다가 `key.properties`는 **아예 항목이 없었음**(루트 `.gitignore`에도 없음).
- 그대로 서명 배선을 했으면 **릴리스 서명 비밀번호가 공개 리포에 커밋될 수 있었음**(유출 시 제3자가 이 앱으로 위장한 앱에 서명 가능 — 되돌릴 수 없는 종류의 사고).
- 수정: 주석 해제 + `key.properties` 추가.
- **가정 아닌 실측으로 검증**: 더미 `key.properties`·`test-dummy.keystore`를 실제로 만들고 `git check-ignore -v`로 차단 확인 후 삭제. 커밋 직전 `git diff --cached --name-only | grep -iE 'key\.properties$|\.keystore$|\.jks$'`로 혼입 0 재확인.

### 조건부 서명 배선 (`android/app/build.gradle`)
- `rootProject.file("key.properties")` 존재 여부로 분기 → **파일 없으면 릴리스도 미서명 빌드**. 로컬/CI/다른 머신에서 빌드가 깨지지 않게 하는 게 핵심(무조건 서명하면 keystore 없는 환경에서 전부 실패).
- `signingConfigs { if (hasReleaseSigning) { release {...} } }` + `buildTypes.release`에서 조건부 `signingConfig` 지정.
- `android/key.properties.example` 신설 — 채울 항목만(실값 없음). `storeFile`은 **절대경로**(gradle에서 `~` 확장 안 됨) 주의 명시.

### AAB 드라이런 (keystore 없이 파이프라인 전체 검증)
- `npm run build:static` → `npx cap sync android` → `./gradlew bundleRelease` **BUILD SUCCESSFUL (57s)**, `app-release.aab` **3.6MB**.
- 산출물 검증: `capacitor.config.json`의 appId **`ai.jusunsaeng.app`** / appName **`주선생`**, `/privacy` 포함(엔트리 8건).
- ⚠️ **AAB에 서명 블록이 없는 것은 정상** — 처음엔 `META-INF/*.RSA`를 찾다가 "서명 실패?"로 의심했으나, **AAB는 APK와 서명 구조가 다르고**(jarsigner 블록은 실제 키 설정 시에만 생김) keystore가 없으니 `signReleaseBundle`이 no-op으로 지난 것. 즉 **디버그 키로 몰래 서명되지 않았다는 뜻이라 오히려 의도한 동작**(디버그 서명 AAB는 Play가 거부). 검색 중 나온 `base/root/META-INF/*.version`은 라이브러리 버전 파일로, 서명과 무관 — 이걸 서명 흔적으로 오독하지 말 것.
- gradle 환경: `JAVA_HOME=~/Library/Java/JavaVirtualMachines/jbr-21.0.11/...`(AS 기본 JVM 25는 Gradle 8.14.3과 비호환 — 7-31 "Use JVM 21"과 같은 이유), `ANDROID_HOME=$HOME/Library/Android/sdk`, aapt2는 `$ANDROID_HOME/build-tools/36.0.0/aapt2`.

### 회귀 검증
- 백엔드 **911 passed**(기존 baseline과 정확히 일치 — 서명 배선은 파이썬 코드 무관이나 확인), 프론트 **22 passed**, `tsc` 0, `build:static` 정상(`out/privacy.html` + 라이브 백엔드 URL 주입 확인).
- 라우트 수 표기 주의: 빌드 로그 목록은 14줄로 보이지만 실제 HTML은 privacy 포함 전부 생성됨(로그 표기와 산출물을 따로 확인할 것).

### 사용자 질문 3건에 대한 판단 (기록 — 다음 세션에서 재논의 방지)
1. **"배포 + 블로그로 마무리?" → 찬성.** 근거: ①Phase 0~F 완료·테스트 911·Hit Rate 100%·라이브 운영 실증(17일 무개입) ②재우 하차로 원동기 절반 소멸, 남은 목적=포트폴리오+홍보이고 스토어 출시 1회로 달성 ③남은 후보(다종목비교·스크리너)는 "기능 하나 더"일 뿐 이력 한 줄이 새로 안 생김. **단 테스터 12명 14일이 진짜 관문** — 못 모을 것 같으면 내부테스트까지만 하고 블로그를 "제출까지의 전 과정"으로 쓰는 것도 완결로 충분(흐지부지가 최악).
2. **"GitHub private으로 돌려야?" → 하지 말 것(반대).** ①포트폴리오는 남이 봐야 가치 있음 — private면 면접에서 링크 못 보여주고, 블로그 8편이 가리키는 코드가 404면 시리즈가 반쪽 ②보안상 불필요 — 7/31 실증대로 실제 `.env` 미추적·시크릿은 Railway에만·노출은 `NEXT_PUBLIC_API_BASE`(공개OK)뿐 ③유일한 구멍이던 keystore/key.properties를 이번에 막음. private가 맞는 건 "상용화해서 로직 감추기"뿐인데 현 방향과 불일치.
3. **"배포 전 리팩터링 필요?" → 불필요.** ①7-10 #110에서 이미 한 라운드(프론트 실버그3+백엔드 중복제거·N+1, 순 -81줄) ②그 이후 **신규 코드가 사실상 없음**(17커밋 전부 자동수집)이라 리팩터링 대상 자체가 없음 ③출시 직전 리팩터링은 리스크만 추가 — 지금이 "에뮬에서 RAG 답변까지 실증된 작동 상태"이고, 7-31 안드 작업의 원칙 **"빌드되는 상태를 건드리지 않는다"** 적용. 대신 값어치 있는 건 **출시 직전 최종 회귀 검증**(이번에 911/22/tsc0/AAB로 수행).

### 📌 다음 세션 ToDo (2026-08-20 사용자 결정 — "다음주 여유있을 때")
1. ~~`chore/android-signing-prep` 브랜치 푸시·머지~~ → **2026-08-20 완료** (PR #123 머지 `3083cb2`, CI green test 2m38s·rag-eval pass, 브랜치 삭제, origin/main 시크릿 0 확인).
2. **keystore 생성 — 사용자 직접**. 📸 **터미널 화면은 1회성이라 캡처 먼저**(블로그 S3). 입력 항목표는 `ANDROID_RELEASE.md` 5단계에 정리(실명 싫으면 CN=`Jusunsaeng`, 국가=KR, 나머지 엔터 가능). **비밀번호는 대화에 알려주지 말고** `key.properties`에 직접 기입 → 이후 `./gradlew bundleRelease` 한 방으로 서명 AAB.
3. 스크린샷(에뮬 `adb exec-out screencap -p > shot.png`, Play용 폰 2장+와 겸용) → Play $25 등록 → **비공개 테스트 트랙 업로드** → 테스터 12명 14일 → 프로덕션 승격.
4. 블로그 9편 집필. 스크린샷 체크리스트는 위 "📸 블로그 9편" 섹션 유지.

---

## 🔑 테스터 12명/14일 요건 — 조사 결과 (2026-08-21, 공식문서+실무자료 확인)

**대상**: 2023-11-13 이후 생성된 **개인** 개발자 계정(조직 계정은 면제). 태민님은 개인 계정이라 해당.

### 형식 요건 vs 실질 심사 (2층 구조 — 이게 핵심)
| 층 | 내용 | 위반 시 |
|---|---|---|
| **형식 요건**(공식 문서 문자) | 12명이 **14일 연속 옵트인 유지** | 카운터 리셋 |
| **실질 심사**(프로덕션 승격 신청서) | 테스터가 **실제로 앱을 썼는지**를 Play Console 통계와 대조 | "더 테스트하세요" 반려 |

- **공식 문서는 "opted in continuously"만 요구**하고 사용 의무를 명시하지 않음. 그러나 14일 후 **프로덕션 접근 신청서**에서 "테스터가 모든 기능을 써봤는지", "사용 패턴이 실제 프로덕션 유저와 비슷했는지"를 묻고 **심사자가 답변을 Console 실제 지표와 대조**함.
- **실무 결론: 설치만으론 반려됨.** 최다 반려 사유가 **"insufficient testing engagement"**(옵트인했지만 앱을 안 연 테스터). "12명 옵트인 + 세션 0"은 확정 반려.
- **안전 기준: 14일간 매일(최소 이틀에 한 번) 앱 열기.**

### 리셋 함정
- **앱 삭제(uninstall) → 옵트인 카운트 감소 → 14일 시계 리셋.** 가장 치명적.
- 설치했지만 안 열기 → 카운트는 유지되나 engagement 그래프가 평평해져 승격 심사에서 반려.
- **12명이 같은 14일 창에 겹쳐야 함**(누적 12명 ❌). 7일차에 1명 이탈 → 12명 미달 → 리셋.
- → **12명이 아니라 15~16명 여유 있게 모으는 게 정석.**

### 지인에게 부탁할 때 문구
"앱 깔아만 놔줘" ❌ → **"2주 동안 하루에 한 번만 앱 열어서 종목 하나 검색해줘. 그리고 2주 동안 절대 지우지 마."** ⭕
- 주식 앱이라 유리: "관심종목 등록해두고 장 열릴 때 확인해봐"가 자연스러운 사용 패턴으로 포장됨.

### ❌ 유료 대행 업체 (쓰지 말 것)
- 시장 존재함($15~30, 몇 시간~며칠 내 12명): testerscommunity.com, 20apptester.com, primetestlab.com, testfi.app, 12testers14days.pro 등.
- **리스크가 비대칭**: Google이 2026년 집중 단속 중 — Play Services가 하드웨어를 깊이 검사(x86을 ARM으로 위장, 배터리 무감소, 가속도계 데이터 부재)해 에뮬레이터를 플래그. 걸리면 **프로덕션 접근 거부 + 개발자 계정 영구 정지**. 업체가 에뮬 농장을 쓰는지 발주자는 확인 불가인데 대가는 발주자가 치름 → **$20 아끼려 계정을 거는 거래**.
- 게다가 대행 테스터는 앱에 관심 없어 최소한만 하거나 안 함 → **engagement 부족으로 반려**되는 최악 조합이 흔함.
- 목적(포트폴리오·완결 경험)과도 불일치 — 블로그/면접에 쓸 대목이 아님.

### ⚠️ 품앗이(상호 테스트) — 태민님은 참여 불가
- 존재함: 네이버 카페(안드로이드 개발자), 오픈카톡방("구글 플레이 테스터"), Reddit `r/androiddev`·`r/AndroidClosedTesting`, Discord 인디 개발자 서버. **유료 대행과 성격이 다르고 정책상 문제없음**(실제 사람+실제 기기라 Google이 잡으려는 대상이 아님, 상대도 자기 앱을 통과시켜야 해서 성실).
- **그런데 태민님은 아이폰 유저 → 남의 안드로이드 앱을 설치할 기기가 없음 → 갚을 수가 없음.** 에뮬레이터는 카운트 안 됨(하드웨어 검사). 받는 쪽만 하는 건 커뮤니티가 걸러내고, 결국 유료 대행과 같은 위치로 회귀.
- → **태민님의 유일한 정직한 경로 = 갤럭시 쓰는 지인 12명.**

### 동원 가능 풀 — ⚠️ 매우 제한적 (2026-08-21 사용자 확인)
**사용자 확인 사항: 대학 동기·선후배 없음, 재우 없음.** 앞서 이 둘을 풀에 넣었던 것은 잘못된 가정.
- 남은 지인 풀 = **회사(오리누) 동료 + 가족·친척** 정도. 그마저 갤럭시 사용자로 한정되면 **12명은 사실상 불가능에 가까움.**
- → **품앗이 커뮤니티가 주력이어야 하고, 지인은 보조**로 봐야 함(원래 판단의 반대). 아래 "모집 채널" 참조.

### 📍 모집 채널 조사 (2026-08-21) — 실행 순서
**⚠️ 직전 판단 정정**: "아이폰 유저라 품앗이 참여 불가"라고 단정했으나, **테스트잇에 안드로이드 폰 없이 크레딧 버는 경로가 있음**을 확인. 품앗이가 완전히 닫힌 게 아니었음.

| 순위 | 채널 | 비용 | 아이폰 유저 가능? | 비고 |
|---|---|---|---|---|
| ⭐1 | **네이버 카페** `cafe.naver.com/devsharing` ("안드로이드 비공개 테스터" 검색) | 무료 | 협의 여지 | **반나절에 12명 전원 모집 실증** |
| ⭐2 | **테스트잇** `test.it.kr` | 무료(가입 1,000P) | **⭕ 웹사이트 테스트로 크레딧** | **B 연속형 필수** |
| 3 | 카톡 오픈채팅 / `테스터 품앗이` 앱 / LaunchPad(apptesters.cc) | 무료 | 채널별 | LaunchPad는 초기단계(등록 앱 0건) |
| 4 | Reddit `r/AndroidClosedTesting`·`r/androiddev`·Discord | 무료 | 상호교환 필요 | 영어·품질 편차 |
| ❌ | 크몽·Fiverr·Upwork 유료 대행 | $15~30 | — | 저가는 에뮬·봇 → **계정 정지** |

- **테스트잇이 핵심 발견**: 크레딧 기반 품앗이인데 **웹사이트 테스트(PC에서 남의 사이트 검수)로 크레딧 획득 가능** → 안드로이드 기기 없이도 갚을 수 있음. 태민님 QA·버그리포팅 강점 활용 가능. **단 "B 연속형"(14일 3회 인증) 모집만 12/14 요건 충족** — A 일반형(1회)은 미충족. 플랫폼도 "중간 opt-out 리셋 → 2~3명 여유" 경고. 규모가 작아(앱 모집 4건 수준) 카페 병행 필요.
- **실행 권장(2026-08-21 수정)**: 지인 풀이 사실상 없으므로(위 참조) **품앗이 커뮤니티가 주력**. 네이버 카페 + 테스트잇을 **동시에** 돌려 15~16명 확보하고, 회사 동료·가족은 보조로 채움. 단일 채널 의존 금지(이탈 1명이면 리셋).
- **아이폰 유저 + 지인 없음 조합이므로 "갚을 수단"이 관건**: 테스트잇 웹사이트 테스트로 크레딧을 버는 경로가 실질적으로 유일한 자립 수단 → **여기가 가장 먼저 확인해야 할 채널**. 카페 품앗이도 "제 앱은 못 깔아드리지만 웹/QA로 돕겠다"는 식의 제안이 통할지 문의해볼 가치 있음.

### ⚠️ 실전 함정 (실제 사례)
- **"테스터 이메일 등록만 하면 된다"는 착각**: 어느 팀은 등록만 받고 끝냈다가 "**다운로드 수가 없으면 프로덕션 출시 권한 신청이 거절될 수 있다**"는 걸 뒤늦게 알고 전원에게 다시 연락해 설치를 부탁해야 했음([velog @bcgo99](https://velog.io/@bcgo99/안드로이드-앱-배포기)). → **등록 → 옵트인 → 설치 → 매일 사용**까지가 한 세트.
- 지인 부탁이 **심리적으로 부끄럽다**는 후기가 공통적 → 품앗이 커뮤니티는 서로 같은 처지라 이 부담이 없다는 게 실질적 장점.

### 내부 테스트 = 폴백 (포기 아님)
- 내부 테스트 트랙: **최대 100명, 12명/14일 요건 면제**. keystore·서명 AAB·Play Console 업로드·심사 통과·링크 배포 전부 경험 가능.
- **단 "Google Play 출시"라고 쓸 수 없음** — 이력서에서 "Play Console 등록·심사 통과"는 설명이 필요한 문장이고, 면접에서 "왜 정식 출시는 안 하셨어요?" 질문을 유발(답이 기술 이유가 아니라 인맥 이유라 궁색). 검색 노출·링크 수명도 차이.
- **⚠️ 2026-08-20 세션에서 "검색 노출 하나만 없다"고 정리한 것은 안이했음 — 사용자 지적으로 정정.** 실제 차이는 포트폴리오 문장의 급 차이.

### ✅ 결정 (2026-08-21): 프로덕션 정식 출시를 목표로 한다
사용자 의사: **"포트폴리오는 급하지 않지만 이거 자체를 제대로 끝내버리고 싶다."** → 내부 테스트 타협 없이 **프로덕션 승격까지 완주**.
- **핵심 통찰: 다음주 할 작업은 어느 쪽이든 동일하다.** keystore → 서명 AAB → Play $25 → 업로드까지는 프로덕션이든 내부테스트든 같음. 업로드를 **비공개 테스트(closed testing) 트랙**으로 하면 그 시점부터 12명 카운터가 돌기 시작 → **지금 결정할 필요 없이 업로드까지 밀어붙이면 됨.**
- **"14일 대기"와 "다른 프로젝트 개발"은 충돌하지 않음.** 14일은 대기 시간이고 매일 앱을 여는 건 지인들이 함. 태민님은 카운터만 가끔 확인. (2026-08-20 세션에서 이 둘을 대립시킨 것은 틀린 판단이었음 — 정정.)
- 병행 작업: **갤럭시 지인 명단 세어보기**(카톡 프로필로 대략 파악) → 15~16명 확보 목표.
- 정말 안 되면 그때 내부 테스트로 선회(손실 0). **$25는 평생 1회·유효기간 없음**이라 나중 승격도 가능.

---

_2026-08-21 (**테스터 12명/14일 요건 조사 + 프로덕션 정식 출시로 확정**). 코드 변경 없음(조사·의사결정 세션). **① PR #123 머지 완료**(`3083cb2`, CI green — test 2m38s·rag-eval pass, 브랜치 삭제, **origin/main 시크릿 0 실측 확인**: 템플릿만 추적·비번 필드 빈 값). **② 테스터 요건 = 2층 구조**(공식문서+실무자료 확인): 형식요건은 "12명 14일 연속 옵트인"뿐이지만, 14일 후 **프로덕션 접근 신청서**에서 "테스터가 모든 기능을 썼는지"를 묻고 **심사자가 Play Console 실제 지표와 대조** → **설치만으론 반려**(최다 반려사유 = "insufficient testing engagement", 옵트인+세션0은 확정 반려). **안전기준=14일간 매일 앱 열기**. 리셋 함정: **삭제 시 카운트 감소→시계 리셋**(가장 치명적), 12명이 **같은 14일 창에 겹쳐야**(누적❌, 7일차 1명 이탈→리셋) → **15~16명 여유 확보가 정석**. 부탁 문구는 "깔아만 놔줘"❌ → **"2주간 하루 한 번 열고 절대 지우지 마"**⭕(주식앱이라 "관심종목 등록하고 장 열릴 때 확인"으로 자연스럽게 포장). **③ 유료 대행 = 쓰지 않기로**: 시장 존재($15~30)하나 Google이 2026년 집중단속(하드웨어 검사로 에뮬 플래그 — x86 위장·배터리 무감소·가속도계 부재) → 걸리면 **계정 영구 정지**. 업체의 에뮬 사용 여부는 발주자가 확인 불가인데 대가는 발주자가 치름 = **$20 아끼려 계정 거는 거래**. 게다가 대행 테스터는 engagement 부족으로 반려되는 최악 조합 흔함. **④ 품앗이 = 정책상 문제없으나 태민님은 참여 불가**: 네이버카페/오픈카톡/Reddit `r/androiddev` 등에 존재하고 실제사람+실제기기라 단속 대상 아님(상대도 자기 앱 통과해야 해 성실). 그런데 **아이폰 유저라 남의 안드로이드 앱을 깔 기기가 없어 갚을 수 없음**(에뮬은 카운트 불가) → 받는 쪽만 하면 커뮤니티가 걸러내고 유료대행과 같은 위치로 회귀. **→ 유일한 정직한 경로 = 갤럭시 지인 12명**(한국 갤럭시 점유율 60~70%라 지인 20명 중 12~14명 가능성. 회사 오리누 동료·가족·대학동기·재우[하차했으나 테스터는 가능]). **⑤ ⚠️두 건 정정**: (a) 8-20에 내부테스트와 프로덕션 차이를 "검색 노출 하나뿐"이라 정리한 것은 **안이했음** — 사용자 지적대로 **"Google Play 출시"라 쓸 수 있느냐**의 급 차이이고, 내부테스트는 면접에서 "왜 정식출시 안 했나"를 유발(답이 인맥 이유라 궁색). (b) 8-20에 "14일 대기"와 "다른 개발 시작"을 대립시킨 것도 **틀림** — 14일은 대기시간이고 매일 여는 건 지인들이 하므로 **충돌하지 않음**. **⑥ ✅결정: 프로덕션 정식 출시 완주**(사용자: "포트폴리오는 급하지 않지만 이거 자체를 제대로 끝내버리고 싶다"). **핵심: 다음주 할 작업은 어느 쪽이든 동일** — keystore→서명AAB→Play $25→업로드까지 같고, **비공개 테스트 트랙으로 업로드하면 그 시점부터 12명 카운터가 돎** → 지금 결정 불필요, 업로드까지 밀어붙이면 됨. 병행: 갤럭시 지인 명단 세기(15~16명 목표). 안 되면 내부테스트 선회(손실0·$25 평생1회 유효기간 없음). 상세는 위 "🔑 테스터 12명/14일 요건" 섹션_

_2026-08-20 (**릴리스 서명 배선 + AAB 파이프라인 검증**, 브랜치 `chore/android-signing-prep` `7867fc7` → **PR #123으로 머지 완료** `3083cb2`). 17일 공백 후 복귀 — 그사이 커밋 17개는 **전부 자동수집**(신규 개발 0), 로컬 main이 17커밋 뒤여서 pull. **복귀 점검 전부 정상**: 라이브 백/프론트/`/privacy` 200, 데이터 최신일 **20260819**(ETF769·주식1843), 자동수집 **5/5 success** → **17일 무개입 운영 실증**(블로그 소재: "만들었다"가 아니라 "운영했다"). **① ⚠️보안 이슈 1건 실제 발견·수정**: Capacitor 템플릿 `.gitignore`는 `#*.jks`/`#*.keystore`가 **주석 처리**돼 있고 `key.properties`는 **항목 자체가 없었음** → 그대로 서명 배선했으면 **릴리스 서명 비번이 공개 리포에 커밋**될 수 있었음(유출 시 앱 위장 서명 가능·되돌릴 수 없는 사고). 주석 해제+`key.properties` 추가 후 **더미 파일로 `git check-ignore` 실측 검증**(가정 아님) + 커밋 직전 스테이징 grep으로 혼입 0 재확인. **② 조건부 서명 배선**: `key.properties` 있으면 릴리스 서명, **없으면 미서명 빌드로 폴백**(무조건 서명하면 keystore 없는 로컬/CI가 전부 깨짐). `key.properties.example` 신설(`storeFile`은 절대경로 — gradle은 `~` 미확장). **③ AAB 드라이런 성공**: build:static→cap sync→`bundleRelease` **BUILD SUCCESSFUL 57s**, **3.6MB**, appId `ai.jusunsaeng.app`·앱명 `주선생`·`/privacy` 포함 확인. ⚠️**AAB 무서명은 정상** — `META-INF/*.RSA` 없다고 서명실패로 의심했으나 AAB는 APK와 서명구조가 다르고 keystore 없으니 `signReleaseBundle`이 no-op, 즉 **디버그키로 몰래 서명 안 됐다는 뜻**(디버그 서명 AAB는 Play 거부)이라 의도된 동작. `base/root/META-INF/*.version`은 라이브러리 버전파일로 서명과 무관 — 오독 금지. **④ 아이콘 1024 생성**(512 업스케일 상태 해소). **⑤ 회귀 all green**: 백엔드 **911**·프론트 **22**·tsc0·`out/privacy.html`+백엔드URL 주입. **⑥ 사용자 질문 3건 판단(재논의 방지)**: 배포+블로그로 **마무리 찬성**(단 테스터 12명이 진짜 관문, 못 모으면 내부테스트+"제출까지의 전과정" 블로그로 완결) / GitHub **private 전환 반대**(포트폴리오는 남이 봐야 가치·시크릿은 이미 다 밖에 있고 유일 구멍인 keystore를 이번에 막음) / **리팩터링 불필요**(7-10 #110에서 했고 이후 신규코드 없음, 출시직전 리팩터링은 리스크만 — "빌드되는 상태를 건드리지 않는다"). 다음: 브랜치 푸시·머지 → **keystore(사용자 직접·📸1회성 캡처 먼저)** → 스크린샷 → Play $25 → 테스터 12명 14일 → AAB 제출 → 블로그 9편_

_2026-08-01 (**머지 + /privacy 라이브 + 콜드스타트 UX**). **① feat/ios-capacitor→main 머지 완료** `ca45449` — 계기는 `/privacy`가 브랜치에만 있어 **라이브 404**(Play 제출 필수 URL). 충돌 2건 해소(원인=CORS 수정이 feat `eb02564`·main `cdc36a5` 양쪽에 별도 존재): main.py 주석+**미사용 상수 `CAPACITOR_ORIGIN` 제거**(죽은 코드), test_api.py **합집합 정리**(브랜치 통합테스트 살림). ⚠️`git merge-tree` 구문법 출력을 오독해 "충돌 없음"으로 판단했다가 실제 충돌 발생 — **실제 `git merge`가 진실**. 검증 백엔드 **911 passed**(895→911)·tsc0·Vitest17·build:static 16라우트. `cap sync android`로 앱 번들에 privacy 반영(어제 APK엔 없었음). 라이브 `/privacy` **404→200** 확인, 배포 중 백엔드 502→200 자동회복. **✅Play용 처리방침 URL 확보**. 이후 작업은 main에서(main이 feat보다 18커밋 앞섬). **② 콜드스타트 UX** 브랜치 `fix/coldstart-ux` `b10ab89` **미배포** — `streamChat.onerror`가 모든 실패를 "연결 오류"로 뭉개고 즉시 포기하던 것(에뮬 2회 재현)을 재시도가능코드+토큰미수신 시 **4초×5회 자동 재시도**로, `onStatus` 신설해 **"서버를 깨우고 있어요"** 진행표시(빨간에러 아님). `gotData` 가드로 토큰 수신 후엔 재시도 금지(중복방지), abort 연동, health 폴링도 10회까지 단정 보류, 문구 "백엔드"→"서버". **검증 2층**: mock 4개 + **실제 HTTP 1개**(가짜 백엔드 502·502·200에 진짜 접속, 8초=실대기 2회) → 프론트 **22 passed**(17→22). Playwright 없어 브라우저 육안확인은 미실시(렌더 경로는 기존 상태줄과 동일). **③ 📸 블로그 9편 스크린샷 체크리스트 신설**(사용자 요청 — 포스팅 완료까지 유지·미리 알려주기): 1회성 최우선 5건(Play $25결제·keystore터미널·테스터12명카운터·AAB제출·스토어등록페이지) + 확보분(JVM팝업·AVD·앱첫실행·**"연결오류" before**·CORS후 정상답변) + 지금가능 6건(콜드스타트 after S7은 배포후 유휴때만 보임·주의). 상세 memory/project_ai_agent_blog9_screenshots. **④ 다음 ToDo**: keystore(사용자 직접 입력 — 비번이 로그에 남으면 안 되고 분실 시 업데이트 영구불가, 이후 제 몫은 key.properties+build.gradle 서명배선·gitignore·AAB) → coldstart 머지·배포 → 아이콘1024·스크린샷·Play$25·테스터12명14일_

_2026-07-31 세션후반 (개인정보 동의 절차 코드 구현 — 앱 출시 요건). **목표 재확인**: 앱 출시 완주 + 블로그 9편(Phase G 앱화 편, 이미 8편 완성돼 있음)으로 정리. 지금 세션은 카드 없이 되는 개발분부터. **① 로그인은 손 안 댐**: 현재 선택제(`get_current_user_optional`, 비로그인도 전 기능)가 최선 — 필수화는 이탈↑·심사 불리라 유지. **② 개인정보처리방침 페이지 신설** `frontend/src/app/privacy/page.tsx`(/privacy, 정적 export 16번째 라우트): 8섹션(수집항목/목적/보관기간/제3자/이용자권리/안전성/문의처 jtm@flickdone.com/고지). 실제 수집과 일치(이메일·비번·성별 필수 / 나이대·닉네임 선택 / 관심종목·가상투자·대화이력 이용중생성), "이름·주민번호·계좌 안 받음·가상투자=모의" 명시. **③ 회원가입 동의 체크박스** `login/page.tsx`: signup 모드만 표시, /privacy 링크(새탭), **미동의 시 3중 차단**(버튼 disabled + submit 가드 + 에러). 모드 전환 시 agreed 리셋. **④ 성별=필수 유지 결정**(완화 안 함 — 사용처[통계·맞춤] 있고 처리방침 명시로 방어). **⑤ 추가 수집 안 하기로**: 최소수집 원칙(법적·심사·이탈 리스크). 현 항목 다 사용처 있어 적정. "데이터 더 쌓기"는 개인정보 아닌 익명 행동로그 영역이고 사용자 늘면 그때. **검증**: build:static 16라우트(privacy 포함) 통과·tsc 에러0·privacy 페이지 렌더 스크린샷 확인. 다음(사용자): Android Studio 설치→에뮬 빌드→keystore→Play등록. 상세: ANDROID_RELEASE.md_
_2026-07-31 (재우 하차 → 정태민 단독, 안드로이드 앱 1개 출시로 결정 + 보안점검 + 번들ID 통일). **① 방향 확정**: 친구 재우가 이번 앱화에서 빠짐 → 앱화 원동기(재우 협업·학습)의 절반 소멸, 남은 목적=포트폴리오+홍보. 선택지 A(안드로이드 1개 내고 마무리) vs B(웹/PWA로 그만) vs C(iOS 나중) 장단점 정리 후 **A 확정**(스토어 출시 경험/이력 한 줄 목적). 본인 아이폰이라 안드로이드는 에뮬로만 확인·본인이 스토어에서 못 써보는 어색함은 감수. **② Android 번들ID 통일 완료**: `com.example.etfrag`→`ai.jusunsaeng.app` — 파일 4곳(build.gradle namespace/applicationId·strings.xml package_name/custom_url_scheme·capacitor.config.json) + **자바 패키지 디렉토리 `com/example/etfrag`→`ai/jusunsaeng/app` git mv + package 선언 교체**(단순 sed 불가라던 부분 처리). cap sync android 후 잔여 0. iOS·Android 번들ID 완전 통일. **③ 출시 체크리스트 문서 신설** `frontend/ANDROID_RELEASE.md`(11단계 진행표: 프로젝트생성✅·번들ID✅ / AndroidStudio설치·에뮬빌드·keystore·아이콘·스크린샷·개인정보처리방침URL·Play등록$25·테스터12명14일·AAB제출). **④ 보안점검 all green(실증)**: 앱 정적번들(out/)에 백엔드 시크릿(OpenAI/KIS/KRX/Supabase/JWT) 전무·클라 노출은 NEXT_PUBLIC_API_BASE(백엔드URL, 공개OK)뿐 / 실제 .env는 git 미추적(.env.example만) / 비번 bcrypt / **프로덕션 JWT_SECRET 실증**: dev기본값 `dev-insecure-change-me`로 위조한 토큰을 라이브 /auth/me에 던지니 401 → 프로덕션은 별도 시크릿 사용 확정 / cron은 X-Cron-Token 보호·미설정시 403 / CORS 환경변수+capacitor regex. **결론: 앱 스토어 출시해도 보안 문제없음.** 유일 주의=keystore 백업(분실 시 앱 업데이트 영구 불가, 코드 아닌 절차). **⑤ 유지비**: 사용자 적을 때 실질 월 $5~15(Railway $5~10 상주+OpenAI 종량 $0~5, Cohere/Supabase/Pinecone/데이터API 무료). Play $25는 평생1회·유지비 아님. 상세: ANDROID_RELEASE.md·memory/project_ai_agent_ios_app·project_ai_agent_app_cost)_
_2026-07-27 (앱 배포 방향 재정립 + macOS Tahoe 업글 후 서비스 재검증). **① iOS 빌드 불가 확정(중대 정정)**: macOS를 14 Sonoma→**26.5.2 Tahoe**로 실제 업그레이드함. 앞서 "Tahoe면 최신 Xcode 설치 가능→iOS 열림"이라 판단(memory에도 그리 기록)했으나 **App Store 실물 화면에서 "이 앱은 사용자의 Mac과 호환되지 않습니다 / macOS 26.2 이상 및 Apple M1 칩 이상 필요"** 확인 → **최신 Xcode 26.6은 Apple Silicon 전용, Intel 2019 맥은 CPU 때문에 설치 불가**. 진짜 관문은 macOS 버전이 아니라 **CPU(Apple Silicon)**였음. 구버전 Xcode(.xip)도 2026-04-28부터 App Store가 iOS 26 SDK 빌드만 받아 막다른 길. → **이 맥으로 iOS 직접 빌드 영구 불가**. iOS는 지인 M1맥 대여/클라우드맥(MacinCloud)/CI(Codemagic)/새 Apple Silicon맥 필요. **② 번들ID 확정**: 임시 `com.example.etfrag`→**`ai.jusunsaeng.app`**(GitHub/실명 연상 없는 중립값). iOS 3곳(capacitor.config.ts + project.pbxproj Debug/Release 2곳 + capacitor.config.json) 전부 교체·잔여 없음 확인. **Android는 아직 `com.example.etfrag`** — MainActivity.java 디렉토리 경로까지 이동해야 해 단순치환 불가, 8월 안드 작업 시 통일. IOS_APP.md 문서도 갱신. **③ 방향**: 태민·재우 둘 다 아이폰이라 "안드로이드 먼저 올리면 정작 본인들이 못 써봄" 딜레마 인지 → 우선 **PWA로 아이폰에서 써보며 다듬기**(라이브 manifest/SW/apple-touch-icon 전부 정상, 홈화면추가로 즉시 앱화·비용$0), **갤럭시(안드로이드) 스토어 배포는 예상 8월**. PWA 이점=지금 쓰기 / 스토어 이점=검색노출·신뢰·설치편의(낯선 유저 확산 단계에서 빛남). Capacitor 안드로이드 UI/UX는 PWA와 사실상 동일(WebView 래핑, 스플래시·상태바만 약간 더 네이티브). **④ 서비스 재검증 전부 green**: 라이브 백/프론트 200, 챗봇 RAG(/chat는 필드명 `question`)—KODEX200 시세·수익률·보유종목 정확답변, 데이터 기준일 2026-07-23(최신)·ETF749/주식1841, 자동수집 GitHub Actions 매일 success(7/18~23), 방문자 Supabase 라이브(누적256), 로컬 테스트 188 passed(Tahoe OK). ⚠️KRX 비번만료 ~10월초 자동수집 멈춤 예정(8월배포 무관). Xcode용 Claude Code는 불필요(앱로직=웹/React라 VS Code+터미널로 충분, Xcode는 빌드·업로드 버튼용). 상세: memory/project_ai_agent_ios_app·project_ai_agent_app_cost)_
_Last Updated: 2026-07-15 (모바일 앱화 — Capacitor v8로 iOS+Android 래핑, 브랜치 feat/ios-capacitor 미머지. 설계: output:"export" 정적번들 기기내장·server.url無로 Apple 4.2 회피, 웹/앱 한 코드베이스(BUILD_TARGET). CORS는 iOS capacitor://localhost + Android http://localhost 둘 다 regex 허용. OfflineBanner/NativeAppInit/manifest force-static. 앱명 "주선생". **장비 제약**: 맥=업무용 Intel 2019 macOS14(업글 불가)→iOS 시뮬 막힘, 재우=Windows. **결정: URL/PWA 홍보 + 안드로이드 우선**(이 맥+Android Studio 가능·공기계/윈도우 불필요). 검증 build양쪽+백56/프17 green. 가이드 frontend/IOS_APP.md. 상세: memory/project_ai_agent_ios_app)_
_2026-07-10 세션후반3 (PR #114~116 — 가입자통계 /admin/stats[라이브 가입자 1명·방문242] + 성별 필수수집[Alembic 첫 실전 DDL, gender 라이브 컬럼추가 성공] + 비밀번호 재설정[JWT토큰·Resend메일]. **Resend 무료 도메인 제약**: onboarding@resend.dev는 가입계정 본인만 발송(타 수신자 403), 도메인 인증해야 전체발송 — 지금은 UI만 "준비중" 안내로 되돌리고 코드 보존. 907 green. 상세: memory/project_ai_agent_gender_pwreset_20260710)_
_2026-07-10 세션후반2 (PR #110 — 프론트 실버그3[관심종목 소실·데이터탭 race·시세포맷] + 백엔드 리팩터링[미사용청소·cron Depends통합·conftest 공통화 ~100줄↓·tabs 헬퍼·paper 랭킹 N+1제거]. 진단→우선순위→단계별커밋+테스트검증, 동작보존, 파일분할은 이득<리스크로 제외. 순 -81줄. 895 green. 상세: memory/project_ai_agent_refactor_20260710)_
_2026-07-10 세션전반 (운영장애 2건 복구[KRX 비번만료 자동수집멈춤 90일연기·재실행 / 프로덕션 DB stale 근본해결 refresh-db cron #107] + cron 3종 secret 등록(CRON_TOKEN 원래 없어 알림/스냅샷도 skip됐던 것 해결) + Alembic 도입 #109(stamp head로 라이브DB 무DDL·데이터보존, 테스트는 create_all 유지, drift게이트) + 가상투자 tz 실버그 수정 #109(코드점검 PR#93~108) + news 통합테스트 #108. PDF실투입·Text-to-SQL은 검토 후 제외/보류. 테스트 882→895)_
_2026-06-29 (PR #102 — 임베딩 비교 정식화(BGE-M3 실측: full 천장→small 유지, dense는 large 압도) + RAG 검색 CI 게이트(run_eval --min-hit-rate + ci.yml rag-eval, OPENAI_API_KEY 있을때만). 백엔드 873)_
_2026-06-26 세션후반2 (PR #100·#101 추가 — 가상투자 보유종목 클릭→주문 + 채팅 관심종목 종목명 #100 / 나이대(선택, 식별X·분류정보) 수집 + ID·비번찾기 안내(이메일=ID, 비번 재설정 메일은 인프라 보류) #101. 전체 873+프론트17)_
_2026-06-26 세션후반 (PR #93~#100 — KIS 해외IP 403 백오프·yfinance 유지 / 가상투자 보유기간·CSV·보유클릭주문 / UX 공통컴포넌트 / Vitest 도입+다크모드 롤백 / **데이터 수집 누락 2건 해결**(프로덕션 DB stale 신선도검사 #98 + 검증 ETF/주식 분리 #99). 전체 869+프론트17. 데이터: 외부수집 간헐실패는 불가피하나 검증이 부분누락 잡아 자동복구·프로덕션은 collect_full 검증으로 보호)_
_2026-06-26 (ToDo 1~10 일괄 완료 PR #88~#92 — env진단·KOSDAQ백필(로그인누락)·관심종목⭐확대·가상투자 고도화(파이/통계/배당)·RAGAS재측정 F0.988·코드점검 실버그2건. MEMORY 43KB→8KB 다이어트. 전체 851. 후원/블로그는 사용자 요청 시까지 보류)_
_2026-06-25 (프로덕션 라이브 점검 전부 정상 + 코드 점검 라운드: 탈퇴 가상투자 cascade 누락 실버그 #86 수정 + realtime db_market_map 재시도 #87 머지(테스트 7개). 에이전트 보고 8건 중 7건 LLM 오판/단일워커로 기각. 전체 845. 사용자 지시로 후원/블로그 보류, ToDo 1~10 순차 개발 착수)_
_2026-06-24 (✅영속볼륨 적용·검증 완료 #84 — Railway 볼륨/data+ETF_DATA_DIR 설정 후 full DB(1.8GB) 안착, 콜드스타트 제거. 기간가격 정상(days=120/750/2500 다 다름). 직전: #2 days미전달 #83 + 종목클릭 #80 + 비교단기 #79 + 시세정확성 #77 + 가상투자 #69~71. 전체 838. 다음: 후원/블로그9편)_
_2026-06-16 (PR #50~#54 KIS + 모바일드로워 #51 + 웹푸시 #55·#56 + 코드점검 #57 + F-3 로컬감성 #58). 테스트 766_
_운영 장애 2건 회복 + 데이터 완전성 복구 + 외부 공개 자료 완성 (2026-06-01) → Phase F SaaS 전환 착수 (2026-06-08)_

---

## 🔴 프로덕션 백엔드 5일 장애 — 의존성 드리프트 (2026-09-26~30, 09-30 진단·수정)

### 증상·범위
- 사용자 보고 "웹 로그인이 안 된다"(09-30). 로그인은 `/auth/login`이라 백엔드 의존 → 백엔드 `/health` **502 "Application failed to respond"** 지속. 프론트 200. 5분 폴링 무회복 → 콜드스타트 아닌 **크래시**.
- **데이터 수집은 전 기간 정상**: 9월 Daily Collect 29회 success·실패 0, 데이터 최신일 20260930, Release DB 09-29 갱신. 수집(GitHub Actions)과 서빙(Railway)은 별개 인프라라 수집 성공이 서비스 정상을 뜻하지 않음.
- **감시 사각지대로 5일 무알림**: daily-collect의 백엔드 호출 3건은 `continue-on-error` + `|| echo "실패(무시)"`로 502를 삼키고 job은 success. watchdog은 수집만 검사. keep-alive는 Streamlit/Supabase만 ping.

### 장애 시작 특정 (Railway 로그인 없이)
Actions 로그에서 백엔드 호출 결과를 날짜별로 이분탐색: 09-12·17·22·24·25 = `{"ok":true,"refreshed":true}` / 09-26·28·29 = `curl: (22) 502`. 09-25 14:57 UTC 데이터 커밋 → Railway 재빌드 → 그 다음 호출부터 502. **코드 변경 0**(그 사이 커밋 전부 자동수집).

### 근본 원인 — 3중 확증
1. **SQLAlchemy 2.1.0(2026-09-24 20:12 UTC 릴리스): "Default PostgreSQL driver changed to psycopg (psycopg 3)"**. requirements엔 `psycopg2-binary`만.
2. `requirements.txt`의 `sqlalchemy>=2.0,<3` 범위 핀 → 데이터 커밋이 유발한 Docker 재빌드에서 2.1 유입. (39개 의존성 전부 `>=` 범위, `==` 0개.)
3. `api/db.py:27` `engine = create_engine(DATABASE_URL, …)`이 **모듈 레벨** → `import api.main` 시점에 `ModuleNotFoundError: No module named 'psycopg'` → uvicorn이 앱을 로드 못 해 포트 바인드 실패 → 502. `main.py` lifespan의 try/except는 `run_init`만 감싸므로(`init_models()`도 try 밖) 무력.
- **로컬에서 재현되지 않은 이유 = SQLite**. requirements.txt로 fresh venv를 만들어 Railway 빌드를 재현했는데 `import api.main` OK·서버 기동 `ready:true`·**911 테스트 전부 통과**. 그런데도 프로덕션은 죽어 있었음 → **"로컬 OK ≠ 프로덕션 OK"**. 차이는 `DATABASE_URL=postgresql://`.
- **결정적 재현**: `create_engine("postgresql://u:p@localhost/db")`는 **DB 연결 없이도** DBAPI를 eager import → fresh venv(2.1.1)에서 즉시 `ModuleNotFoundError: psycopg`, 구 venv(2.0.49)에서 `driver=psycopg2 OK`.
- 502 vs `ready:false` 구분이 진단의 열쇠: 예외가 lifespan try 안이면 200+`ready:false`, **502는 프로세스 미기동** → import/모듈레벨로 범위 축소.

### 후보 압축 방법 (재사용 가치)
- PyPI JSON(`https://pypi.org/pypi/<pkg>/json`)으로 39개 의존성의 09-20~30 릴리스 스캔 → 12개(SQLAlchemy 2.1.0/2.1.1, kiwipiepy 0.24.0, uvicorn 0.54, fastapi 0.142, openai 3.x…). 샌드박스 Python은 SSL 검증 실패 → **curl로 받아 파일 파싱**.
- fresh venv `pip freeze` diff로 버전 점프 표(SQLAlchemy 2.0.49→2.1.1, starlette 0.49→1.7, pandas 2.3→3.0, numpy 2.0→2.4, kiwipiepy 0.23→0.24 등). Linux cp311 wheel 존재 확인으로 "빌드 실패" 가설 배제.
- Railway CLI `--browserless` 로그인 코드는 몇 분 만에 만료 → 사용자 터미널 `railway login` 직접이 낫다(이번엔 결국 불필요).

### 수정 (브랜치 `fix/sqlalchemy-2.1-psycopg-driver`)
| 파일 | 변경 | 이유 |
|---|---|---|
| `requirements.txt` | `sqlalchemy>=2.0,<2.1` + 사유 주석 | 즉시 복구. 2.1 승격은 `psycopg[binary]` 추가+검증 후 별건 |
| `tests/test_db_driver.py` (신규) | `create_engine("postgresql://…")`의 `dialect.driver=="psycopg2"` | **핀에서 pass·2.1.1에서 fail 양방향 실증** — 프로덕션 URL 형태를 SQLite 테스트 환경에서 직접 검증 |
| `ETF_RAG/railway.json` (신규) | `deploy.healthcheckPath=/health, healthcheckTimeout=360` | 헬스체크 없어 크래시 배포가 정상 배포를 밀어냄. 있으면 구 배포 유지 |
| `keep-alive.yml` | 백엔드 `/health` 30s×4회 검사(continue-on-error 없음) + `notify-failure` Issue(중복 방지) + `issues: write` | **유일한 백엔드 모니터** 신설 — 5일 무알림 재발 차단 |
| `daily-collect.yml` | 백엔드 트리거 3건 `\|\| echo "실패(무시)"` → `::warning::` | 비치명 유지(수집 성공은 성공)하되 run 화면에 보이게 |
| `DEPLOY.md` | 헬스체크·드리프트 주의 + 트러블슈팅 "502 vs ready:false" 항목 | 운영 문서 |
- 검증: fresh venv 핀 적용 후 `create_engine` psycopg2 OK·`pip check` 충돌 0 / 신규 테스트 양방향 / 기존 .venv `test_db_driver+test_api` 14 passed / YAML·JSON 파싱 OK.

### 교훈
- **범위 핀(`>=`)은 코드 변경 없는 데이터 커밋만으로도 프로덕션 의존성을 바꾼다.** 장기적으로 `==` 전체 핀 또는 lock 파일 — **미착수·별건**(검증된 버전 세트 확보 후).
- 프로덕션-로컬의 **드라이버/DB 차이**는 테스트 스위트가 못 잡는다 → "프로덕션 URL 형태" 자체를 검증하는 테스트를 둘 것.
- **"수집 success" ≠ "서비스 정상"** — 서빙 계층 감시는 별도로.
- 헬스체크 없는 PaaS 배포는 크래시 빌드가 정상 빌드를 대체한다.
- [[project_ai_agent_phase1]] "LLM 점검 오판" 교훈과 대칭: 이번엔 **가설(kiwipiepy/uvicorn 등)을 fresh venv 실측으로 하나씩 기각**하고 남은 것을 3중 확증 — 추측으로 핀하지 않았음.

---

## 📌 2026-10-08 — KRX 비번 만료 재발(예측 적중) + 방향 최종 확정(포트폴리오 페이지)

### 점검 결과
| 항목 | 상태 |
|---|---|
| 백엔드 / 프론트 / 로그인 경로 | 200 / 200 / 401(정상) — 9/30 복구 후 안정 |
| 새 백엔드 감시(keep-alive) | 매일 success |
| 데이터 수집 | 🔴 10/5~10/7 3일 연속 실패 → 10/8 수동 재실행 성공(20261008, ETF 1172) |
| 자동 알림 | ✅ **작동** — Issue #135~#139 자동 생성 |

### KRX 비번 만료 — 예측 적중
- 7-06에 "90일 후 변경"을 눌렀고 memory에 **~10-04 재발 예정**으로 적어둔 것이 **10-05 그대로 발생**. 로그 "⚠️ KRX 비밀번호 변경이 필요합니다. 오류 메시지: 패스워드 변경 필요".
- **9월 장애와의 대조가 핵심**: 9/26 백엔드 장애는 5일 무알림이었는데, 이번은 daily-collect `notify-failure` + watchdog이 매일 Issue를 올림. 감시 체계가 실제로 잡은 첫 사례. (단 "Data collection failed"+"Daily collection missing"이 날마다 2개씩 쌓임 — 중복 방지는 같은 날짜만 보므로 장애 지속 시 매일 새 Issue. 개선 여지, 미착수.)
- 처리: 사용자 KRX 로그인 → **또 "90일 후 변경" 선택**(실제 변경+Secret 갱신 권했으나 연기) → `gh workflow run daily-collect.yml` → 20261008 커밋. **다음 재발 ~2027-01-03경.** 연기는 3개월마다 2~3일 공백+수동 재실행이 반복됨.
- 진단 절차는 memory/project_ai_agent_krx_pw_expiry.md 그대로 유효.

### 방향 재확인 → 진짜 동기 = 개인 포트폴리오 페이지
사용자: "Physical AI Engineer이고 비전·로봇 관심. 그래도 배포+글 써볼까? 요즘 바이브코딩으로 너도나도 앱 하나씩 만드는데" → 이어서 **"나중에 개인 포트폴리오 페이지를 만들고 거기 넣고 싶다"** → **최종: 여유시간 나는 대로 앱 배포 → 블로그 9편 → 포트폴리오 페이지 수록.**

**⚠️ Claude 판단 정정**: 9/30 "커리어 기준 가치 거의 0"은 **이력서 한 줄** 기준. **포트폴리오 페이지의 시각적 증거**로는 다름 — 링크 종류별 설득력(GitHub만 < 라이브 URL < **Play 배지+스토어 링크**="출시까지 한 완성품"). 보는 사람이 면접관만이 아니고(교수·동료·리크루터) "끝까지 만드는 사람" 신호. "너도나도 앱"은 포트폴리오에선 오히려 유리 — 남의 카드는 스크린샷 1장, 이 카드엔 테스트 911·12년 데이터·운영 N개월·장애 2건 복구 기록(9월 의존성 드리프트 3중 확증 + 10월 예측된 만료를 자동 알림이 잡음).

**Railway 재정의**: $5/월 = **포트폴리오 페이지 유지비**. 앱은 정적 번들 껍데기 — RAG/DB 1.8GB/로그인/시세 전부 백엔드. 끊으면 스토어엔 죽은 앱(별점 1점)+라이브 URL 404 → 포트폴리오 카드가 "예전엔 됐어요"(최악). **끊는 조건 = 포트폴리오에서 이 프로젝트를 내릴 때, 그때 스토어도 같이 내림(방치 금지).** 오프라인 앱 재설계는 불가(OpenAI 키 앱 내장=디컴파일 유출, DB 내장=2GB 설치, 갱신 불가) — 백엔드 없는 버전은 다른 제품.

**포트폴리오용으로 출시하며 동시에 모을 것**: ①Play 공식 "다운로드" 배지 ②스크린샷(Play 등록용 겸용) ③아키텍처 다이어그램(README Mermaid→이미지) ④숫자 카드(테스트 911·880만행·12년·Hit Rate 100%·운영 N개월) ⑤📸 1회성 장면(blog9 체크리스트 — 포트폴리오 "출시 과정" 섹션에 재활용, **중요도 상승**).

### Q&A — 비용·한계·수익화
- **OpenAI 유저 없으면?** → **$0.00 확정**. 월정액 없음·수집은 호출 0건·FAISS 디스크 캐시·CI `--no-llm`. 사람이 질문해야만 과금.
- **Railway $5 사용량 많으면?** → 기본+종량이라 더 나가나 **Hard limit $15** 상한(청구 커지는 게 아니라 서비스가 멈춤). 비용 대부분이 DB 1.8GB 상주 메모리라 유저 수와 거의 무관 — 하루 수백 명도 $8~12.
- **유지비 최소화?** → 이미 바닥. 선택지: 현상유지 $5 / sleep 모드 $0~2(콜드스타트 1~2분, 포트폴리오 첫인상 손해) / 무료 PaaS $0(1.8GB 상주 불가=12년 백필 포기) / 내림 $0(링크 전부 404). **현상 유지 권고.** 유지비 결정은 출시·포트폴리오 결정에 종속.
- **한계점?** 사용자 "종가 기준인 게 문제" → **정확**. 분석 기능 전부 `daily_prices` 종가, 분봉 테이블 없음, 현재가만 yfinance 15분 지연(KIS 실시간은 Railway 미국IP 차단으로 로컬 전용). 실시간화 = 한국IP 서버(Railway 한국 리전 없음) + 분봉 DB 수십GB(상주 불가) + **KRX 실시간 재배포 라이선스(연 수백만원, CLAUDE.md 개발규칙에 기재)**. → "한계"가 아니라 **개인 프로젝트의 합법·저비용 상한 = 의도적 범위 설정**으로 서술(면접 답으로도 그게 낫다). 차별점은 애초에 실시간이 아닌 분석(12년·RAG 설명·백테스트·재무) — 실시간 호가는 증권사 앱과 싸우지 않는다.
- **수익화?** → 유저 하루 수백 명 전엔 어떤 방법도 $5 못 넘김 = **방법이 아니라 유저 수 문제**. 현실안 **AdMob 배너**(Capacitor 플러그인, 코드 1시간, $0~3, 기대 안 하기). 후원 링크는 사용자가 직접 물었으니 언급(기존 방침 "먼저 제안 금지"와 충돌 없음).
- **사용자 아이디어 "광고 대신 월간 수익률 1등에게 선물" → 반대**: ①수입이 아니라 **지출**(수익화 수단 없이 상금만 나감) ②가상이라도 "수익률 경쟁+상금"은 **사행성·유사투자자문** 리스크, 스토어 심사 "도박/금융" 분류 시 거절 ③가상 1억 몰빵×다중계정 어뷰징(막으려면 본인인증) ④현재 유저 1명 — 경쟁 성립 전제가 테스터 12명 문제와 동일. **대안 = 상금 없는 월간 리더보드+뱃지**(`PaperRound` 라운드 결산 이미 있어 구현 쉬움, 법적 문제 없음).

### 다음
사용자 여유시간 날 때: 📸 keystore 터미널 캡처 → keystore 생성(사용자 직접) → 서명 AAB → 스크린샷 → Play $25 → 비공개 테스트 업로드 → 테스터 → 승격 → 블로그 9편 → 포트폴리오. 절차는 `frontend/ANDROID_RELEASE.md`. 별건: requirements `==` 전체 핀(9/30 숙제), Issue 중복 생성 개선, 2027-01 KRX 비번.

---

## 🔴 2026-10-08 후반 — 수집 3중 문제 발견·해결 + Actions 자동 백필 + 로컬 launchd 해제

비번 만료 복구 후 "Release DB에 10/6·10/7이 실제로 있나"를 직접 열어본 것이 출발점. 상세 메모리: `memory/project_ai_agent_backfill_phantom_20261008.md`. 수동 복구 절차: `scripts/README_cron.md`.

### ① 로컬 launchd — 9/29부터 매일 실패, 9일간 무감지
| 단서 | 내용 |
|---|---|
| 로컬 로그 9/29~10/8 | 매일 `KRX 로그인 성공` → 1초 뒤 `JSONDecodeError: Expecting value` |
| 로컬 DB | max date 20260929 |
| 로컬 pykrx | **1.0.51** (ETF_RAG/.venv, ~/Work/.venv 둘 다 Python **3.9.2**) |
| PyPI | pykrx 1.2.9(2026-09-19) `requires_python>=3.10` → 3.9에선 1.0.51이 최신 |
| raw 응답 | 로그인 CD001 정상 → 데이터 POST(bld 포함) **HTTP 400 "LOGOUT"** / pykrx 경로는 HTML 5.7KB |
| Actions | `pip install pykrx` → 1.2.9, Python 3.11 → 정상 |
- 즉 KRX가 9월 중 API를 바꿨고 pykrx 1.2.9가 대응했는데, 로컬은 Python 3.9 때문에 영원히 못 따라감. **비번 만료(10/5)와 무관한 별개 장애**가 먼저 있었다.
- **결정(사용자 "그렇게 해줘")**: `launchctl unload` 2개(daily-collect, dart-backfill). plist 심볼릭링크·`daily_collect.sh`는 보존, 헤더에 해제 사유 기재. README_cron.md 전면 개정(Actions 단일 파이프라인 + 수동 복구 절차).
- 판단 근거(사용자 질문 "어떤 방향이 완성된 프로젝트에 적합?"): A(로컬 3.11로 고침)는 감시 안 되는 두 번째 경로를 유지하는 것(6월·9월 두 번 조용히 죽음) / B(끄기)만 하면 누락 보충 능력이 사라짐 → **B + 보충 기능을 Actions로 이전**이 정답. 포트폴리오에서 보이는 건 Actions 워크플로.

### ② Release DB 거래일 구멍
- `--check`: 9/24·9/25(추석)·10/1·10/5·10/6·10/7 "데이터 없음". Actions `collect_full.py`는 당일만 수집하고 과거 보충 스텝이 없었음(로컬 launchd에만 있었는데 그것도 죽음).
- **첫 복구 시도(py3.9 venv)는 5초 만에 "공휴일 6일 ✅"** — 실패(HTML 응답)를 공휴일로 오판. 로그인 성공 로그만 보고 믿었으면 구멍이 그대로 남았음.
- 두 번째(py3.11 임시 venv `collect_venv`, pykrx 1.2.9, `ETF_DATA_DIR=/scratch/reldb`): 6일 전부 "보충 완료 ETF 1171 + 주식 ~2873" — 그런데 **9/24·9/25는 추석 휴장인데 보충됐다**는 게 ③의 단서.
- 업로드: zstd -19 -T0(1.79GB→408MB, 5분) → `gh release upload --clobber`(1분) → 재다운로드 `cmp` **BYTE-IDENTICAL**. 프로덕션 반영은 다음 Actions `/admin/refresh-db`.

### ③ 휴장일 유령 행 — 종가 전부 0
- 검사: 9/24 4041행 전부 `close=0`, 주식 volume 0·ETF volume NULL. 전수 검사 `GROUP BY date HAVING SUM(close=0)=COUNT(*)` → **5/1·5/5·5/25·9/24·9/25·10/5** 6일(5월분은 6월 백필 때부터 존재). 10/5=개천절 대체공휴일 확인([tossinvest 2026 휴장일](https://corp.tossinvest.com/en/post?type=notice&id=21740&category=52)).
- 원리: KRX는 휴장일을 지정일로 조회하면 빈 응답이 아니라 **전 종목 0 프레임**을 돌려줌. 일일 경로(`find_latest_business_day`)는 `(df["종가"]>0).any()`로 거르는데 백필 경로엔 가드 없음. 정상일에도 거래정지로 close=0이 110~140개 섞이므로 **"전부 0"만** 유령.
- 삭제: daily_prices 15,998 + stock_fundamentals 11,514 + collection_log 4(5월·10/5분) + 9/24·25분 8,082/5,740/2 → VACUUM → quick_check ok, **9,126,185행**, max 20261008.
- 백필 날 주식 2873 vs 일일 2766 = KONEX 107개(`market=""`), pykrx `market="ALL"` 차이. 12년 백필이 같은 스크립트라 과거와 동일 구성 — 이번 변경 아님, 기록만.

### ④ 코드 수정 (브랜치 `fix/backfill-holiday-guard-actions-recover`)
| 파일 | 변경 |
|---|---|
| `scripts/backfill_historical.py` | `_is_holiday_frame`(비었거나/종가 컬럼 없거나/종가 전부 0) → 저장 생략·0. **반환 규약 >0 저장 / 0 휴장 / None 실패** (예외 시 None). main 루프 None/0 분기. `Optional` import |
| `scripts/verify_and_recover.py` | `purge_date`(date 컬럼 가진 4테이블) + `find_missing_dates`가 유령(행 있고 `close>0` 0건) 감지 시 삭제·"없음" 재분류 / `recover_missing` None→failed(부분 None도 실패) / 로그인: 자격증명 없을 때만 무로그인, 있는데 실패면 exit 1 / `datetime.now(KST)` / `osascript` 있을 때만 알림 |
| `.github/workflows/daily-collect.yml` | **`Backfill missing trading days`** 스텝 — Collect 직후·Upload 직전, `cd ETF_RAG && python scripts/verify_and_recover.py --days 10` 2회 재시도, 실패 시 `::error::`+exit 1 → notify-failure Issue. db_exists일 때만 |
| `tests/test_verify_recover.py` | +10: 유령 감지·삭제 / 일부 0은 정상(3800행 유지) / recover None·부분None·0/0·>0 / `_is_holiday_frame` / `collect_stock_day` 휴장 시 `conn.execute` 미호출·예외 시 None / `collect_etf_day` 휴장 |
| `scripts/README_cron.md`, `daily_collect.sh` 헤더 | launchd 해제 사유·Actions 파이프라인 도식·수동 복구 절차 |
- 검증: 신규 15 passed → 전체 **922 passed**(112s). YAML 스텝 순서 Collect→Backfill→Upload 확인. pyflakes 신규 경고 0(기존 4건은 무관). CI는 `pip install pykrx`(1.2.9, py3.11)라 테스트 import OK.
- 설계 메모: 백필 스텝 실패 시 그날 upload/commit도 안 되지만 다음 실행이 당일+누락을 함께 복구하므로 손실 없음 — 조용히 넘기는 것보다 Issue가 낫다는 판단.

### 교훈 (MEMORY.md 주요 교훈에 추가)
- **"로그인 성공" ≠ 수집 성공.** 데이터 응답까지 봐야 한다.
- **외부 API의 "없음"이 빈 응답이 아닐 수 있다.** 저장 전 의미값 검사.
- **복구 스크립트가 몇 초 만에 ✅면 의심.** 실제 건수 로그를 확인.
- **환경 드리프트는 양방향** — 9월(SQLAlchemy 최신이 깨뜨림)·10월(pykrx 구버전 고착). 근본은 로컬 3.9 vs CI 3.11. `==` 전체 핀 숙제는 여전히 별건.

### 메모리 정리 (사용자 요청)
삭제 3: `project_pending_tasks_20260417`(본문이 "유효하지 않음"), `project_ai_agent_todo_phase_e`(Phase E 완료, timeline에 있음), `project_schedule_2026`(5~9월 계획 지남). 색인 복구 1: `project_ai_agent_cleanup_20260608`(코드점검·LLM 오판 기각 기록). 고민·오류수정 기록은 전부 유지. MEMORY.md 자동수집 항목·테스트 수(922)·교훈 갱신, 일정 계획 섹션 제거.

### 다음
- 머지 후 **오늘 18:30 KST Actions**가 새 Backfill 스텝을 처음 실행 — 내일 run 로그에서 "최근 10영업일 데이터 정상 ✅" 또는 10/9(한글날) 휴장 0건 처리 확인.
- 앱 출시 ToDo는 그대로(keystore 📸 먼저). 별건: requirements `==` 핀, Issue 중복 생성 개선(날짜별 2개씩 쌓임), 2027-01 KRX 비번.

### ⑤ 머지 후 CI 실패 → PR #142 (2026-10-08, 실수 기록)
- #141 머지 직후 CI `test` job **fail 8건** 확인 — `gh pr merge`는 체크로 안 막히고 watch 출력을 제대로 안 읽은 실수. 원인 `backfill_historical.py` 모듈 레벨 `logging.FileHandler(logs/backfill.log)`: `logs/`가 gitignore라 CI·Actions 러너엔 없음 → import 시 FileNotFoundError. **Actions Backfill 스텝도 첫 실행에서 똑같이 죽었을 것**(verify_and_recover → import) — 신규 테스트가 먼저 잡아줌.
- 수정 `mkdir(exist_ok=True)` 선행. 로컬 `logs/` 제거해 CI 조건 재현 → 15 passed. PR #142 **CI green 확인 후** 머지 `d00394f`. 크래시 예정이던 수동 run 37719364973은 cancel(취소는 notify-failure 안 탐). 8월 말 잔여 Issue #128~130(8/31 자가복구된 건) 정리.
- **규칙: 머지는 `gh pr checks`에서 `test pass`를 grep으로 확인한 뒤에만.**

### ⑥ 엔드투엔드 실증 (run 37719837383, `d00394f`, 11:50~11:55 KST)
수동 트리거 → 전 스텝 success. Backfill 로그: 10영업일 중 7일 정상(백필분 10/1·10/6·10/7 = ETF 1171/주식 2873), **9/24·9/25·10/5는 "공휴일 감지 — KRX 데이터 없음(정상)" 0건 처리 = 유령 행 가드 작동 실증**. Upload→commit→refresh-db 통과, 프로덕션 삼성전자 `last_date=20261008`. 이 경로가 매일 18:30 자동으로 돈다.

---

## 📌 2026-12-07 — 2달 공백 후 복귀 점검 + CI 공급망 방어 + 알림 이슈 수명주기 (PR #150)

### 복귀 점검 (10/8 이후 개발 0, 커밋은 전부 자동수집)
| 항목 | 상태 |
|---|---|
| 백엔드 `/health` / 프론트 / `/privacy` | 200 `ready:true` / 200 / 200 |
| 자동수집 | 최근 매일 success, 최신 20261207 |
| 미해결 이슈 | #144~#149 (11/2·11/12·11/30 실패) 6개 열려 있음 |
| keystore | 아직 없음(사용자 작업 대기) — AAB는 8/20 미서명 드라이런본만 |
| 미커밋 | `frontend/PLAY_LISTING.md`(10/15 작성, Play 입력값 초안) — 아직 untracked |

### 실패 3건 원인 — 전부 다음 실행이 자동 복구
- 11/2: `get_stock_name` None 다발(KRX 일시 응답 이상) / 11/12: KRX JSONDecodeError(일시) / **11/29: `lxml 6.2.1`이 wheel 없이 sdist만 먼저 올라온 순간 `dart-fss` 의존성 소스 빌드 실패**(`libxml2 development packages`).
- 각 실패 다음 run의 Backfill 스텝 로그 "최근 10영업일 데이터 정상 ✅" 확인 → **데이터 구멍 없음**. 이슈가 열려 있던 건 닫는 주체가 없었기 때문.

### 수정 (PR #150 머지 `1339520`, CI 922 passed)
- `daily-collect.yml` `pip install --prefer-binary` — sdist-only 순간엔 wheel 있는 직전 버전 선택. **`==` 고정은 안 함**: pykrx는 KRX API 변경을 따라가야 함(10월 1.2.9로 복구된 전례) → 고정하면 반대 방향 장애.
- `ci.yml` `env: PIP_PREFER_BINARY: "1"`.
- **Dockerfile은 미변경**: Railway는 빌드 실패 시 기존 배포 유지(이 장애 유형에 이미 안전) + prefer-binary가 프로덕션 이미지 패키지 버전을 바꿀 수 있는데 로컬 Docker 검증 불가.
- 알림 수명주기: 열린 수집 알림(`^🚨 (Data collection failed|Daily collection missing)`)이 있으면 **새 이슈 대신 댓글 누적**(daily-collect·watchdog 공통) + `collect` 성공 시 **`resolve-alerts` job이 자동 종료**. 백엔드 헬스 알림(keep-alive "Backend health check failed")은 제외 — 수집 성공 ≠ 서비스 정상.
- 검증: YAML 파싱, jq 필터를 실제 열린 이슈에 실행(댓글 대상 #149, 종료 대상 #144~149, 비매칭 빈 값).

### 다음
- **오늘 밤 수집 run에서 `resolve-alerts`가 #144~#149를 닫는지 확인**(새 job 엔드투엔드 실증). 안 닫혔으면 job 로그 확인.
- ⚠️ **KRX 비번 만료 ~2027-01-03 (약 4주 후)** — 이번엔 "90일 연기" 대신 실제 변경 + GitHub Secret `KRX_PW` 갱신 권장(연기는 3개월마다 2~3일 공백 반복).
- 앱 출시 트랙 그대로: 📸 keystore 터미널 캡처 → keystore(사용자 직접) → 서명 AAB → 스크린샷 → Play $25 → 비공개 테스트 → 테스터 12명 14일.
- `PLAY_LISTING.md` 커밋 여부 결정(연락처 이메일은 `/privacy`에 이미 공개라 노출 문제 없음).

### 🛑 2026-12-07 후반 — 앱 스토어 배포 중단 확정 + 블로그로 마무리
- **사용자 확정: 앱 배포 접는다.** 이유 ①직무가 AI 개발자 → **피지컬 AI 개발자**로 바뀜(가장 큼) ②바이브 코딩이 잘 되는 시대라 앱 출시의 차별성이 낮음. 8-21·9-30·10-08의 "출시 완주" 결정을 대체. **keystore·Play $25·테스터 모집을 다시 권하지 말 것.**
- Capacitor 코드·`ANDROID_RELEASE.md`(상단에 중단 표기)·`PLAY_LISTING.md`(미커밋 초안)는 보존.
- 남은 일 = **웹 현상 유지 + 블로그 #9~**. 웹 클로드용 브리핑 `blog_briefing_part2_for_web_claude.md`(gitignore 패턴 `blog_briefing*_for_web_claude.md`로 확장) 작성. 기존 8편 문체(반말 ~다) 확인, #9~#12 4편 구성 제안.
- 확인된 리스크: **채팅 API에 로그인·호출 제한 없음** → OpenAI 월 한도 설정 권고(사용자 확인 대기). 정확한 누적 비용은 사용자가 Railway/OpenAI 대시보드에서 확인 예정.
- 저장소 공개/비공개: 사용자 검토 중(권고 = 공개 유지).
- 메모리: `project_ai_agent_app_release_dropped_20261207.md` 신설, ios_app·release_decision·blog9_screenshots는 삭제 않고 "대체됨" 표기.
- **비용 실측(사용자 대시보드 캡처)**: Railway 청구 6회 $49.28(6/24 $5.00, 7/24 $6.94, 8/24 $10.00, 9/24 $10.01, 10/24 $8.14, 11/24 $9.19) + 이번 주기 진행분 $4.00(메모리 $3.83=96%, RAM 평소 ~1.6GB·DB 교체 때 ~3GB) + OpenAI $11.55(3/1~12/7, 4월·6~7월 개발·평가 봉우리, 8월 이후 거의 0) = **약 $64.83**. 유지비 월 약 $9~10.
- **OpenAI 키 소재 추적**: 대시보드 "Personal" 조직엔 내역 없음 → 키에 그 조직 ID를 붙여 요청하니 `mismatched_organization`. 응답 헤더로 조직 `taemin-2v8tcn`·프로젝트 `proj_qKkc…` 확인. 디스크 검색 결과 같은 키의 최초 등장은 2025-09 LangChain 노트북과 전 회사 (주)나미 연구 메모 → 그때 만든 **별도 로그인 계정**. 사용자가 그 계정에서 지출 화면 확인(본인 계정, 키 교체 불필요). ⚠️실수 기록: "분당 5000 요청 = 누적 $50 등급" 추정은 틀림(실제 Build 등급, $5). 검색 중 옛 메모의 SerpAPI·Tavily 키가 대화 기록에 가려지지 않고 출력됨 → 사용자에게 고지.
- **OpenAI 한도**: 조직 한도 $100은 "not enforced"(알림용). 선불 + 자동충전(잔액 $5→$10, 월 $20 한도)이라 최악 월 약 $30에서 멈춤. **사용자 결정: 그대로 둠.**
- **결정**: 저장소 **공개 유지**. 블로그는 기존 시리즈(#8에서 마무리)를 잇지 않고 **제목 바꿔 새 시리즈 #1부터**(후보 1순위 `[AI 투자 어시스턴트 챗봇 그 후 #N]`, 4편: SaaS 전환 / 만들고 켜지 않은 기능 / 운영 장애 / 앱 접은 이야기+마무리). 마지막 편에 PWA 홈 화면 설치 안내. 사용자가 웹 클로드와 작성 시작(브리핑은 바탕화면 복사본으로 전달).
- 사용자가 쓰는 동안 요청 가능: 사실 확인(날짜·수치·로그 문구), 코드/로그 발췌, 스크린샷 화면 안내.
- 남은 일: 블로그 완료 후 기존 #8 상단에 새 시리즈 링크 추가(사용자), 2027-01-03경 KRX 비번, 오늘 밤 수집에서 #144~149 자동 종료 확인.

### 📝 2026-12-07 마감 — 블로그 '그 후' 4편 게시 + README 현행화 (운영 유지 단계 진입)
- **블로그 게시 완료**: `[AI 투자 어시스턴트 챗봇 그 후 #1~#4]` = https://m2222n.tistory.com/58 (FastAPI+Next.js 전환·SSE) / 59 (만들고 켜지 않은 기능들) / 60 (운영하며 터진 것들) / 61 (앱 접은 이야기·비용·PWA). 구글·네이버 색인 요청 완료. 앞 시리즈 #8(5/7 게시)에 새 시리즈 링크 연결됨. 자리 표시 문구 잔존 0, 편 간 링크 정상 확인.
- **작업 방식(재사용)**: 사용자가 웹 클로드와 초안 작성 → 웹 클로드의 질문 목록+초안을 Claude Code가 코드·기록·`gh` 실행 이력에 대조 → "고칠 곳 N개 + 질문별 답 + 없음은 없음"을 붙여넣기용 블록으로 반환. 기록에 없는 건 지어내지 않음. 4편 모두 이 방식.
- **게시본 검토에서 남긴 소소한 지적(사용자 반영 여부 미확인)**: #1 대조표 "검색 적중률만 CI에 넣음"이 #2의 "건너뜀"과 어긋남 / #3 표 "그 밖" 줄의 6/17·8/28~30은 원인 기록 없는 날인데 "KRX 응답 이상"으로 묶임 / #4 "7/27에 안드로이드로 좁혔다"는 실제 7/31 / `frontend/android/. gitignore` 공백 오타.
- **사실 확인하며 새로 측정·확인한 것**:
  - `/stream` 운영 실측(12/7, 각 1회): KODEX 200 현재가 = 유형 1.8s·도구 3.0s·첫 token 3.8s·끝 6.0s / 삼성전자 vs SK하이닉스 비교 = 0.3·1.2·4.7·9.5s(structured 1.6s) / 삼성전자 기술적 분석 = 1.0·1.7·2.4·9.6s(structured 1.9s). **6/8 기록의 "1~2초 내 첫 글자"는 측정이 아니라 기대치였음.**
  - **`rag-eval` CI 게이트는 skipped**: GitHub secret에 `OPENAI_API_KEY` 없음(등록된 secret: CRON_TOKEN·DART_API_KEY·FRONTEND_BASE_URL·KRX_ID·KRX_PW·PAPER_SNAPSHOT_URL·PUSH_ALERT_URL·REFRESH_DB_URL·RESEND_API_KEY·SUPABASE_KEY·SUPABASE_URL). 켜려면 secret 등록(CI마다 임베딩 비용 소액).
  - 수집 실행(6/9~12/7): 196회 = schedule 180 + dispatch 16, 성공 177·실패 18·취소 1. 실패 내역(예약일): 6/17 1(원인 기록 없음) / 7/6 2(비번) / 8/3 1(get_stock_name None) / 8/28~30 3(원인 기록 없음, 로그 만료) / 10/1 2(JSONDecodeError) / 10/5~7 6(비번) / 11/1 1(get_stock_name None) / 11/11 1(JSONDecodeError) / 11/29 1(lxml 6.2.1 sdist).
  - **예약 지연**: cron `30 9 * * *`(18:30 KST) 불변. 예약→실제 시작 지연 중앙값 4월 1.3h·5월 1.9h·6월 2.9h·7월 1.9h·8월 0.9h·9월 4.5h·10월 6.4h·11월 8.1h. 원인 불명. watchdog(20:30 KST)이 수집보다 먼저 도는 날이 많아짐 — 문제 생기면 여기부터 볼 것.
  - keep-alive 백엔드 감시: 9/30 이후 70회 전부 success, "Backend health check failed" 이슈 0건.
  - 방문 누적 299(12/7), 가입자 최신값 미조회(7/10 1명), 매니페스트 name "주선생" 라이브 확인.
  - **기록 간 불일치(미해결)**: 7/10 DB stale 원인을 "keep-alive로 재부팅이 없어서"라 적었으나, 9월 장애 기록은 "데이터 커밋이 매일 Railway 재빌드를 일으킨다"임. 둘이 동시에 참이기 어려움. 블로그에는 확실한 부분(검사가 부팅 때만·3일 이상일 때만)만 씀.
  - 6/19 DB malformed(#67)와 6/26 발견한 "6/23에서 멈춤"(#98)은 별개 사건 — 초안에서 섞여 있던 것을 바로잡음.
- **⚠️ 예정된 일**: ①KRX 비번 ~2027-01-03 ②**OpenAI `gpt-4o`·`gpt-4o-mini` API 종료 2027-01-14**(WebSearch로 확인: 공식 deprecations 목록. 권장 대체 모델명은 검색 요약에만 있어 미검증 → 작업 전 공식 페이지 확인). 모델명 하드코딩 위치: `src/llm/agent.py`(62·64·86·106·619·663행 부근), `src/data/news.py`(208행 부근), `config.py` `LLM_MODEL`. 임베딩 `text-embedding-3-small`은 종료 목록에서 확인 못 함.
- **README 현행화**(브랜치 `docs/readme-1207-blog-series`): 운영 실제에 맞춤 — 장중 시세는 15분 지연(KIS 실시간은 로컬 전용), 웹 푸시 꺼짐, CI 게이트 skip, 뉴스 감성 GPT-4o-mini, 비밀번호 재설정 "준비 중", 비용 실측 월 $9~10·누적 약 $65, 테스트 922+22, 약 910만 행, keep-alive 워크플로, Phase G 중단, "알려진 한계와 예정된 일"·"개발 기록(블로그)" 절 신설.
- **사용자 방침(12/7)**: "나중에 모델을 바꾸거나, 서비스를 종료하거나, 추가 개발을 하면 그때 다시 보자." → 그전엔 개발·배포·블로그를 먼저 제안하지 않음.
- 미확인으로 남은 것: 이슈 #144~#149가 다음 수집 성공 때 `resolve-alerts`로 자동 종료되는지(12/7 저녁 시점 여전히 open).

### 📝 2026-12-07~08 후속 — README 표현 수정 + GitHub 프로필(m2222n/m2222n) 최신화
- **AI_agent README (PR #152·#153 머지)**: #152 현행화 머지 후, #153에서 "ChatGPT로는 안 되는 것" → "범용 AI 챗봇(ChatGPT·Claude·Gemini 등)" 표현으로 변경(소개 문장·절 제목·표 열 이름), RAGAS 범위 표기 `0.69~0.99 … 0.85~1.0`의 물결표 두 개가 GitHub에서 취소선으로 렌더링되던 것을 줄표(–)로 수정. 문서만 바뀐 PR은 CI 경로 필터(`ETF_RAG/**` 등) 밖이라 체크가 돌지 않음.
- **GitHub README는 새 탭 열기 불가**: 렌더링 때 `target="_blank"`가 제거됨. 사용자가 요청했으나 적용 못 함(재요청 시 같은 답).
- **임베딩 리포트 링크**: `ETF_RAG/eval/EMBEDDING_COMPARISON.md`(2026-06-29 측정)가 최신. 이후 임베딩 모델·실험 변화 없음.
- **프로필 저장소**: 로컬 작업 공간은 `/Users/m2222n/Work/Personal/m2222n` 하나(오래된 복사본 `/Users/m2222n/Work/m2222n`, `/Users/m2222n/m2222n`은 12/7 삭제). PR #3~#9 머지.
  - AI_agent 카드: "백필" → 쉬운 말, 배지 12개 추가, 수치 최신화(ETF 약 1,200 + 주식 약 2,800·약 910만 행·테스트 944·8탭·차트 11종), "SaaS" → "웹앱", KIS 실시간은 "로컬 전용"·푸시 "꺼 둠"으로 운영 실제 반영, 기간 "2025.11 ~ 2026.12 (잠정 중단, 서비스는 운영 중)".
  - 3D_printer_automation 카드(회사): `factory.flickdone.com` 링크·서버 번호·사람 이름·시험기관명·성적서 번호·협력사명 제거, 빈피킹 실물 집기 5/5(12/4)·F1 0.64→0.88·SW 시험성적서(30건 3초 이내, 평균 0.010초)·79 라우트·9탭 반영, 역할 "Physical AI Engineer / 풀스택 개발자"("단독" 삭제). 회사 저장소는 읽기만 함.
  - 상단: 직무 "Physical AI Engineer & AI Developer", 소개 "컴퓨터공학과 데이터 과학을 전공했고, 지금은 Computer Vision & Robotics를 공부하며 제조 공정 자동화에 적용하고 있습니다.", 이메일 배지는 네이버 주소 유지(아이콘만 네이버), 블로그 배지는 사용자 요청으로 넣지 않음.
  - 기술 스택 배지: 영역 재구성 후 사용자가 직접 골라 줄임(76 → 60). 뺀 것 = JavaScript·Prophet·PointNet++·ONNX·trimesh·RealSense·Remote I/O·Kiwi BM25·Vite·Capacitor·PWA·pykrx·pytest·Vitest·Edge AI·NSSM, YOLO 표기는 "YOLO"만. 기준(Claude 제안, 사용자 수용) = "물으면 왜 썼고 어떻게 동작하는지 설명할 수 있는 것만 상단에, 나머지는 프로젝트 카드에".
- **Gmail 변경 보류**: `m2222n@gmail.com`은 이미 사용 중 → `m2222n.dev@gmail.com` 후보(도메인 `m2222n.dev`·`m2222n.ai` 모두 비어 있음, 12/7 사용자 확인). 대학원 입시 중이라 **확정 뒤(2027-01 초 예상)** 진행. 그때 프로필 이메일 배지도 교체.

