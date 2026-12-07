# ETF RAG 챗봇 - 실서비스 프로젝트

## 프로젝트 개요

**목표:** 부트캠프 과제 수준의 ETF 챗봇을 **실제 사용 가능한 서비스**로 발전시키면서 RAG + AI Agent를 깊이 학습한다.

**핵심 차별점 (ChatGPT와 다른 이유):**
- 실시간 ETF 데이터 (오늘의 NAV, 수익률, 거래량) — ChatGPT는 학습 데이터 기준, 우리는 오늘 기준
- 공식 투자설명서/운용보고서 기반 정확한 답변 + 출처 보장
- ETF 비교 분석 특화 (표/차트 자동 생성)
- Function Calling 기반 Multi-Tool Agent — 질문에 따라 도구를 자동 선택

**GitHub:** https://github.com/m2222n/AI_agent.git
**배포 (Streamlit, 프로토타입):** https://aiagent-5ejryv4fsnjvhrevzwn3ct.streamlit.app/
**배포 (SaaS, Railway — 2026-06-09 실제 배포 성공):**
- 프론트(Next.js): https://radiant-abundance-production-bdf0.up.railway.app
- 백엔드(FastAPI): https://aiagent-production-75ca.up.railway.app

---

## 기술 스택

| 구분 | 현재 (Phase 2) | 목표 (서비스) |
|------|----------------|--------------|
| LLM | GPT-4o only | GPT-4o-mini (기본) + GPT-4o (복잡 질문) — 라우팅 |
| Vector DB | **FAISS** (인메모리) | **Pinecone** (free tier, 서버리스) |
| 데이터 | **pykrx** (ETF ~1,088 + 주식 ~3,100 전종목, 12년 보존) + **yfinance** (장중 15분 지연) + **한국투자증권 OpenAPI** (REST 현재가/호가 + WebSocket 실시간 체결, PR #50~#54) | ✅ 완료 |
| 검색 | **Hybrid Search** (FAISS + Kiwi BM25, RRF + **Cohere Rerank v3.5** + MMR) | ✅ 완료 |
| 임베딩 | **OpenAI text-embedding-3-small** | (→ 추후 BGE-M3 비교) |
| 문서 | 없음 | ETF 투자설명서 PDF 파싱 (PyPDFLoader + RecursiveCharacterTextSplitter) |
| 에이전트 | **LangGraph** + Function Calling + 모델 라우팅 | ✅ 구현 완료 |
| 분류 | ~~키워드 매칭 classifier.py~~ → **LLM 분류** | **LangGraph** 기반 LLM 라우팅 + Function Calling |
| 평가 | 수동 17건 + pytest 51개 | **RAGAS** 자동 평가 (Faithfulness, Relevancy, Context Recall) |
| 한국어 | **Kiwi** 형태소 분석 (BM25 토크나이저) | ✅ 적용 완료 |
| 모니터링 | **LangSmith** (free tier, 환경변수로 활성화) | **LangSmith** (free tier, 파이프라인 트레이싱) |
| 배포 | Streamlit Cloud | Streamlit Cloud (→ 추후 Railway + 커스텀 도메인) |

**예상 월 비용:** $5~17 (개인 프로젝트)

---

## 로드맵

### Phase 0: 프로젝트 리셋 ✅ 완료
> 단일 파일 741줄 → 모듈 분리. 뼈대 잡기.

- [x] 프로젝트 구조 재설계 (모듈 분리)
- [x] 설정 관리 체계 (config.py, .env)
- [x] 테스트 프레임워크 세팅 (pytest, 22개 테스트 통과)
- [x] 기존 app.py 로직을 새 구조로 마이그레이션
- [x] 디렉토리 rename: `2week_etf_chatbot` → `ETF_RAG`

---

### Phase 1: 진짜 데이터 확보 ✅ 완료 (1-3 보류)
> 가짜 데이터로는 서비스가 아님. 이게 없으면 나머지는 전부 의미 없음.

**1-1. pykrx 기반 일배치 데이터 수집**
- [x] pykrx로 국내 ETF 전종목 목록 수집 (종목코드, 이름) — 1084종목 확인
- [x] KRX 로그인 워크어라운드 구현 (2026-02 정책변경 대응, pykrx#276)
- [x] 일별 데이터 수집: 시세(OHLCV) + NAV + 기초지수 + 등락률 — 일괄 API로 전종목 1초
- [x] ETF 보유종목(PDF 구성종목) 수집 — 거래대금 상위 100개
- [x] 추적오차율, 괴리율 수집
- [x] 수익률 계산 (1일/1주/1개월/3개월/1년) — `collect_bulk_returns()` 일괄 API × 5기간
- [x] 주요 ETF 선별 기준 정의 — 거래대금 1억+, 종가 0 제외 (`ETF_SELECTION` in config.py)

**1-2. 데이터 저장 구조** ✅ 완료
- [x] etf_data.json 하드코딩 → 자동 갱신 구조로 전환 (loader.py 리팩토링 완료)
- [x] config.py: `get_latest_collected_path()` — 최신 수집 파일 자동 탐색
- [x] retriever.py: 수집 데이터 metadata 호환성 수정 (id/ticker fallback)
- [x] sidebar.py: 수집 데이터 포맷 대응 (종가/등락률/거래대금 표시, 상위 20개)
- [x] 테스트 29개 전체 통과 (loader 12개: 수익률+필터링 추가)
- [x] **SQLite 데이터베이스** — 영구 보존 (daily_prices/returns/stock_fundamentals), WAL 모드, 8테이블 (instruments, daily_prices, returns, holdings, collection_log, stock_fundamentals, dart_corp_codes, financials_no_data)
- [x] loader.py 4-tier 우선순위: SQLite DB → collected/ → deploy/ → 하드코딩 fallback
- [x] deploy/ 배포용 데이터 (Streamlit Cloud용, Git 추적, ~1MB)
- [x] collector.py 듀얼 라이트: JSON + SQLite 동시 저장
- [x] 데이터 정합성 검증 로직 — validate_result() 구현 완료

**1-3. 한국투자증권 OpenAPI 연동**
- [x] 한국투자증권 계좌 개설 (2026-06-10)
- [x] KIS Developers 앱 등록 + API 키(appkey/appsecret) 발급
- [x] 실시간 시세 조회 연동 (REST, PR #50) — `src/data/kis_client.py` 현재가(FHKST01010100), realtime.py가 KIS 우선→yfinance fallback. 추후 WebSocket
- [x] 에러 핸들링 패턴 적용 (timeout, OAuth 토큰 디스크 캐시/재발급 분당 1회 제한 회피, rt_cd/HTTP 오류 시 None→fallback)

**1-4. 수집 자동화** ✅ 완료
- [x] 일배치 셸 스크립트 (`scripts/daily_collect.sh`) — **수동 실행용으로 격하**(2026-10-08)
- [x] ~~macOS launchd plist — 매일 18:30 자동 실행~~ → **2026-10-08 해제**. 로컬 venv(Python 3.9)가 pykrx≥1.2.9(Python≥3.10)를 못 받아 9/29부터 조용히 실패·감시 부재 → Actions 단일 파이프라인으로 통합. plist는 보존(수동용). 상세 `scripts/README_cron.md`
- [x] **Actions 누락 영업일 자동 백필** (`daily-collect.yml` Backfill 스텝, 2026-10-08) — 수집 직후 `verify_and_recover.py --days 10`으로 빈 날 재수집·유령 행 삭제 → 며칠 실패해도 자가 치유
- [x] **GitHub Actions** (`.github/workflows/daily-collect.yml`) — 매일 18:30 KST, deploy/ JSON + SQLite DB 갱신 → auto-commit/push → Streamlit Cloud 자동 재배포
- [x] `scripts/collect_for_deploy.py` — GitHub Actions용 경량 수집 (SQLite 없이 JSON만, 재무제표는 월요일만)
- [x] `scripts/collect_full.py` — GitHub Actions용 통합 수집 (deploy JSON + SQLite DB 동시 갱신, KST 타임존, 월요일 재무제표 갱신)
- [x] `scripts/upload_db_to_release.sh` — 로컬 DB → GitHub Release asset 초기 업로드 (zstd 압축)
- [x] GitHub Release `db-latest` — SQLite DB를 Release asset으로 관리 (Mac 없이도 DB 갱신 가능)
- [x] 수집 결과 로깅 (`logs/collect_YYYYMMDD.log`) + 실패 시 macOS 알림
- [x] 30일 이상 된 수집 파일/로그 자동 삭제
- [x] 수집 검증 + 누락 자동 보충 (`scripts/verify_and_recover.py` — 최근 5영업일 DB 검증, 자동 재수집)
- [x] pykrx 로깅 오류 방어 (`_PykrxFilter` — `record.args`가 dict인 malformed 로그 필터링)
- [x] 12년 백필 완료 (2014-01-01 ~ 2026-04-10, ETF+주식 전종목, 800만 행, 1.5GB)
- [x] yfinance 백필 스크립트 — KRX 슬라이딩 윈도우 밖 구간(2014-01-01~04-17) 보충 (auto_adjust=False 원시 가격)
- [x] 데이터 영구 보존 정책 — prune_old_data에서 daily_prices/returns/stock_fundamentals 삭제 중단 (KRX 재수집 불가)
- [x] 수집 Watchdog 워크플로우 (`.github/workflows/watchdog-collect.yml`) — 20:30 KST 검증, 미실행 시 자동 재트리거 + GitHub Issue 알림
- [x] 수집 실패 알림 (`daily-collect.yml` notify-failure job) — 실패 시 GitHub Issue 자동 생성

**자기 검증:** "내일 실제 ETF 가격이 반영되나?" → No면 실패

---

### Phase 2: RAG 파이프라인 재구축 ✅ 핵심 완료 (2-3~2-4 보류)
> RAG를 "제대로" 하는 단계. 면접에서 "왜 이 구조인가?" 에 답할 수 있어야 한다.

**2-1. 하이브리드 검색 (FAISS + Kiwi BM25)** ✅ 완료
- [x] **Kiwi** 형태소 분석기 도입 (한국어 BM25 토크나이저, `kiwipiepy`)
- [x] **FAISS + BM25 하이브리드 검색** 구현 (`HybridRetriever` 클래스)
- [x] **RRF (Reciprocal Rank Fusion)** 결합 — dense 70% + sparse 30%
- [x] **MMR (Maximal Marginal Relevance)** — Jaccard 유사도 기반 다양성 확보 (λ=0.7)
- [x] 임베딩: **OpenAI text-embedding-3-small** 명시 적용
- [x] FAISS 단독 검색 하위 호환 유지 (retriever.py)
- [x] **ETF 이름/티커 직접 매칭** — 질문에서 ETF 이름을 찾아 문서 직접 매핑 (Hit Rate 45%→75%)
- [x] **부분 키워드 매칭** — Kiwi 토큰화 후 per-keyword best match (최단 이름 우선, 중복 방지)
- [x] **접두어 매칭** — "TIGER 차이나전기차" → "TIGER 차이나전기차SOLACTIVE" (공백 제거 비교)
- [x] **한글 별칭 매핑** — 영문 포함 종목명의 한글 등가 별칭 등록 (POSCO→포스코, LG→엘지 등)

**2-2. PDF 문서 처리 파이프라인** ✅ 완료 (파이프라인 구축, PDF 미적용)
- [x] `pdf_loader.py` — PyPDFLoader + RecursiveCharacterTextSplitter (chunk_size=1000, overlap=100)
- [x] 파일명 기반 메타데이터 추출 ({ticker}_{name}_{doc_type}.pdf)
- [x] `create_documents(include_pdfs=True)`로 ETF 데이터 + PDF 통합
- [ ] ETF 투자설명서 PDF 수집 및 적용 (pdfs/ 디렉토리에 파일 추가 시 자동 인식)

**2-3. Vector DB 듀얼 백엔드** ✅ 완료
- [x] Pinecone 서버리스 백엔드 추가 (free tier, aws us-east-1, 자동 인덱스 생성)
- [x] FAISS/Pinecone 자동 선택 + Pinecone 실패 시 FAISS 자동 fallback
- [ ] Pinecone sparse-dense 하이브리드 검색으로 전환

**2-4. Re-ranking** ✅ 완료
- [x] **Cohere Rerank v3.5** 적용 — RRF 결합 후 cross-encoder 재정렬, MMR 전 삽입
- [x] Graceful fallback: API 키 없으면 자동 비활성화, API 오류 시 원래 순서 유지

**2-5. 평가 체계** ✅ 기본 구축 완료
- [x] RAGAS 평가 파이프라인 구축 (`eval/run_eval.py` — retrieval-only + full RAGAS 모드)
- [x] 평가 데이터셋 구축 (`eval/eval_dataset.json` — 50개 질문)
- [x] 변경 전후 정량 비교 기록 (`eval/results/` — JSON, 5회 평가)
- [x] 에이전트 전환 후 재평가: Hit Rate 88% 유지 (검색 품질 변화 없음)
- [x] 주식 질문 25개 추가 (총 75개), 주식 검색 평가 파이프라인 확장
- [x] 주식 확장 후 재평가: 전체 90.8%, ETF 88%, 주식 100%, 혼합 100%
- [x] 주식 도구 확장 + 75개 데이터셋 재평가: 전체 91.9%, ETF 88%, 주식 100%, 혼합 100%
- [x] 5차 프롬프트 개선 + min_rrf_score 필터: 전체 **95.2%**
- [x] RAGAS Full 평가 (에이전트 기반): Baseline F=0.500, AR=0.423, CR=0.336
- [x] 프롬프트 개선 후 재평가: F=0.521(+0.021), AR=0.301(-0.122), CR=0.400(+0.064)
- [x] RAGAS 평가 context에 구조화 데이터 포함: F=0.529, AR=0.341, CR=0.492(+0.156)
- [x] recommend/risk 프롬프트 데이터 근거 강화: F=0.549, F(RAG)=0.578, CR=0.469
- [x] 5차: 구조화 데이터 활용 원칙 프롬프트 추가 + enrichment 헤더 강화 + min_rrf_score 0.002→0.01 → **Hit Rate 91.9%→95.2%**
- [x] 6차: ground_truth 날짜 독립 개선 + 도구 결과 context 포함 + stratified sampling (8유형 균등) → **Hit Rate 95.5%, CR(RAG)=0.371**
- [x] 7차: eval 데이터셋 보정 (4개) + retriever 검색 개선 (부분 키워드 매칭, 접두어 매칭, 한글 별칭) → **Hit Rate 100.0% (162/162)**
- [x] 8차: RAGAS 답변 품질 재개선 — 컨텍스트 조립 강화 + 프롬프트 수치 인용 강제 + AR 한국어 역질문 프롬프트 + ground_truth 44개 보정 → **F=0.688(+0.277), AR=0.709(+0.601), CR=0.854(+0.521)**

**자기 검증:** "100개 문서에서 정확한 답을 찾는가?" → 정량 평가 없으면 실패

---

### Phase 3: 에이전트 + LLM 응답 품질 ✅ 완료
> "ChatGPT보다 나은 점이 있나?" 에 답할 수 있어야 한다.

**3-1. LangGraph 기반 에이전트** ✅ 구현 완료
- [x] LangGraph 도입 — 키워드 classifier.py → LLM 라우팅 그래프 (`agent.py`)
- [x] LLM 기반 질문 분류 (`classify_with_llm()`, 키워드 fallback 유지)
- [x] Function Calling 도구 정의 (`tools.py`) — 14개:
  - `search_etf`: 하이브리드 RAG 검색
  - `compare_etfs`: ETF 비교 분석 (개별 검색 후 병합)
  - `get_etf_list`: 카테고리별 ETF 목록 검색
  - `search_stock`: 주식 RAG 검색
  - `compare_stocks`: 주식 비교 분석 (PER/PBR/시가총액/배당)
  - `get_stock_list`: 주식 카테고리별 목록 검색
  - `get_realtime_price`: 장중 실시간 시세 (yfinance, 15분 지연) + 장 외 종가 fallback
  - `analyze_sector`: 종목→ETF 역인덱스 기반 보유종목/섹터 분석 + 밸류에이션 위치
  - `get_technical_indicators`: 기술적 지표 분석 (MA/RSI/MACD/볼린저/골든크로스)
  - `get_stock_correlation`: 종목 간 상관관계 + 베타 계수 분석
  - `simulate_portfolio`: 포트폴리오 백테스트 (수익률/MDD/샤프/변동성) + KODEX 200 벤치마크 비교 (알파/추적오차)
  - `get_financial_statements`: 분기별 재무제표 (매출/영업이익/순이익/마진/성장률, OpenDart)
  - `predict_price_outlook`: 4축 가격 전망 (기술적+펀더멘털+Ridge회귀+Prophet, EMA 피처, Bootstrap CI, 6m/1y 지원)
  - `get_stock_news`: 종목 뉴스 수집 + GPT 감성 분석 (Google News RSS, 긍정/부정/중립/혼재)
- [x] 검색 결과 부족 시 재검색 순환 구조 (Conditional Edge, 최대 2회)
- [x] 스트리밍 에이전트 (`stream_agent()` — 이벤트 기반 UI 업데이트)
- [x] 토큰 단위 스트리밍 (`stream_mode=["messages","updates"]` — AIMessageChunk 누적)
- [x] 멀티 도구 병렬 호출 (`ThreadPoolExecutor`, 2개+ 도구 동시 실행, 순서 보장)

**3-2. 모델 라우팅** ✅ 구현 완료
- [x] 단순 질문 (simple/general) → GPT-4o-mini, 복잡한 비교/분석 (compare/recommend/risk) → GPT-4o
- [x] 라우팅 기준: LLM 분류 결과 기반 자동 선택
- [x] 비용 모니터링: LangSmith 트레이싱 연동 (환경변수 설정 시 자동 활성화)

**3-3. 응답 품질**
- [x] 구조화 데이터(가격/수익률) + 비구조화 데이터(투자설명서) 통합 응답 (_enrich_with_structured_data)
- [x] Hallucination 방어: 검색 결과 없으면 "모른다" (프롬프트 모순 수정 + min_rrf_score 필터)
- [x] 프롬프트 개선: 데이터 기반 의견 제공 + 면책 문구 (투자 권유 아닌 참고용 의견)
- [x] 프롬프트 개선: 데이터에 없는 항목(수수료, 위험등급, 배당정책) 출력 방지
- [x] 프롬프트 개선: general 질문에 금융 지식 활용 허용
- [x] 프롬프트 6차: 종목 추천/선정 원칙 추가 (다각도 분석 필수, PER 100+ 경고, 카테고리 중복 금지, 기간별 기준)
- [x] 프롬프트 6차: recommend 타입 전면 개편 (4단계 프로세스, 품질 기준 7개, 다각도 검증 체크리스트)
- [x] 프롬프트 6차: 면책 문구 순화/통일 (5곳, "투자 판단은 본인의 책임" → "추가 조사와 전문가 상담 권장")
- [x] 보유종목(상위 10개) 구조화 데이터 enrichment 추가
- [x] Hallucination 방어: CoV 검증 — LangGraph verify 노드 (도구 사용 전체 질문 대상, general만 제외)
- [x] Structured Output 적용 — Pydantic `QuestionClassification` + `with_structured_output()` (LLM 분류 JSON 강제)
- [x] FAISS 디스크 캐싱 — `save_local/load_local` + MD5 해시 기반 캐시 무효화 (냉부팅 시 임베딩 재호출 방지)
- [x] 대화 히스토리 토큰 관리 (tiktoken 카운팅, _trim_history)
- [x] 비교 질문 시 표/차트 자동 생성 (structured_data 이벤트 + charts.py)
- [x] 검색 결과 캐싱 (@st.cache_data, ttl=1h)

**자기 검증:** "ChatGPT보다 나은 점이 있나?" → 없으면 실패

---

### Phase 4: 서비스 마감 + 포트폴리오
> "친구한테 URL 보내서 쓰라고 할 수 있나?" 에 부끄럽지 않아야 한다.

**4-1. 즉시 (커밋/배포/문서화)** ✅ 완료
- [x] Git 커밋 + 푸시 (주식 확장 전체)
- [x] README + 아키텍처 다이어그램 (Mermaid 플로차트, 포트폴리오용)
- [x] 비용 분석 문서 (README에 월 $5~17 비용 분석 포함)

**4-2. UI/UX 개편**
- [x] 비교 질문 시 표/차트 자동 생성 (st.bar_chart + 마크다운 테이블, ETF+주식 모두 지원)
- [x] UI/UX 전면 개편 (커스텀 CSS, 반응형, styles.py)
- [x] 에러 핸들링 완성 (API 타임아웃/인증/네트워크/Rate Limit 분류, graceful degradation)
- [x] 사용자 피드백 루프 (부정 피드백 사유 수집, 만족도 통계, sidebar 표시)
- [x] LangSmith 모니터링 연동 (환경변수 설정 시 자동 트레이싱)
- [x] 탭 분리 UI (종합 채팅 / 기술적 분석 / 재무제표 / 비교 분석 / 가격 전망 / 섹터 분석) — tabs.py
- [x] 후속 질문 버튼 (on_click 콜백 + session_state 패턴)
- [x] 탭 종목 입력 자동완성 (text_input + 부분 매칭 selectbox, ~4,200종목 검색, 이름/티커 매칭)
- [x] 재무제표 탭 분기 수 동적 조정 (slider 1~최대분기, 2015년부터 전체 데이터)
- [x] 프롬프트 데이터 범위 안내 (시세 2014년~, 재무제표 2015년~, LLM 학습 데이터 기준 답변 방지)
- [x] 차트 제목/범례 겹침 수정 (subplots_adjust + fig.text 위치 조정)
- [x] 홈 버튼 왼쪽 상단 배치 ("🏠 홈으로 돌아가기", 대화 히스토리 초기화)
- [x] 기능 카드 4개 탭 네비게이션 (클릭 시 해당 탭 자동 전환, JS 주입)
- [x] 탭 UI 성능 최적화 (@st.cache_resource/cache_data, selectbox 전환, 차트/DB 캐싱)
- [x] 탭 순서 변경 (전망↔비교) + 재무제표 카드 추가 + 카드 네비게이션 JS 스코핑 수정
- [x] 단계별 로딩 spinner (3단계: DB 다운로드→데이터 로드→인덱스 구축)
- [x] 실시간 시세 카드 → 사이드바 주식 탭 전환 + 검색 포커스 (JS)
- [x] 홈 버튼 탭 리셋 (세션 초기화 + 종합채팅 탭 전환)
- [x] 차트 X축 연도 변경점 강제 표시 + 차트 제목 기준일 연도 표시
- [x] 기술 분석 days 파라미터 파이프라인 (사용자 기간 지정, 데이터 범위 안내)
- [x] 사이드바: st.metric→st.markdown (잘림 수정) + 업데이트 시간 안내
- [x] 모바일 반응형 CSS 강화 (line-height, 테이블 가로 스크롤, 768px 태블릿 + 480px 소형 폰 breakpoint, 멀티컬럼 스택)
- [x] 섹터(업종) 분석 탭 추가 (업종별 등락률/시총 차트, 업종 상세 종목 차트, 밸류에이션 요약)
- [x] 관심종목(watchlist) 기능 (사이드바 ⭐ 토글, 홈 리셋 시 보존)
- [x] 비교 탭 밸류에이션 차트 (PER/PBR/배당 side-by-side), 기술 탭 장중 시세 차트 (yfinance 15분봉)
- [x] 포트폴리오 시뮬레이션 차트 (wealth curve + drawdown), 재무제표 실적 추이 차트 (매출/이익 바 + 마진 라인)

**4-3. 데이터/분석 확장**
- [x] yfinance 장중 시세 연동 (15분 지연, 계좌 불필요, get_realtime_price 도구)
- [x] 종목→ETF 역인덱스 + 섹터 분석 (analyze_sector 도구, 보유종목 cross-reference)
- [x] KIS OpenAPI 실시간 시세 연동 (PR #50·#52·#53·#54) — REST 현재가(FHKST01010100)/호가(FHKST01010200) + WebSocket 체결(H0STCNT0 온디맨드 구독). 기술탭 PriceCard(WS→REST fallback)+OrderbookCard. 상세: CLAUDE.local.md "Phase F-2"
- [x] 포트폴리오 시뮬레이션 (Phase C-5 `simulate_portfolio` 도구 — 12년 데이터 백테스트, 수익률/MDD/샤프 + KODEX 200 벤치마크)

**4-4. 아키텍처 고도화 (→ Phase F/G로 통합)**
- [x] Pinecone 듀얼 백엔드 (FAISS+Pinecone, 자동 fallback)
- [ ] **Phase F: SaaS 전환** — FastAPI + React/Next.js + KIS 실시간 시세 + KoELECTRA 감성 분석
  - [x] **F-1 백엔드 골격** (2026-06-08): `api/` 패키지 — FastAPI `/health`·`/chat`·`/stream`(SSE). 기존 agent(`run_agent`/`stream_agent`)를 Streamlit 없이 래핑, 동기 호출은 threadpool 경유. Streamlit 앱과 병행.
  - [x] **F-4a 프론트 골격** (2026-06-08): `frontend/` Next.js 16(App Router/TS/Tailwind v4) — health 게이트 + 비스트리밍 `/chat` 채팅 UI.
  - [x] **F-4b SSE 스트리밍** (2026-06-08): `/stream` SSE 실시간 토큰 타이핑(@microsoft/fetch-event-source) + react-markdown/remark-gfm + 도구 상태줄.
  - [x] **F-4c 차트/비교표** (2026-06-08): structured_data 인라인 렌더 — technical/portfolio_chart base64 PNG, comparison_table 항목별 전치 표(+상대수익률 차트).
  - [x] **F-4d 멀티턴/마감** (2026-06-08): chat_history 멀티턴(대명사 참조) + 후속질문 칩 + localStorage 영속(텍스트만) + 대화 초기화 + 모바일 반응형. **F-4 프론트 채팅 완성.**
  - [x] **탭 REST API** (2026-06-08): `api/tabs.py` — `/tabs/{technical,financial,comparison,outlook,sector,tickers}` 엔드포인트. Streamlit 탭 함수를 Streamlit 없이 래핑(기존 함수 재사용). 테스트 670개.
  - [x] **프론트 탭(공통+기술분석)** (2026-06-08): NavBar(6탭 URL 라우트) + TickerSearch(디바운스 자동완성) + `/technical` 페이지(지표+차트).
  - [x] **프론트 탭 완성(재무/비교/전망/섹터)** (2026-06-08): 나머지 4탭 같은 패턴. **F-4 프론트 6탭(채팅+5데이터) 완성 — Streamlit 기능 패리티 달성.**
  - [x] **F-5 도커화/배포 설정** (2026-06-08): 백엔드/프론트 Dockerfile + docker-compose + DEPLOY.md(Railway) + CORS_ORIGINS env화. 실제 배포는 직접(계정/비용). 영속 볼륨(ETF_DATA_DIR)은 권장 후속으로 문서화.
  - [x] **F-1잔여 (A) JWT 인증 백엔드** (2026-06-08): 동기 SQLAlchemy 사용자 DB(stock DB와 분리, Postgres prod/sqlite dev) + bcrypt + PyJWT + `/auth/signup,login,me` + get_current_user.
  - [x] **F-1잔여 (B) 유저별 저장 CRUD** (2026-06-08): Watchlist/ChatHistory 모델 + `/me/watchlist`·`/me/history` CRUD(get_current_user 뒤, 유저 격리). 테스트 684개.
  - [x] **F-1잔여 (C) 프론트 인증 UI** (2026-06-09): lib/auth(토큰)+AuthContext + `/login`(로그인/회원가입 토글) + NavBar 로그인/로그아웃 + chat/stream Bearer 스레딩 + **로그인 시 서버 대화이력 로드/append**(비로그인은 localStorage). **로그인 선택제 — 비로그인도 전 기능 사용.** **Phase F-1 완료(인증+유저저장+프론트).** 후속: 실제 배포, PWA(저비용), F-2 KIS.
  - [x] **관심종목(watchlist) 프론트 UI** (2026-06-09): `/me/watchlist` 연결 — useWatchlist hook(낙관적 토글) + ⭐ 토글(기술탭) + 홈 관심종목 칩(→/technical?ticker=). 로그인 시에만.
  - [x] **PWA(설치형, 비용 0)** (2026-06-09): app/manifest.ts(standalone) + 아이콘(192/512) + public/sw.js(same-origin GET network-first, API 미캐시) + SW 등록(prod). 휴대폰 "홈 화면에 추가"→앱처럼 전체화면. 앱스토어 불필요. 푸시는 후속(VAPID+서버).
  - [x] **🚀 실제 Railway 배포 성공** (2026-06-09): 2서비스(백엔드 ETF_RAG/ + 프론트 ETF_RAG/frontend/) Dockerfile 배포. env: 백엔드 OPENAI_API_KEY/JWT_SECRET/CORS_ORIGINS, 프론트 NEXT_PUBLIC_API_BASE(빌드ARG). **실제 동작 확인(채팅·탭).** 배포 함정: ①fc-cache not found→fontconfig 추가(#37) ②프론트 Railway가 $PORT=8080 주입→Next standalone이 8080 listen→도메인 포트도 8080으로 맞춤(3000 아님). 무료 trial $5/30일(이후 Hobby $5/월~). 후속: F-2 KIS(신분증), 푸시, 도메인.
  - [x] **채팅 패리티 보강** (2026-06-10): Streamlit 대비 누락분 일부 — 동적 추천질문(`/tabs/movers` 급등/급락/거래대금) + 피드백(`/feedback` 익명/로그인) + 에러 재시도 버튼.
  - [x] **사이드바 신설** (2026-06-10): `/tabs/overview`(데이터현황+ETF/주식 거래대금TOP+섹터) + Sidebar(데스크톱 좌측, 종목검색, 클릭→기술분석).
  - [x] **기술 분석 탭 보강** (2026-06-10): `/tabs/intraday`(장중 15분봉) + 11개 지표 전부(스토캐스틱/일목/CCI/ADX/OBV/ATR) + 골든/데드크로스.
  - [x] **🎯 Streamlit ↔ SaaS 기능 패리티 완료** (2026-06-10): PR #42~#48 (7개). 비교탭(returns 버그수정/5기간 수익률/분기실적/기간선택) + 재무탭(1~5년 기간) + 전망탭(Prophet·통계 축 렌더 버그수정) + 5탭 데이터범위 안내문 + 기술탭 10년 + **방문자 카운터**(`/stats/visit` Supabase, Railway 백엔드 env 등록·라이브 검증 완료 누적 148) + 사이드바 업종 필터. 2회 Explore 대조로 누락분 색출. **상세는 CLAUDE.local.md "SaaS ↔ Streamlit 격차 체크리스트".**
  - [x] **F-2 KIS 실시간 시세** (2026-06-12~15, PR #50·#52·#53·#54): `kis_client`(REST 현재가 FHKST01010100/호가 FHKST01010200, OAuth 토큰 디스크캐시) + `kis_ws`(WebSocket 체결 H0STCNT0 온디맨드 구독/refcount). `/tabs/price`·`/tabs/orderbook`·`/tabs/price/stream`(SSE). 기술탭 PriceCard(WS 우선→REST 폴링 fallback)+OrderbookCard. 장중 라이브 검증. yfinance/종가 fallback 유지. 상세: CLAUDE.local.md "Phase F-2".
  - [x] **모바일 사이드바 드로워 + 반응형** (2026-06-12, PR #51): 사이드바가 lg:block이라 모바일에서 통째로 숨겨지던 격차 → ☰ 드로워(ChromeShell) + 데이터탭 그리드/줄바꿈 반응형. 상세: "Phase F-mobile".
  - [x] **웹 푸시 알림** (2026-06-15, PR #55·#56): VAPID + `PushSubscription` + SW push 핸들러 + PushToggle(구독) / `run_watchlist_alerts`(관심종목 ±5% 일일 자동발송, `/push/run-watchlist-alerts` X-Cron-Token, daily-collect 트리거). transformers 불필요. 상세: "Phase F: 웹 푸시".
  - [x] **코드 점검 라운드** (2026-06-15, PR #57): PR #50~#56 점검 → kis_ws 재연결 실버그 1건 수정(+회귀테스트). 나머지 클린.
  - [x] **F-3 로컬 감성 분석** (2026-06-16, PR #58): 뉴스 감성 분류를 로컬 `snunlp/KR-FinBert-SC`(사전학습, 선택적 설치)로 — 분류 로컬→GPT fallback, 요약은 GPT 하이브리드. torch 미설치 시 기존 GPT. 상세: "Phase F-3".
  - [x] **유저 DB 영구화 (Postgres)** (2026-06-18): Railway에 PostgreSQL 플러그인 + `DATABASE_URL=${{Postgres.DATABASE_URL}}` 연결 → 재배포해도 회원/관심종목 보존(이전엔 컨테이너 SQLite라 소실). 코드는 이미 지원, 설정만. curl 라이브 검증(가입201→탈퇴204→재로그인401).
  - [x] **계정 관리** (2026-06-18, PR #63): 비밀번호 변경(`PUT /auth/password`) + 닉네임(표시용, `PUT /auth/profile` + User.nickname) + 회원 탈퇴(`DELETE /auth/me`, 연관 watchlist/chat/push 정리). 프론트 `/account` 페이지 + NavBar ⚙️닉네임. ID찾기=이메일이 곧 ID, 비번찾기=메일인프라 후속. 테스트 +13.
  - [x] **UI 개선 4건** (2026-06-18~23): ①'티커'→'종목코드' 화면 문구(#64) ②재무제표 주식만 검색(ETF 제외)+10년+직접설정(#65) ③비교분석 기간 직접설정(#66) ④섹터 기간 추이 차트(업종 선택 후 1주~10년, 시총 상위20 가중지수, `/tabs/sector?period=`, #68). 상세: CLAUDE.local.md "UI 개선 요청 4건".
  - [x] **주가 DB malformed 자동복구** (2026-06-19, PR #67): Railway에서 `database disk image is malformed`로 주가 SQLite 로드 실패 → `ensure_db`가 `exists()`만 보고 손상 파일 재사용한 게 원인(Release 파일 자체는 정상 확인). `_is_valid_sqlite`(PRAGMA quick_check) + 손상 시 삭제·재다운로드 + 다운로드 크기 검증. 재배포로 복구 확인. 테스트 +8.
  - [x] **가상투자(모의투자) 탭** (2026-06-23, PR #69): 로그인 유저 가상 현금 1억으로 실제 시세 기반 모의투자. `api/paper.py`(`/me/paper/*`) — 4모델(계좌/보유/내역/스냅샷) + 매수(평단가 가중평균)/매도(실현손익) + 체결가=현재가(`_price_blocking` 재사용) + 포트폴리오 평가손익 + 거래내역 + 계좌 초기화 + 유저간 수익률 랭킹. 프론트 `/invest` 탭. 테스트 +15.
  - [x] **가상투자 수익률 추이 차트** (2026-06-23, PR #70): 일별 평가액 스냅샷(PaperSnapshot) 누적 → 수익률 추이 라인. 거래 직후 + `/me/paper/snapshot-all`(X-Cron-Token, daily-collect 트리거) 2경로 기록. `/me/paper/history`(차트). 테스트 +5(전체 821).
  - [x] **가상투자 계좌 초기화 = 라운드 결산** (2026-06-24, PR #71): 초기화 시 직전 라운드 성과(기간·종목별 실현+미실현 손익)를 `PaperRound`에 결산 보존 후 1억 새출발. 확인 모달("초기화" 입력)+`confirm` 서버검증. `/me/paper/rounds`(지난 성적). 프론트 "📚 지난 성적" 섹션. 테스트 +6(전체 825).
- [-] **Phase G: 모바일 앱 (iOS+Android, Capacitor 래핑)** — 🛑 **2026-12-07 스토어 배포 중단 확정**(직무가 피지컬 AI 개발자로 변경된 것이 최대 이유 + 바이브 코딩 시대라 앱 출시의 차별성 낮음). 에뮬 실행·서명 배선까지 한 코드는 보존, 프로젝트는 **웹 유지 + 블로그 새 시리즈 '그 후 #1~#4'로 마무리(12-07 게시 완료)**. 아래는 과거 기록. — 2026-07-15 착수(브랜치 `feat/ios-capacitor`, 미머지). RN 재작성 대신 기존 Next.js 앱을 **Capacitor v8**로 래핑(코드 재작성 0). 계기: 친구 재우(Windows)와 함께, "빨리 올려 홍보". `output:"export"` 정적번들 기기내장(`server.url` 미설정 → Apple 4.2 회피) + OfflineBanner/상태바 네이티브 마감 + CORS는 iOS(capacitor://localhost)·Android(http://localhost) 둘 다 허용. 앱명 "주선생". **iOS·Android 프로젝트 코드 완료·검증 green.** ⚠️**장비 제약(2026-07-27 확정)**: 맥=업무용 Intel 2019, macOS는 Tahoe 26.5.2로 업글함. 그러나 **최신 Xcode 26.6은 Apple Silicon(M1+) 전용 → Intel 맥은 CPU 때문에 설치 불가**(App Store 실물 화면 "M1 이상 필요" 확인). 진짜 관문은 macOS 버전이 아니라 CPU였음(앞선 "Tahoe면 iOS 열림" 판단은 오류·정정). **이 맥으로 iOS 직접 빌드 영구 불가** → iOS는 지인 M1맥/클라우드맥/CI/새 Apple Silicon맥 필요. **번들ID `ai.jusunsaeng.app` iOS·Android 완전 통일 완료**(Android는 자바 패키지 디렉토리까지 이동, 2026-07-31). **결정(2026-07-31)**: 친구 재우 하차 → 정태민 단독, **안드로이드 앱 1개 Google Play 출시로 마무리**(선택지 A). 이 맥+Android Studio로 가능(에뮬 확인, iOS는 Apple Silicon 필요라 제외). **🎉 에뮬 실행 성공(2026-07-31)**: Pixel 8/API 34 x86_64에서 앱 완전 작동 — debug APK 5.0MB, **앱 내 RAG 답변까지 실증**. 과정에서 **CORS 실버그 1건 발견·수정**(Android 14 WebView origin이 `https://localhost`라 차단 → `https?://localhost`로 확장, logcat 실측이 기존 문서 가정을 뒤집음). **main 머지 완료(2026-08-01, `ca45449`)** — `/privacy` 라이브 404→200으로 **Play용 개인정보처리방침 URL 확보**, 백엔드 911 passed. 콜드스타트 UX 개선 `fix/coldstart-ux` **머지 완료**(2026-08-03 `f2faf09`). **서명 배선 + AAB 파이프라인 검증 완료(2026-08-20, `chore/android-signing-prep` `7867fc7` 미푸시)** — 조건부 릴리스 서명(`key.properties` 없으면 미서명 폴백), **`.gitignore`에 keystore/key.properties 누락 발견·수정**(Capacitor 템플릿이 주석처리 상태여서 서명 비번이 커밋될 수 있었음, 더미파일 실측 검증), 아이콘 1024, `bundleRelease` 드라이런 성공(3.6MB 미서명 AAB·appId·앱명·privacy 확인). 서명 배선은 **PR #123 머지 완료**(2026-08-20 `3083cb2`, CI green, origin/main 시크릿 0 확인). **목표 = 프로덕션 정식 출시 완주**(2026-08-21 확정 — 사용자: "이거 자체를 제대로 끝내버리고 싶다". 내부 테스트는 폴백일 뿐, "Google Play 출시"라 쓸 수 있느냐의 급 차이). **테스터 12명/14일 요건**: 형식은 "12명 14일 연속 옵트인"이나 승격 심사에서 **실제 사용 지표를 대조**하므로 **설치만으론 반려**(최다 반려=engagement 부족) → 안전기준 **매일 앱 열기**, **삭제 시 시계 리셋**, 12명이 같은 창에 겹쳐야 하므로 **15~16명 여유 확보**. **유료 대행 ❌**(2026년 집중단속·계정 영구정지 리스크). **⚠️ 지인 풀 매우 제한적**(대학 동기·선후배 없음, 재우 없음 — 회사 오리누 동료+가족뿐이라 갤럭시로 한정하면 12명 사실상 불가) → **품앗이 커뮤니티가 주력·지인은 보조**. **🎯 모집 채널 조사 결과(2026-08-21)**: ⭐**테스트잇 `test.it.kr`** — 무료 크레딧 품앗이인데 **안드로이드 폰 없이 "웹사이트 테스트"(PC 검수)로 크레딧 획득 가능** = "갚을 기기가 없다"는 문제를 우회하는 유일한 자립 수단(**앞선 "아이폰이라 품앗이 불가" 판단 정정**). **반드시 "B 연속형"(14일 3회 인증) 모집** — A 일반형은 요건 미충족. 규모 작아 병행 필요. ⭐**네이버 카페 `cafe.naver.com/devsharing`**("안드로이드 비공개 테스터" 검색) — **어느 개발자는 반나절에 12명 전원 모집** 실증, 크레딧 강제 아닌 부탁문화라 "앱은 못 깔아드리지만 웹/QA로 돕겠다" 제안 여지. 3순위=카톡 오픈채팅·`테스터 품앗이` 앱·LaunchPad(초기단계). 4순위=Reddit `r/AndroidClosedTesting`. **⚠️실전 함정: "이메일 등록만 하면 된다"고 착각한 팀이 "다운로드 없으면 승격 거절" 뒤늦게 알고 전원 재연락** → **등록→옵트인→설치→매일 사용이 한 세트**. **남은 것: keystore(사용자 직접·비번 입력) → 서명 AAB → 스크린샷 → Play $25 → 비공개 테스트 업로드 → 테스터 12명 14일 → 프로덕션 승격.** 상세: CLAUDE.local.md "🔑 테스터 12명/14일 요건". **보안점검 all green**(앱 번들에 시크릿 전무·프로덕션 JWT_SECRET 실증). 출시 절차 11단계는 `frontend/ANDROID_RELEASE.md`. 유지비 월 $5~15(Railway+OpenAI). 상세: CLAUDE.local.md "모바일 앱화" + `frontend/ANDROID_RELEASE.md` + memory/project_ai_agent_ios_app
- [ ] 한국어 임베딩 모델 비교 (BGE-M3 vs text-embedding-3-small, 검색 품질 불만 시)
- [ ] KRX 시세정보 재배포 라이선스 검토 (상용화 시 필수)

**자기 검증:** "친구한테 URL 보내서 쓰라고 할 수 있나?" → 부끄러우면 실패

---

### Phase D: 기술적 지표 확장 + 차트 이미지 + 예측 응답 ✅ 완료
> "기술적 분석 차트까지 보여주는 서비스인가?" 에 답할 수 있어야 한다.

**D-1. 기술적 지표 6개 추가** ✅ 구현 완료
- [x] `_get_ohlcv()` 헬퍼 추가 (OHLCV 전체 조회, _get_closes()와 병행)
- [x] `calc_stochastic()` — %K/%D, 과매수/과매도 신호
- [x] `calc_ichimoku()` — 전환선/기준선/선행스팬A·B/치코우/구름대 상태
- [x] `calc_cci()` — CCI 지표, ±100 기준 신호
- [x] `calc_adx()` — ADX/+DI/-DI, 추세 강도 판정
- [x] `calc_obv()` — OBV + 20일 MA, 매집/분산 판정
- [x] `calc_atr()` — ATR + ATR%, 변동성 수준 판정
- [x] `get_technical_summary()` 확장 — 6개 지표 추가 반환
- [x] `get_technical_indicators` 도구 포맷 확장 (6개 지표 출력 섹션)
- [x] 프롬프트에 6개 지표 키워드 + 해석 기준 추가
- [x] 테스트 46개 추가 (6개 지표 × ~6-8 + 통합)

**D-2. 기술적 분석 차트 이미지** ✅ 구현 완료
- [x] `src/data/chart_generator.py` — matplotlib 3단 차트 (가격+MA+볼린저 / RSI / 거래량+MACD)
- [x] base64 PNG 반환 → structured_data 이벤트 → `st.image()` 렌더링
- [x] 깔끔한 디자인 (커스텀 컬러, 스파인 제거, 그리드, 주석 라벨)
- [x] 한글 폰트 fallback (AppleGothic → NanumGothic → sans-serif)
- [x] `packages.txt` — Streamlit Cloud 한글 폰트 (fonts-nanum)
- [x] `src/ui/charts.py` — `try_parse_structured_data()` 일반화 (comparison_table + technical_chart)

**D-3. 예측 질문 종합 응답** ✅ 구현 완료
- [x] 예측/전망 질문 시 `get_technical_indicators` + `get_financial_statements` 함께 사용하도록 프롬프트 안내
- [x] 응답 구조: 기술적 분석 요약 → 재무제표 요약 → 종합 판단 → 리스크 → 면책
- [x] 확정적 표현 금지, 데이터 기반 가능성 표현

---

### Phase C: 정량 분석 ✅ 완료
> "기술적 분석까지 되는 서비스인가?" 에 답할 수 있어야 한다.

**C-1. 기술적 지표** ✅ 구현 완료
- [x] `src/data/technical.py` — MA(5/20/60/120), EMA, RSI(14), MACD(12,26,9), 볼린저 밴드(20,2) 계산
- [x] 골든크로스/데드크로스 판정 (5/20, 20/60, 60/120 MA 교차 감지)
- [x] 추세 판정 (MA 정배열/역배열 기반)
- [x] `get_technical_indicators` 도구 추가 (9번째 LangGraph 도구)
- [x] 프롬프트에 기술적 지표 사용 안내 + 해석 기준 추가
- [x] 테스트 29개 (MA 6 + RSI 5 + MACD 4 + 볼린저 5 + 크로스 4 + 통합 3 + 도구 2)

**C-2. 업종별 밸류에이션 분포** ✅ 구현 완료
- [x] 업종 내 상대적 위치 (PER/PBR 백분위) — `_calc_percentile()`, `_format_valuation_position()`
- [x] analyze_sector 도구에 밸류에이션 분포 통계 추가 (PER 분포 구간, 중간값, PBR<1 저평가 수, 고배당 수)
- [x] 종목 검색 시 업종 내 밸류에이션 상대 위치 자동 표시

**C-3. 종목 간 상관관계/베타** ✅ 구현 완료
- [x] `calc_correlation()` — 일봉 수익률 기반 상관계수 (공통 날짜 매칭)
- [x] `calc_beta()` — 시장 대비 민감도 (Cov/Var, 벤치마크: KODEX 200)
- [x] `get_stock_correlation` 도구 추가 (10번째 LangGraph 도구)
- [x] 프롬프트에 상관관계/베타 해석 기준 추가
- [x] 테스트 17개 (일간수익률 3 + 상관계수 3 + 베타 3 + 밸류에이션 6 + 도구 2)

**C-4. 재무제표 데이터** ✅ 구현 완료
- [x] DB 스키마: `dart_corp_codes` + `stock_financials` 2개 테이블 + CRUD 6함수
- [x] `src/data/dart_collector.py` — OpenDart 수집 모듈 (dart-fss, CFS→OFS fallback, CLI)
- [x] `get_financial_statements` 도구 추가 (12번째 LangGraph 도구)
- [x] `_enrich_with_structured_data()` 최근 분기 실적 요약 추가
- [x] 프롬프트 재무제표 키워드 + 해석 기준 추가
- [x] 테스트 23개 (test_dart_collector.py)
- [x] DART API 키 발급 + 실제 수집 테스트 성공 (7/10 종목, 3개는 2025 미공시)
- [x] deploy 연동: `collect_for_deploy.py`에 `collect_financial_summary()` 추가 (월요일만 실행)
- [x] tools.py deploy fallback: DB 없을 때 stock_data.json의 `financial_summary` 사용
- [x] GitHub Actions: `dart-fss` + `DART_API_KEY` secret 추가
- [x] 평가 데이터셋 재무제표 질문 10개 추가 (124 → 134개)
- [x] 전종목 백필 완료 (147,048건, DART corp_code 있는 3,342종목)
- [x] 매주 월요일 DART 최신 분기 자동 수집 (`daily_collect.sh` 내 `dart_collector --max 3500`)

**C-5. 포트폴리오 시뮬레이션** ✅ 구현 완료
- [x] `simulate_portfolio()` — 백테스트 (총수익률, 연환산, MDD, 샤프, 변동성)
- [x] `simulate_portfolio` 도구 추가 (11번째 LangGraph 도구)
- [x] 자연어 파싱 ("삼성전자 50%, SK하이닉스 50%"), 기간 선택 (6m~5y)
- [x] 테스트 10개 (시뮬레이션 8 + 도구 2)

**C-6. 평가 데이터셋 확장** ✅ 완료 (2026-04-10, 04-14 추가)
- [x] 75개 → 124개 (49개 추가: technical 18, correlation 12, portfolio 12, general 7)
- [x] 124개 → 134개 (재무제표 10개 추가: simple 6, compare 2, recommend 1, general 1)
- [x] 134개 → 146개 (D-1 지표 12개 추가: 스토캐스틱/일목균형표/CCI/ADX/OBV/ATR/예측)
- [x] 146개 → 154개 (가격 전망 모델 8개 추가)
- [x] 154개 → 162개 (예측/전망 ETF+주식 8개 추가, ground_truth 안정화)
- [x] 8개 질문 유형: simple, compare, recommend, risk, general, technical, correlation, portfolio

---

## 프로젝트 구조

```
ETF_RAG/
├── app.py                  # Streamlit 진입점 (HybridRetriever 사용)
├── config.py               # 설정/경로/상수 관리 (HYBRID_SEARCH, EMBEDDING_MODEL 등)
├── requirements.txt
├── packages.txt            # Streamlit Cloud 시스템 패키지 (fonts-nanum 한글 폰트)
├── .env.example
├── src/
│   ├── data/
│   │   ├── loader.py       # load_etf_data(), create_documents(include_pdfs), _filter_etfs()
│   │   ├── database/       # SQLite CRUD 패키지 (5 서브모듈)
│   │   │   ├── __init__.py     # 18개 공개 API re-export
│   │   │   ├── _schema.py      # DB_PATH, 스키마, get_connection(), init_db(), _migrate()
│   │   │   ├── _write.py       # upsert_daily_data(), upsert_stock_data()
│   │   │   ├── _read.py        # get_latest_date/data/stock_data(), get_historical_prices(), search_instruments()
│   │   │   ├── _dart.py        # DART corp_code 매핑 + 분기 재무 CRUD (6함수)
│   │   │   └── _maintenance.py # prune_old_data(), import_json_file(), get_db_stats()
│   │   ├── pdf_loader.py   # load_pdf_documents() — PDF 파싱 + 청킹 파이프라인
│   │   ├── realtime.py     # yfinance 장중 시세 조회 (15분 지연, 5분 캐시, KRX→yfinance 티커 변환)
│   │   ├── technical/      # 기술적 지표 패키지 (5 서브모듈)
│   │   │   ├── __init__.py     # 전체 공개 API re-export
│   │   │   ├── _data.py        # DB 연결 싱글턴, TTL 캐시, _get_closes(), _get_ohlcv()
│   │   │   ├── _indicators.py  # MA/EMA/RSI/MACD/볼린저/크로스 계산
│   │   │   ├── _advanced.py    # 스토캐스틱/일목균형표/CCI/ADX/OBV/ATR
│   │   │   ├── _portfolio.py   # 상관계수/베타/포트폴리오 시뮬레이션/벤치마크
│   │   │   └── _summary.py     # get_technical_summary() 통합 지표
│   │   ├── chart_generator/    # matplotlib 차트 패키지 (5 서브모듈)
│   │   │   ├── __init__.py     # 8개 generate_* 함수 re-export
│   │   │   ├── _style.py       # 한글 폰트, 컬러 팔레트, 공통 스타일
│   │   │   ├── _series.py      # 시계열 데이터 조회 + X축 라벨 헬퍼
│   │   │   ├── technical.py    # 기술적 분석/비교/장중 차트
│   │   │   ├── financial.py    # 재무제표/밸류에이션/포트폴리오 차트
│   │   │   └── sector.py       # 섹터 개요/상세 차트
│   │   ├── collector.py    # pykrx 기반 ETF 일배치 수집 (일괄 API + 개별 PDF + SQLite 듀얼라이트)
│   │   ├── stock_collector.py # pykrx 기반 주식 일배치 수집 (KOSPI+KOSDAQ, 시세+시총+펀더멘털)
│   │   ├── dart_collector.py  # OpenDart 분기 재무제표 수집 (dart-fss, CFS→OFS fallback, CLI)
│   │   ├── predictor.py    # 4축 가격 전망 모델 (기술적+펀더멘털+Ridge회귀+Prophet+EMA피처+Bootstrap CI+6m/1y)
│   │   ├── news.py         # Google News RSS + 감성 분석 (로컬 KR-FinBert-SC→GPT fallback, 요약은 GPT)
│   │   ├── sentiment.py    # 로컬 금융 감성 분류 (KR-FinBert-SC 선택적, transformers 미설치 시 None→GPT)
│   │   ├── etf_data.json   # 하드코딩 샘플 (8개 ETF, fallback용)
│   │   ├── etf_rag.db      # SQLite DB (WAL 모드, .gitignore)
│   │   ├── collected/      # 수집 결과 JSON (.gitignore, 로컬 전용)
│   │   ├── deploy/         # 배포용 데이터 (Git 추적, Streamlit Cloud용)
│   │   └── pdfs/           # ETF 투자설명서 PDF (파일 추가 시 자동 인식)
│   ├── rag/
│   │   ├── vectorstore.py  # create_vectorstore() — FAISS/Pinecone 듀얼 백엔드 (MD5 해시 캐시, 자동 fallback)
│   │   ├── utils.py        # 공유 유틸리티 (compute_docs_hash — FAISS/BM25 캐시 무효화용)
│   │   └── retriever.py    # HybridRetriever (FAISS+Kiwi BM25+RRF+Cohere Rerank+MMR, BM25 pickle 캐시), retrieve_relevant_docs()
│   ├── llm/
│   │   ├── agent.py        # LangGraph 에이전트 (라우팅 + 도구 + 재검색 + CoV 검증 + Structured Output + force_answer + 병렬 도구 호출)
│   │   ├── tools/          # Function Calling 도구 패키지 (7 서브모듈)
│   │   │   ├── __init__.py     # 공개 API re-export + __getattr__/__setattr__ 위임
│   │   │   ├── _state.py       # 모듈 레벨 상태 (retriever, 데이터 인덱스, 역인덱스)
│   │   │   ├── _helpers.py     # 종목 검색, 필드 추출, enrichment 헬퍼
│   │   │   ├── _search.py      # search_etf/stock, compare_etfs/stocks, get_etf/stock_list
│   │   │   ├── _analysis.py    # get_realtime_price, analyze_sector, get_technical_indicators
│   │   │   ├── _quantitative.py # get_stock_correlation, simulate_portfolio, get_financial_statements
│   │   │   └── _forecast.py    # predict_price_outlook, get_stock_news
│   │   ├── client.py       # get_api_key(), create_client(), call_llm_streaming()
│   │   ├── prompts.py      # build_system_prompt()
│   │   └── classifier.py   # classify_question_type() (LLM 분류 fallback)
│   ├── ui/
│   │   ├── sidebar.py      # render_sidebar()
│   │   ├── chat.py         # process_question() (structured_data 이벤트 처리, 후속질문 on_click 콜백)
│   │   ├── charts.py       # 구조화 데이터 렌더링 (비교 테이블 + 시계열 차트 + 기술적 분석 차트)
│   │   ├── tabs.py         # 탭별 전용 UI (기술적 분석/재무제표/비교 분석/가격 전망/섹터 분석, text_input 부분매칭 자동완성)
│   │   ├── styles.py       # 커스텀 CSS (반응형, 테이블 스타일, 모바일 대응: 768px 태블릿 + 480px 소형 폰)
│   │   └── components.py   # render_example_questions(동적+기본), generate_dynamic_examples(급등/급락/거래대금), render_feedback_buttons(부정사유 수집)
├── eval/
│   ├── eval_dataset.json          # RAGAS 평가 데이터셋 (192개 질문, 11개 유형 — forecast/news/sector 포함)
│   ├── run_eval.py                # 평가 실행 스크립트 (--no-llm / full RAGAS)
│   └── results/                   # 평가 결과 JSON (eval_YYYYMMDD_HHMMSS.json)
│   └── utils/
│       ├── formatters.py   # 공통 포맷터 (format_market_cap, format_trade_value, format_number)
│       └── logging.py      # log_interaction(), log_feedback()
├── .gitignore              # Python/SQLite/IDE/OS 파일 제외 (.env, *.db, collected/, logs/ 등)
├── tests/                  # pytest 873개 (+ 프론트 Vitest 17개)
├── .github/
│   └── workflows/
│       ├── daily-collect.yml          # GitHub Actions 자동 수집 (18:30 KST, deploy/ JSON + Release DB 갱신 + 실패 시 Issue)
│       ├── ci.yml                     # CI 파이프라인 (PR/push 시 pytest + coverage 자동 실행)
│       └── watchdog-collect.yml       # 수집 검증 Watchdog (20:30 KST, 미실행 시 재트리거 + Issue 알림)
├── scripts/
│   ├── daily_collect.sh               # 일배치 수집 (ETF+주식+월요일DART+검증/복구, 로컬 Mac용)
│   ├── collect_for_deploy.py          # GitHub Actions용 경량 수집 (deploy/ JSON 전용)
│   ├── backfill_historical.py         # 12년 과거 데이터 백필 (ETF+주식 전종목, --resume 지원)
│   ├── backfill_financials_runner.py  # DART 재무제표 전종목 백필 (39,000건/일, NO_DATA 구분, resume)
│   ├── verify_and_recover.py          # 수집 검증 + 누락 자동 보충 (최근 5영업일)
│   ├── backfill_financials.sh         # DART 백필 셸 스크립트 (launchd용)
│   ├── backfill_yfinance.py           # yfinance KRX 슬라이딩 윈도우 밖 백필 (2014-01-01~04-17)
│   ├── migrate_json_to_db.py          # JSON → SQLite 일회성 마이그레이션
│   ├── com.etfrag.daily-collect.plist  # macOS launchd 스케줄 (18:30)
│   └── README_cron.md                 # 자동화 설정 안내
├── scripts/                           # 프로젝트 루트 스크립트
│   ├── collect_full.py                # GitHub Actions용 통합 수집 (deploy JSON + SQLite DB)
│   └── upload_db_to_release.sh        # 로컬 DB → GitHub Release asset 업로드
└── docs/
```

---

## 부트캠프 기록 (아카이브)

<details>
<summary>1~3주차 과제 이력 (클릭하여 펼치기)</summary>

### 1주차: 고객 요구사항 분석 (완료)
- RFP 분석 → 고객 니즈 도출
- 시스템 아키텍처 설계
- 멀티 에이전트 구조 기획

### 2주차: 프로토타입 개발 (완료)
- 기술 스택: GPT-4o + FAISS + LangChain + Streamlit
- 세션 대화, 스트리밍 응답, 출처 표시, 피드백 수집

### 3주차: 고도화 (완료)
- 프롬프트 엔지니어링 (역할지정/CoT/Few-shot)
- 질문 유형 자동 분류 (5가지)
- 시나리오 테스트 17건, 100% 성공
- 모니터링/로깅, UX 개선

### 기술 이슈
- Chroma SQLite 버전 문제 → FAISS로 변경 → Phase 2에서 Pinecone으로 최종 전환

</details>

---

## 개발 규칙

- 각 Phase 완료 시 반드시 자기 검증 질문에 답하고 결과를 기록
- 새 기능은 반드시 테스트 코드와 함께 작성
- RAG 관련 변경은 반드시 정량 평가(RAGAS) 전후 비교 기록
- 커밋은 Phase 단위가 아니라 기능 단위로 잘게 나누기
- 법적 이슈: 네이버 크롤링 금지 (ToS 위반), KRX 실시간 시세 재배포 시 라이선스 필요

---

## 운영 회복력 (Operational Resilience)

무료 호스팅 서비스들은 유휴 시 자동 정지되므로 다음 메커니즘으로 가동을 유지한다.

| 서비스 | 정지 정책 | 방어 메커니즘 |
|--------|----------|--------------|
| Streamlit Cloud | 7일 무활동 → 비활성화 | `keep-alive.yml` 매일 09:00 KST ping |
| Supabase (free) | 7일 무활동 → 일시정지 (90일까지 보존, 그 후 삭제) | `keep-alive.yml` REST GET ping (SUPABASE_URL/KEY secret 등록 시) |
| GitHub Actions | 60일 push 없음 → schedule cron 비활성화 | `daily-collect.yml`이 매일 push하므로 자동 유지 |
| Pinecone (선택) | 무료 인덱스 무활동 → 삭제 | FAISS fallback 코드 경로로 자동 복구 |

**pykrx 회복 패턴 (2026-06-01 학습):**
- pykrx 내부 DataFrame에 KRX ticker 중복이 발생하면 `get_etf_ticker_name(t)`이 string 대신 pandas Series 반환 → SQLite 바인딩 실패
- 모든 종목명 조회는 `_safe_get_etf_name` / `_safe_get_ticker_name`을 거치고, 내부의 `_coerce_name()`이 Series면 `iloc[0]`로 첫 값만 추출
- 새 pykrx 호출 추가 시 raw 함수 직접 호출 금지 — 반드시 safe 래퍼 경유

---

## 외부 공개 자료

- **Tistory 블로그 앞 시리즈 8편** (#8 게시 2026-05-07, https://m2222n.tistory.com/39 ~ /46): `Project/투자 AI 챗봇` 카테고리. Phase 0~E 개발 기록.
- **뒷이야기 시리즈 '[AI 투자 어시스턴트 챗봇 그 후 #1~#4]' 4편 게시 완료** (2026-12-07, https://m2222n.tistory.com/58 ~ /61): #1 FastAPI+Next.js 전환·SSE / #2 만들고 켜지 않은 기능들 / #3 운영하며 터진 것들 / #4 앱 접은 이야기·비용·PWA 설치. 구글·네이버 색인 요청 완료. 앞 #8에 새 시리즈 링크 연결됨.

---

_Last Updated: 2026-10-08 후반 (**🔴 수집 3중 문제 발견·해결 + Actions 자동 백필 신설 + 로컬 launchd 해제**). 비번 만료 복구 중 Release DB를 직접 열어보니 문제가 세 겹. **① 로컬 launchd가 9/29부터 매일 실패** — 로그는 "KRX 로그인 성공" 직후 JSONDecodeError. 원인 **pykrx 1.2.9(9/19)가 Python≥3.10 필수인데 로컬 venv 둘 다 3.9.2 → 1.0.51 고착**, KRX API 변경 못 따라감(raw 응답 `400 LOGOUT`). Actions는 매 실행 최신 설치라 무사. 알림이 macOS 팝업뿐이라 9일간 몰랐음(6월에도 같은 패턴). **→ 사용자 승인으로 launchd 해제**(plist·daily_collect.sh는 수동용 보존, README_cron.md 전면 개정). 근거: 감시 안 되는 두 번째 수집 경로보다 **Actions 단일 파이프라인**이 완성된 프로젝트에 맞음. **② Release DB 거래일 구멍 3일**(10/1·10/6·10/7 — Actions는 당일만 수집, 과거 누락 보충 단계 없음) → Python 3.11 임시 venv(pykrx 1.2.9)로 `ETF_DATA_DIR` 지정해 `verify_and_recover` 백필 → zstd → Release 업로드 → **재다운로드 바이트 동일 확인**. 첫 시도는 py3.9 venv라 5초 만에 "공휴일 6일 ✅"로 끝나 속을 뻔(실패를 휴일로 오판). **③ 휴장일 유령 행 6일분**(5/1·5/5·5/25·9/24·9/25·10/5) — **KRX는 휴장일을 지정일로 조회하면 종가 전부 0 프레임을 반환**하고 백필 경로엔 가드가 없어 그대로 저장(일일 경로는 `(종가>0).any()`로 걸러짐). 5월분은 6월 백필 때부터 있었음. 전수 검사(`HAVING SUM(close=0)=COUNT(*)`) 후 3테이블에서 삭제·VACUUM·quick_check ok. 10/5는 개천절 대체공휴일이라 0행이 정상. **④ 코드**: `backfill_historical` 휴장 가드 `_is_holiday_frame` + **반환 규약 >0저장/0휴장/None실패**(예전엔 실패도 0) / `verify_and_recover` 유령 감지→`purge_date`→재분류, None=실패(≠휴장), 자격증명 있는데 로그인 실패면 exit 1, KST, osascript 가드 / **`daily-collect.yml`에 Backfill 스텝**(Collect→Backfill→Upload, `--days 10`, 2회 재시도, 실패 시 Issue) / 테스트 +10 → **922 passed**, YAML·pyflakes OK. **⑤ 교훈**: "로그인 성공"≠수집 성공 / 외부 API의 "없음"은 빈 응답이 아닐 수 있다 / 복구 스크립트가 빨리 ✅면 의심 / 환경 드리프트는 양방향(9월=최신이 깨뜨림, 10월=구버전 고착이 깨뜨림, 근본은 로컬 3.9 vs CI 3.11). 백필 날은 KONEX 포함 2873 vs 일일 2766 — 12년 백필과 동일 구성, 기존 불일치. **PR #141 머지 → CI test fail 8건 뒤늦게 확인**(`gh pr merge`는 체크로 안 막힘·watch 출력 미확인 실수): `backfill_historical`의 모듈 레벨 `FileHandler(logs/backfill.log)`가 gitignore된 `logs/` 없는 CI·Actions 러너에서 import 크래시 — **Actions Backfill 스텝도 첫 실행에서 죽었을 것**, 신규 테스트가 먼저 잡음 → `mkdir(exist_ok)` 선행 **PR #142**(CI green 확인 후 머지 `d00394f`). 규칙: 머지는 `test pass` 확인 후에만. **Issue 정리**: 과거 장애의 자동 Issue 12건(#32~#139) 전부 닫음(전수 검사로 데이터 완전성 확인). **메모리 정리**: 폐기 3건(pending_tasks_0417·todo_phase_e·schedule_2026) 삭제, cleanup_0608 색인 복구. 상세: CLAUDE.local.md·memory/project_ai_agent_backfill_phantom_20261008·scripts/README_cron.md)_

_2026-12-07 (**2달 공백 후 복귀 → 앱 스토어 배포 중단 확정 → 블로그 새 시리즈로 마무리**). **① 점검**: 백엔드/프론트/`/privacy` 200, 수집 최신 20261207, 6/9 이후 수집 성공 177·실패 18(전부 복구). 열린 이슈 #144~149는 다음 실행이 자동 복구한 건인데 닫는 주체가 없어 방치돼 있었음. **② PR #150**: `pip install --prefer-binary`(11/29 lxml 6.2.1이 sdist만 먼저 올라와 실패한 유형 방어, `==` 고정은 안 함 — pykrx는 KRX 변경을 따라가야 함) + 수집 알림 이슈 수명주기(열린 알림엔 댓글 누적, 수집 성공 시 `resolve-alerts`가 자동 종료). 922 passed. **③ 🛑 앱 배포 중단 확정**: 직무가 AI 개발자→**피지컬 AI 개발자**로 바뀐 것이 최대 이유 + 바이브 코딩 시대라 앱 출시의 차별성 낮음. keystore·Play·테스터 모집 재권유 금지. Capacitor 코드·`ANDROID_RELEASE.md`·`PLAY_LISTING.md`는 보존. **④ 비용 실측**: Railway 청구 $49.28(6~11월, 최근 월 약 $9.3, 96%가 메모리) + 진행분 $4.00 + OpenAI $11.55(3/1~12/7, 대부분 4월·6~7월 개발·평가, 8월 이후 거의 0) = **약 $64.83**, 유지비 월 약 $9~10. OpenAI 키는 2025-09에 만든 별도 로그인 계정의 조직(`taemin-…`)에 있음(본인 계정, 교체 불필요). 한도는 현 설정 유지(선불+자동충전 월 $20 → 최악 월 약 $30). **⑤ 리스크**: 채팅 API에 로그인·호출 제한 없음(위 상한이 유일한 방어), KRX 비번 ~2027-01-03 만료. **⑥ 저장소 공개 유지 결정.** **⑦ 블로그**: 기존 #1~#8은 #8에서 마무리했으므로 **제목 바꿔 새 시리즈 #1부터**(뒷이야기, 4편 구성안), 웹 클로드와 작성·AI 티 안 나게. 브리핑 `blog_briefing_part2_for_web_claude.md`(gitignore, 바탕화면 복사본 전달). 마지막 편에 PWA 홈 화면 설치 안내 포함. 상세: CLAUDE.local.md·memory/project_ai_agent_app_release_dropped_20261207)_

_2026-12-07 마감 (**블로그 '그 후' 4편 게시 완료 + README 현행화 → 프로젝트 운영 유지 단계로 전환**). **① 블로그**: 사용자가 웹 클로드와 작성, Claude Code는 편마다 초안을 코드·기록·Actions 로그에 대조해 사실 확인(#58~#61 게시, 색인 요청 완료). **② 사실 확인 중 새로 드러난 것**: (a) 스트리밍 "1~2초 내 첫 글자"는 작업 전 기대치였고 실측은 답변 글자 2.4~4.7초·끝 6~10초(먼저 뜨는 건 질문 유형/도구 상태 0.3~1.8초) (b) **CI `rag-eval` 게이트는 `OPENAI_API_KEY` 시크릿 미등록이라 계속 skipped** — 코드만 있고 돈 적 없음 (c) 수집 예약은 18:30 KST 그대로인데 GitHub 지연 중앙값이 7월 1.9h → 11월 8.1h(요즘 다음 날 03시쯤 실행) (d) 6/9 이후 수집 196회 = 성공 177·실패 18·취소 1, 감시(keep-alive) 9/30 이후 70회 전부 성공·백엔드 이슈 0건 (e) 7/10 DB stale의 기록상 원인("재부팅이 없어서")은 9월 기록("데이터 커밋이 매일 재빌드")과 서로 안 맞음 — 미해결, 확실한 건 "신선도 검사가 부팅 때만·3일 이상일 때만"뿐. **③ ⚠️ 예정된 일 2건**: KRX 비밀번호 만료 ~2027-01-03 / **OpenAI `gpt-4o`·`gpt-4o-mini` API 종료 2027-01-14(웹 검색 확인, 공식 페이지 재확인 필요)** — 모델명이 `src/llm/agent.py`·`src/data/news.py`에 하드코딩이라 그전에 교체·배포 안 하면 채팅 전체 중단. 대체 모델 미정. **④ README**: 운영 실제(15분 지연 시세·푸시 꺼짐·게이트 skip·비용 실측 월 $9~10·테스트 922+22·Phase G 중단·알려진 한계·블로그 링크)에 맞춰 현행화. **⑤ 사용자 방침: 모델 교체·서비스 종료·추가 개발 때 다시 연다.** 그전엔 먼저 제안하지 않음. 상세: CLAUDE.local.md "📝 2026-12-07 마감"·memory/project_ai_agent_blog_after_series_20261207)_

_2026-12-08 후속 (**README 표현 수정 #153 + GitHub 프로필 최신화**): README의 비교 대상을 "범용 AI 챗봇(ChatGPT·Claude·Gemini 등)"으로 바꾸고 RAGAS 범위 표기의 물결표 취소선 렌더링을 줄표로 수정. GitHub README는 새 탭 열기(`target`) 불가. 프로필 저장소(`/Users/m2222n/Work/Personal/m2222n`, PR #3~#9)에서 AI_agent 카드·회사 프로젝트 카드·상단 직무/소개/기술 배지를 최신화 — 이 프로젝트 기간 표기는 "2025.11 ~ 2026.12 (잠정 중단)". 상세: CLAUDE.local.md "📝 2026-12-07~08 후속"_

_2026-10-08 (**KRX 비번 만료 예측대로 재발 + 방향 최종 확정 = 앱 배포→블로그 9편→개인 포트폴리오 페이지**). 코드 변경 없음. **① 점검**: 백엔드/프론트/로그인 경로 200·200·401 — 9/30 복구 후 안정, 새 백엔드 감시(keep-alive) 매일 success. **데이터 수집은 10/5부터 3일 연속 실패** — 로그 "패스워드 변경 필요" = **7-06에 90일 연기한 KRX 비번이 예측(~10-04)대로 만료**. **이번엔 자동 알림이 작동**(Issue #135~#139 자동 생성 — 9월 백엔드 장애의 5일 무알림과 대조, 감시 체계가 실제로 잡음). 사용자 KRX 로그인 후 **또 "90일 후 변경" 선택** → `gh workflow run daily-collect.yml` 수동 재실행 → **20261008 커밋 성공(ETF 1172)**. **다음 재발 ~2027-01-03경** — 그땐 실제 변경+`gh secret set KRX_PW`(사용자 직접) 권장. **② 방향 재확인 → 진짜 동기 판명**: "바이브코딩으로 너도나도 앱 만드는데 그래도 배포+글?"에 이어 **"나중에 개인 포트폴리오 페이지에 넣고 싶다"**가 핵심. → **최종: 여유시간 나는 대로 앱 배포 → 블로그 9편 → 포트폴리오 페이지 수록(한 묶음)**. ⚠️**Claude 판단 정정**: 9/30 "커리어 기준 가치 0"은 이력서 한 줄 기준이었고, **포트폴리오 페이지의 시각적 증거(Play 배지+링크)**로는 가치 큼(보는 사람이 면접관만이 아님, "끝까지 만드는 사람" 신호). "너도나도 앱"은 포트폴리오에선 오히려 유리(남의 카드=스크린샷 1장, 이 카드=테스트 911·12년·운영 N개월·장애 2건 복구). **Railway $5 = 포트폴리오 유지비**로 재정의 — 끊으면 스토어 링크 죽은 앱+URL 404="예전엔 됐어요"(최악). 끊는 조건=포트폴리오에서 내릴 때, 스토어도 같이(방치 금지). 앱은 백엔드 없인 껍데기, 오프라인 재설계 불가(API키 유출·2GB). **③ Q&A**: OpenAI 유저 없으면 **$0.00**(수집 호출 0·FAISS 캐시·CI --no-llm) / Railway 기본+종량이나 **Hard limit $15** 상한, DB 상주 메모리가 대부분이라 유저 수 무관 / 유지비는 이미 바닥(sleep은 콜드스타트 첫인상 손해, 무료 PaaS는 1.8GB 불가, 내리면 404) → 현상 유지 / **한계=종가 기준(사용자 지적 정확)** — 분봉 없음·현재가만 15분 지연. 실시간화=한국IP 서버+분봉 DB 수십GB+**KRX 재배포 라이선스** → "개인 프로젝트의 합법·저비용 상한, 의도적 범위 설정"으로 서술, 차별점은 분석(12년·RAG·백테스트) / **수익화는 유저 수 문제**(하루 수백 명 전엔 $5 못 넘김) → AdMob 붙여두고 기대 안 하기. **사용자 "월간 1등 상금" 아이디어 반대**: 지출이지 수입 아님·사행성/유사투자자문·다중계정 어뷰징·유저 1명 → **상금 없는 월간 리더보드+뱃지**(PaperRound 재활용) 대안. **④ 포트폴리오용 동시 수집물**: Play 공식 배지·스크린샷·아키텍처 이미지·숫자 카드·📸1회성 장면(중요도 상승). 상세: CLAUDE.local.md·memory/project_ai_agent_release_decision_20260930·project_ai_agent_krx_pw_expiry)_

_2026-09-30 (**🔴 프로덕션 백엔드 5일 장애(09-26~30) 진단·복구 — 의존성 드리프트**). 사용자 "웹 로그인 안 됨" → 백엔드 `/health` **502 지속**(프론트는 200, 5분 폴링 무회복 = 콜드스타트 아님). **데이터 수집은 무관·정상**(9월 Daily Collect 29회 success·실패 0, 최신일 20260930 — 수집(Actions)과 서빙(Railway)은 별개 인프라). **① 장애 시작 특정**: Railway 로그인 없이 **Actions 로그의 백엔드 호출 결과를 날짜별 이분탐색**(9/25 `{"ok":true}` → 9/26 `curl (22) 502`) → 9/25 14:57 UTC 데이터 커밋이 유발한 재빌드부터. 코드 변경 0. **② 근본 원인(3중 확증)**: **SQLAlchemy 2.1.0(09-24 릴리스)부터 `postgresql://` 기본 드라이버가 psycopg2→psycopg(v3)** / requirements가 `sqlalchemy>=2.0,<3` 범위 핀이라 재빌드에서 유입 / `api/db.py:27` `create_engine`이 **모듈 레벨**이라 `import api.main` 자체가 `ModuleNotFoundError: psycopg` → uvicorn 포트 바인드 실패 → 502(lifespan try는 run_init만 감싸 무력). **로컬 재현 안 된 이유 = SQLite**: fresh venv로 import·서버기동·**911 테스트 전부 통과**했는데 프로덕션은 죽어 있었음 → "로컬 OK≠프로덕션 OK". 결정적 재현: `create_engine("postgresql://…")`는 DB 없이도 DBAPI eager import → fresh venv 즉시 실패·구 venv psycopg2 OK. PyPI JSON으로 장애 윈도우 릴리스 12개 추출해 후보 압축(샌드박스 Python SSL 실패→curl로 우회). **③ 수정(브랜치 `fix/sqlalchemy-2.1-psycopg-driver`)**: `sqlalchemy>=2.0,<2.1` 핀(사유 주석) / `tests/test_db_driver.py` driver=="psycopg2" 회귀 테스트(**핀 pass·2.1.1 fail 양방향 실증**) / `ETF_RAG/railway.json` 헬스체크(없어서 크래시 배포가 정상 배포를 밀어냈음) / **`keep-alive.yml`에 백엔드 `/health` 4회 검사 + 실패 시 Issue**(5일 무알림의 사각지대: daily-collect는 `|| echo`로 삼키고 watchdog은 수집만 봄) / daily-collect 백엔드 트리거 3건 `::warning::` 애노테이션. **④ 교훈**: 범위 핀은 데이터 커밋만으로 의존성이 바뀐다(`==` 전체 핀/lock 검토는 별건) / 프로덕션-로컬 드라이버 차이는 테스트가 못 잡음 → 프로덕션 URL 형태를 직접 검증하는 테스트 필요 / "수집 success≠서비스 정상" — 서빙 계층 감시 별도 필수. 상세: DEPLOY.md 트러블슈팅·memory/project_ai_agent_outage_20260926)_

_2026-08-21 세션후반 (**테스터 모집 채널 조사 — 아이폰 유저도 참여 가능한 경로 발견 + 지인 풀 정정**). 코드 변경 없음(조사·문서). PR **#124**(요건 조사·프로덕션 확정) → **#125**(채널 조사·지인풀 정정) 머지 완료, 둘 다 CI green. **① ⚠️두 건 정정**: (a) **"아이폰 유저라 품앗이 참여 불가"는 틀렸음** — **테스트잇 `test.it.kr`은 안드로이드 폰 없이도 "웹사이트 테스트"(PC에서 남의 사이트 검수·버그 리포팅)로 크레딧 획득 가능** → "갚을 기기가 없다"는 문제를 우회하는 실질적 자립 수단이 존재. 태민님 QA·버그찾기 강점과도 맞음. (b) **동원 가능 풀에 대학 동기·선후배와 친구 재우를 넣었던 것은 잘못된 가정** — 사용자 확인 결과 **둘 다 없음**. 남은 건 **회사(오리누) 동료 + 가족·친척**뿐이고 갤럭시로 한정하면 **12명은 사실상 불가능** → **전략 반전: 품앗이 커뮤니티가 주력, 지인은 보조**(당초 판단의 반대). **② 채널 우선순위**: ⭐1 **테스트잇 `test.it.kr`**(무료·가입 1,000P·웹사이트 테스트로 크레딧 → **아이폰 가능**. **반드시 "B 연속형"=14일 3회 인증으로 모집**, A 일반형은 요건 미충족. 플랫폼도 "중간 opt-out 리셋→2~3명 여유" 경고. **단 규모 작음**[앱 모집 4건 수준]이라 단독으론 12명 부족) / ⭐2 **네이버 카페 `cafe.naver.com/devsharing`**("안드로이드 비공개 테스터" 검색 — **어느 개발자는 반나절에 12명 전원 모집** 실증, 크레딧 강제가 아닌 부탁·품앗이 문화라 "제 앱은 못 깔아드리지만 웹/QA로 돕겠습니다" 제안이 통할지 문의 가치) / 3 카톡 오픈채팅("구글 플레이 테스터"·"테스터 품앗이")·`테스터 품앗이` 앱(남의 앱 테스트하면 내 글이 "맞품앗이"로 최상단)·LaunchPad(apptesters.cc, 무료·SDK 자동추적이나 **"No apps registered yet" 초기단계**로 실효성 낮음) / 4 해외 Reddit `r/AndroidClosedTesting`(전용 서브레딧·상호교환)·`r/androiddev`·Discord(영어·품질 편차) / **❌ 크몽·Fiverr·Upwork 저가 대행**(에뮬·봇 계정 위험 → 계정 영구정지). **③ ⚠️실전 함정 추가(실사례)**: 어느 팀은 **"테스터 이메일 등록만 하면 된다"고 착각**했다가 "**다운로드 수가 없으면 프로덕션 출시 권한 신청이 거절될 수 있다**"를 뒤늦게 알고 **전원에게 다시 연락해 설치를 부탁**해야 했음(velog @bcgo99) → **등록 → 옵트인 → 설치 → 매일 사용**까지가 한 세트. 지인 부탁이 심리적으로 부끄럽다는 후기가 공통적 → 품앗이 커뮤니티는 서로 같은 처지라 이 부담이 없는 게 실질 장점. **④ 다음주 실행안**: **①테스트잇 가입 → 웹사이트 테스트로 크레딧이 실제로 모이는지 검증**(이 계획 전체의 전제이고 아직 문서로만 확인한 상태라 **여기부터 실증 필요**) → ②네이버 카페 가입·분위기 파악·아이폰 참여 가능 여부 문의 → ③병행으로 keystore→서명AAB→Play $25→**비공개 테스트 트랙 업로드**(=12명 카운터 시작) → ④카페+테스트잇+회사동료/가족 합쳐 **15~16명**(단일 채널 의존 금지, 1명 이탈이면 리셋). 상세: CLAUDE.local.md "📍 모집 채널 조사"·`frontend/ANDROID_RELEASE.md` 10단계)_

_2026-08-21 (**테스터 12명/14일 요건 조사 → 프로덕션 정식 출시로 확정**). 코드 변경 없음(조사·의사결정). **① PR #123 머지 완료**(`3083cb2`, CI green test 2m38s·rag-eval pass, 브랜치 삭제, **origin/main 시크릿 0 실측**: 템플릿만 추적·비번 필드 빈 값). **② 테스터 요건은 2층 구조**(공식문서+실무자료 확인): 형식요건은 "12명 14일 연속 옵트인"뿐이나, 14일 후 **프로덕션 접근 신청서**에서 "테스터가 모든 기능을 썼는지"를 묻고 **심사자가 Play Console 실제 지표와 대조** → **설치만으론 반려**(최다 반려사유 = insufficient testing engagement, "옵트인 12명 + 세션 0"은 확정 반려). **안전기준 = 14일간 매일 앱 열기**. 리셋 함정: **앱 삭제 시 옵트인 카운트 감소 → 14일 시계 리셋**(가장 치명적), 12명이 **같은 14일 창에 겹쳐야**(누적 12명 ❌, 7일차에 1명 이탈하면 리셋) → **15~16명 여유 확보가 정석**. 부탁 문구: "깔아만 놔줘" ❌ → **"2주간 하루 한 번 열고 절대 지우지 마"** ⭕(주식 앱이라 "관심종목 등록해두고 장 열릴 때 확인"으로 자연스럽게 포장됨). **③ 유료 대행 업체 = 쓰지 않기로**: 시장 존재($15~30, 수시간 내 12명)하나 Google이 2026년 집중 단속(Play Services 하드웨어 검사로 에뮬 플래그 — x86의 ARM 위장·배터리 무감소·가속도계 부재) → 걸리면 **프로덕션 거부 + 개발자 계정 영구 정지**. 업체의 에뮬 사용 여부는 발주자가 확인 불가인데 대가는 발주자가 치름 = **$20 아끼려 계정을 거는 거래**. 게다가 대행 테스터는 앱에 관심 없어 engagement 부족으로 반려되는 최악 조합이 흔함. **④ 품앗이(상호 테스트)는 정책상 문제없으나 태민님은 참여 불가**: 네이버 카페·오픈카톡·Reddit `r/androiddev` 등에 존재하고 실제 사람+실제 기기라 단속 대상이 아님(상대도 자기 앱을 통과시켜야 해서 성실 — engagement에 오히려 강함). 그런데 **아이폰 유저라 남의 안드로이드 앱을 설치할 기기가 없어 갚을 수 없음**(에뮬레이터는 카운트 불가) → 받는 쪽만 하면 커뮤니티가 걸러내고 결국 유료 대행과 같은 위치로 회귀. **→ 유일한 정직한 경로 = 갤럭시 쓰는 지인 12명**(한국 갤럭시 점유율 60~70%라 지인 20명 중 12~14명 가능성. 회사 오리누 동료·가족·대학 동기·친구 재우[앱화는 하차했으나 테스터로는 가능]). **⑤ ⚠️ 직전 세션 판단 2건 정정**: (a) 8-20에 내부테스트 vs 프로덕션 차이를 **"검색 노출 하나만 없다"고 정리한 것은 안이했음** — 사용자 지적대로 **"Google Play 출시"라고 쓸 수 있느냐**의 급 차이이고, 내부테스트로 끝내면 면접에서 "왜 정식 출시는 안 하셨어요?"를 유발(답이 기술 이유가 아니라 인맥 이유라 궁색). (b) 8-20에 **"14일 대기"와 "다른 프로젝트 개발"을 대립시킨 것도 틀림** — 14일은 대기 시간이고 매일 앱을 여는 건 지인들이 하므로 **충돌하지 않음**. **⑥ ✅ 결정: 프로덕션 정식 출시 완주**(사용자: "포트폴리오는 급하지 않지만 이거 자체를 제대로 끝내버리고 싶다"). **핵심 통찰: 다음주 할 작업은 어느 쪽을 택하든 동일** — keystore → 서명 AAB → Play $25 → 업로드까지 같고, 업로드를 **비공개 테스트(closed testing) 트랙**으로 하면 그 시점부터 12명 카운터가 돌기 시작 → **지금 결정할 필요 없이 업로드까지 밀어붙이면 됨**. 병행: 갤럭시 지인 명단 세어보기(15~16명 목표). 정말 안 되면 그때 내부 테스트로 선회(손실 0, **$25는 평생 1회·유효기간 없어 나중 승격도 가능**). 상세: CLAUDE.local.md "🔑 테스터 12명/14일 요건"·memory/project_ai_agent_ios_app)_

_2026-08-20 (**릴리스 서명 배선 + AAB 파이프라인 검증 / 마무리 방향 확정**). 17일 공백 후 복귀 — 그사이 커밋 17개는 **전부 자동 데이터 수집**(신규 개발 0). **복귀 점검 all green**: 라이브 백엔드·프론트·`/privacy` 200, 데이터 최신일 **20260819**(ETF 769·주식 1843), GitHub Actions 자동수집 **5/5 success** → **17일 무개입으로 운영 유지 실증**(포트폴리오상 "만들었다"보다 "운영했다"의 근거). **① ⚠️ 보안 이슈 1건 실제 발견·수정**: Capacitor 안드로이드 템플릿의 `.gitignore`가 `#*.jks`/`#*.keystore`를 **주석 처리**한 상태이고 `key.properties`는 항목 자체가 없어서, 그대로 서명 배선했으면 **릴리스 서명 비밀번호가 공개 리포에 커밋**될 수 있었음(유출 시 제3자가 이 앱으로 위장한 앱에 서명 가능). 주석 해제 + `key.properties` 추가 후 **더미 파일로 `git check-ignore` 실측 검증**(가정 아님), 커밋 직전 스테이징 grep으로 혼입 0 재확인. **② 조건부 서명 배선**(`android/app/build.gradle`): `key.properties`가 있으면 릴리스 서명, **없으면 미서명 빌드로 폴백** — 무조건 서명하면 keystore 없는 로컬/CI 빌드가 전부 깨지므로. `key.properties.example` 템플릿 신설(`storeFile`은 절대경로 — gradle은 `~` 미확장). **③ AAB 드라이런 성공**: `build:static`→`cap sync android`→`./gradlew bundleRelease` **BUILD SUCCESSFUL(57s)**, **3.6MB**, appId `ai.jusunsaeng.app`·앱명 `주선생`·`/privacy` 포함 확인 → **keystore만 꽂으면 서명 AAB 한 방**. ⚠️**AAB에 서명 블록 없는 건 정상**(`META-INF/*.RSA` 부재를 서명실패로 의심했으나, AAB는 APK와 서명구조가 다르고 keystore 없으니 `signReleaseBundle`이 no-op — 즉 **디버그 키로 몰래 서명되지 않았다는 뜻**이라 의도된 동작. 디버그 서명 AAB는 Play가 거부. `base/root/META-INF/*.version`은 라이브러리 버전파일로 서명과 무관, 오독 금지). **④ 아이콘 1024 생성**(512 업스케일 상태 해소). **⑤ 회귀 all green**: 백엔드 **911 passed**·프론트 **22 passed**·tsc 0·`out/privacy.html` + 라이브 백엔드 URL 주입 확인. **⑥ 마무리 방향 확정(재논의 방지)**: **배포+블로그 9편으로 프로젝트 마무리 = 찬성**(Phase 0~F 완료·운영 실증으로 완결 조건 충족, 남은 기능 후보는 이력 한 줄이 새로 안 생김. **단 테스터 12명 14일이 진짜 관문** — 못 모을 것 같으면 내부테스트까지만 하고 블로그를 "제출까지의 전 과정"으로 쓰는 것도 완결로 충분, 흐지부지가 최악). **GitHub private 전환 = 반대**(포트폴리오는 남이 봐야 가치 있고 블로그 8편이 코드를 가리킴 / 시크릿은 이미 Railway에만 있고 유일 구멍이던 keystore를 이번에 막음). **배포 전 리팩터링 = 불필요**(7-10 #110에서 이미 한 라운드, 이후 신규 코드 없음, 출시 직전 리팩터링은 리스크만 — "빌드되는 상태를 건드리지 않는다"). 다음(다음주): 브랜치 푸시·머지 → **keystore 생성(사용자 직접, 📸 1회성 터미널 캡처 먼저)** → 스크린샷 → Play $25 → 테스터 12명 14일 → AAB 제출 → 블로그 9편. 상세: CLAUDE.local.md·`frontend/ANDROID_RELEASE.md`·memory/project_ai_agent_ios_app)_

_2026-08-01 (**안드로이드 에뮬 실행 성공 + CORS 실버그 + main 머지 + 콜드스타트 UX**). **① 🎉 앱이 실기기(에뮬)에서 완전 작동 실증**(7-31 16:36~17:36): Android Studio + Pixel 8/API 34 x86_64 에뮬 → ▶Run → debug APK 5.0MB → **에뮬 앱에서 "삼성전자 기술적 분석" RAG 정상 답변**(MA/RSI 33.6/MACD/볼린저). Intel 맥에서 Capacitor 안드로이드 빌드 가능 확인(iOS는 CPU 제약으로 여전히 불가). 환경 함정: AS 기본 JVM 25가 Gradle 8.14.3과 비호환→**"Use JVM 21" 원클릭**, Device Manager는 상단 드롭다운에 없음→**Double Shift 검색**, AS 업그레이드 권유는 전부 무시("빌드되는 상태 건드리지 않는다"). **② CORS 실버그 — 기존 문서 가정이 틀렸음**: 앱에서 "연결 오류" → 에뮬 네트워크/Chrome은 정상 → **`adb logcat`이 결정적 증거**로 `origin 'https://localhost' blocked by CORS`. **Android 14 최신 WebView origin은 `https://localhost`(s 붙음)** 인데 코드는 `http://localhost`만 허용했던 것 → regex `^(capacitor://localhost|https?://localhost)$`로 확장. **교훈: WebView origin 같은 런타임 값은 훈련지식/기존 메모리가 아니라 logcat 실측이 진실**(이번은 에이전트 오판이 아닌 진짜 버그·로그로 확증). 배포는 main에 Capacitor CORS 코드 자체가 없어 cherry-pick 충돌→abort→**main에 직접 이식**(`cdc36a5`), 반영에 약 5분. **③ feat/ios-capacitor→main 머지 완료**(`ca45449`): `/privacy`가 브랜치에만 있어 **라이브 404**였고 Play 제출 필수 URL이라 머지가 선행조건. 충돌 2건 해소(위 CORS 이중커밋이 원인) — 미사용 상수 제거·테스트 합집합. ⚠️`git merge-tree` 출력 오독으로 "충돌 없음" 오판(실제 `git merge`가 진실). **백엔드 911 passed**(895→911)·프론트 tsc0/Vitest17·build:static **16라우트**·`cap sync android`로 앱 번들 반영. **`/privacy` 404→200 라이브 확인 → ✅Play용 개인정보처리방침 URL 확보**. 이후 작업은 main에서. **④ 콜드스타트 UX 개선**(브랜치 `fix/coldstart-ux` `b10ab89`, **미배포**): Railway 유휴 재시작 중 502를 즉시 "연결 오류"로 끝내던 것을 **4초×5회 자동 재시도 + "서버를 깨우고 있어요" 진행표시**로(에러 아님). 토큰 수신 후엔 재시도 금지(중복방지)·abort 연동·문구 "백엔드"→"서버". **검증 2층**: mock 4개 + **실제 HTTP 1개**(가짜 백엔드 502·502·200에 진짜 접속) → 프론트 **22 passed**. **⑤ 📸 블로그 9편 스크린샷 체크리스트 신설**(포스팅 완료까지 유지): 1회성 최우선 = Play $25결제·keystore 터미널·테스터12명 카운터·AAB제출·스토어 등록페이지. **⑥ 다음 ToDo**: keystore 생성(사용자 직접 — 비번 로그 노출 방지·분실 시 업데이트 영구불가) → 서명배선/AAB → coldstart 배포 → Play $25 → 테스터 12명 14일. 상세: CLAUDE.local.md·memory/project_ai_agent_ios_app·project_ai_agent_blog9_screenshots)_

_2026-07-31 (재우 하차→정태민 단독, **안드로이드 앱 1개 Google Play 출시로 결정**(선택지 A). **Android 번들ID `ai.jusunsaeng.app` 통일 완료**(파일4곳+자바 패키지 디렉토리 이동, iOS와 통일). **출시 체크리스트 `frontend/ANDROID_RELEASE.md` 신설**(11단계, keystore 백업 강조). **보안점검 all green(실증)**: 앱 정적번들에 백엔드 시크릿 전무·클라 노출은 NEXT_PUBLIC_API_BASE뿐 / 실제.env 미추적 / 비번 bcrypt / 프로덕션 JWT_SECRET은 dev기본값 아님(위조토큰 라이브 401 실증) / cron X-Cron-Token 보호 → **스토어 출시 보안 문제없음**, 주의는 keystore 백업뿐. 유지비 월 $5~15(사용자 적을 때, Railway 상주+OpenAI 종량, 나머지 무료). Play $25 평생1회. **개인정보 동의 절차 구현 완료(세션후반)**: 개인정보처리방침 페이지 `/privacy`(정적 16라우트) + 회원가입 동의 체크박스(미동의 3중 차단). 성별=필수 유지·추가 수집 안 함(최소수집). 로그인 선택제 유지. build/tsc/렌더 검증. 상세: CLAUDE.local.md·ANDROID_RELEASE.md)_

_2026-07-27 (앱 배포 방향 재정립 + Tahoe 업글 후 재검증. **iOS 빌드 불가 확정(정정)**: macOS 14→26.5.2 Tahoe 업글했으나 최신 Xcode 26.6은 **Apple Silicon 전용**(App Store "M1 이상 필요" 실물확인) → Intel 2019 맥은 CPU 때문에 설치 불가. 관문은 macOS버전 아닌 CPU였음(앞선 "Tahoe면 iOS 열림" 오류). iOS는 지인M1맥/클라우드맥/CI/새맥 필요. **번들ID `ai.jusunsaeng.app` 확정**(iOS 3곳 반영·잔여없음, Android는 8월 통일). **방향: PWA로 아이폰 사용($0) + 갤럭시 배포 예상 8월**(둘 다 아이폰이라 안드 먼저면 본인들 못 써보는 딜레마 인지). **서비스 재검증 all green**: 라이브 백/프론트 200, 챗봇 RAG(/chat 필드=`question`) 정확답변, 데이터 기준일 07-23·ETF749/주식1841, 자동수집 매일success(7/18~23), 방문자 누적256, 로컬 188 passed(Tahoe OK). ⚠️KRX 비번만료 ~10월초 예정. 상세: CLAUDE.local.md·memory/project_ai_agent_ios_app)_

_2026-07-15 (모바일 앱화 — Capacitor v8로 iOS+Android 래핑, 브랜치 feat/ios-capacitor 미머지. output:"export" 정적번들 기기내장·server.url無로 Apple 4.2 회피·웹/앱 한 코드베이스(BUILD_TARGET)·SPM(CocoaPods불필요)·manifest force-static·OfflineBanner/NativeAppInit·CORS는 iOS capacitor://localhost+Android http://localhost 둘 다 regex. 앱명 "주선생". build 양쪽+백56/프17 green. 상세: CLAUDE.local.md·frontend/IOS_APP.md·memory/project_ai_agent_ios_app)_
_2026-07-10 세션후반3 (PR #114~116 — 가입자통계 /admin/stats[라이브 가입자 1명·방문242] + 성별 필수수집(Alembic 첫 실전 DDL: gender 라이브 컬럼추가 성공) + 비밀번호 재설정(JWT토큰+Resend메일). Resend 무료는 가입계정 본인만 발송(타 수신자 403)→도메인 인증해야 전체발송, 지금은 UI만 "준비중" 안내로 되돌리고 코드 보존. 도메인 없어도 가입·전기능 정상. 895→907. 상세: CLAUDE.local.md·memory)_
_2026-07-10 (운영장애 2건 복구 + 인프라 강화: ①KRX 비번만료로 자동수집 멈춤→90일연기·수동재실행 복구(~10월 재발예정) ②프로덕션 DB stale 근본해결 — ensure_db가 부팅시에만 도는데 keep-alive로 재부팅 안 돼 볼륨DB 굳음 → refresh-db cron 엔드포인트 #107(재부팅없이 DB교체+메모리리셋) ③cron 3종 secret 등록(CRON_TOKEN 원래 미설정이라 알림/스냅샷도 skip됐던 것 해결) ④Alembic 마이그레이션 도입 #109(수동ALTER 대체, 라이브DB는 stamp head 무DDL, 테스트는 create_all, CI drift게이트) ⑤가상투자 진입일 tz 실버그 수정+news 통합테스트 ⑥**리팩터링 #110**(프론트 실버그3[관심종목 소실·데이터탭 race·시세포맷] + 백엔드 미사용청소·cron Depends통합·conftest 공통화·tabs 헬퍼·paper N+1제거, 동작보존·순 -81줄). PDF 실투입·Text-to-SQL은 검토 후 제외/보류. 백엔드 873→895)_
_2026-06-29 (PR #102 — 임베딩 비교 정식화: BGE-M3 vs OpenAI 실측. full 파이프라인 천장이라 현행 small 유지, dense는 large 압도. + RAG 검색 품질 CI 게이트(run_eval --min-hit-rate + ci.yml rag-eval, OPENAI_API_KEY secret 있을때만). 백엔드 873)_
_2026-06-26 세션후반2 (PR #100·#101 — 가상투자 보유종목 클릭→주문·채팅 관심종목 종목명 #100 / 나이대(선택, 분류정보·식별X) 수집 + ID·비번찾기 안내(이메일=ID, 비번 재설정 메일은 인프라 보류) #101. 백엔드 873+프론트17. 상세: CLAUDE.local.md "세션 후반2")_
_2026-06-26 세션후반 (PR #93~#100 — KIS 해외IP 403→백오프·yfinance 유지 / 가상투자 보유기간·CSV·보유클릭주문·비중파이·거래통계·배당 / UX 공통 Feedback / Vitest 도입+다크모드 롤백 / 데이터 수집 누락 2건 해결: 프로덕션 DB stale #98 + verify ETF/주식 분리 #99. 869+17)_
_2026-06-26 (ToDo 1~10 일괄 완료 PR #88~#92 — env진단스크립트·KOSDAQ백필(KRX로그인누락이 원인)·관심종목⭐확대·가상투자 고도화(비중파이/거래통계/배당정산)·RAGAS재측정(F0.988·AR0.711 측정한계)·코드점검(실버그2건). 전체 851)_

> ✅ **CI 액션 Node 24 대응 완료** (2026-06-08): `checkout@v4→v6`, `setup-python@v5→v6` (ci.yml + daily-collect.yml 4곳). CI green 확인. 2026-06-16 Node 24 강제 전환 대비.

> 🔬 **임베딩 A/B 실험 (small 유지 결정, 2026-06-08)**: `eval/exp_embedding_ab.py` — `text-embedding-3-small`(현행) vs `-3-large` 격리 비교. **full 파이프라인은 둘 다 100%**(직접매칭+BM25+Rerank가 천장), 순수 dense-only로 격리하면 large가 Hit@1 0.45→0.79(+0.33)·MRR 0.47→0.80로 압도하나 인덱싱 5.6배 느림(19s→106s)·비용 2배. **결론: small 유지** — 하이브리드 검색 덕에 실서비스 체감 개선 0. PDF 투자설명서 등 비정형 문서 확대로 dense 의존도가 커지면 large 재검토.

> 🚀 **Phase F 착수 — F-1 백엔드 골격 (2026-06-08)**: `api/` 패키지 (FastAPI). `/health`·`/chat`·`/stream`(SSE)으로 기존 agent를 Streamlit 없이 노출. 동기 `run_agent`/`stream_agent`는 threadpool 경유, init은 `app.py:init_all()`을 데코레이터 없이 복제(`api/deps.py`). 테스트 **655개**(+6). 단일 워커 전용. Streamlit 앱과 병행. 상세: CLAUDE.local.md.

> 🩺 **프로덕션 점검 + 코드 점검 라운드 (2026-06-25)**: 라이브 점검 전부 정상(full DB 안착 days=2500, 유저DB Postgres 영구화 curl 검증). **실버그 1건 수정(PR #86)** — 회원 탈퇴 시 가상투자 Paper* 5개 테이블 cascade 삭제 누락. **코드 점검**: Explore 3개 병렬 → 보고 8건 중 7건 LLM 오판/단일워커로 기각, 치명버그 0. 경미개선(realtime db_market_map 재시도)은 미커밋. 상세: CLAUDE.local.md.
