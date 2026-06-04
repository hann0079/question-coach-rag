# `questioning_coach.py` 줄별 설명

## 0. 한눈에
학생 질문 → 교과 근거 **검색** → 근거 충분한지 **자가 채점** → 충분하면 질문 수준 **진단 + 더 깊은 질문 코칭**, 부족하면 **되묻기**. 흐름은 **LangGraph**로 제어.
```
START → retrieve → grade → ┬(충분)→ coach   → END
                           └(부족)→ clarify → END
```

## 1. import
- `langgraph`: 흐름을 노드·엣지 그래프로 제어(최신 핵심).
- `langchain_ollama`: 로컬 LLM/임베딩. `langchain_chroma`: 벡터 저장소.
- 나머지는 로더·분할·프롬프트·출력파서.

## 2. 모델
`ChatOllama(qwen2.5:3b, temperature=0)` 답변 생성, `OllamaEmbeddings(bge-m3)` 임베딩. temperature=0 → 재현성.

## 3. 교과 근거 지식원
`data/concept_corpus.md` 로드 → 300자 청크로 분할 → 임베딩해 Chroma에 저장 → 상위 2개 검색기.

## 4. Bloom 루브릭 주입
`bloom_rubric.json`의 6단계를 글자로 만들어 코칭 프롬프트에 삽입 → 일관된 수준 진단.

## 5. State (그래프가 들고 다니는 가방)
`question / docs / grade / coaching`. 각 노드가 일부를 채워 반환.

## 6. 프롬프트 2개
- `grade_prompt`: 근거 충분? → '충분/부족' 한 단어(자기교정 판단).
- `coach_prompt`: "답 금지" 규칙 + Bloom 루브릭 + 출력형식([질문 수준]/[좋은 점]/[더 깊은 질문으로]/[근거]).

## 7. 노드 4개
`retrieve`(검색) · `grade`(채점) · `coach`(진단+상위질문) · `clarify`(되묻기). 모두 딕셔너리만 반환.

## 8. 그래프 조립 — 심장
`add_conditional_edges("grade", route, {"충분":"coach","부족":"clarify"})` 가 핵심.
채점 결과에 따라 길이 갈리는 이 **조건 분기 = Corrective(자기교정) RAG**. `app = g.compile()`로 완성.

## 9. 실행
`app.invoke({"question": ...})` 한 줄이 START→END 전체를 돌리고 채워진 상태를 반환.

## 바꿔보며 배우기
- `coach_prompt`의 "한 단계 위" → "두 단계 위"로.
- `grade` 기준 강화(핵심어 포함 시에만 '충분').
- `eval_questions.json`에 실제 학생 질문 추가.
- 모델 `qwen2.5:7b`로 키워 코칭 품질 비교.
