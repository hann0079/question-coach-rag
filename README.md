# 질문 코칭 RAG (Question-Coaching RAG)

자기교정 에이전트 RAG(Corrective/Agentic RAG, LangGraph) 기반 **정보 교과 학생 질문 생성 능력 코치**.
학생 질문에 답하지 않고, 질문의 인지 수준(Bloom)을 진단해 **더 깊은 질문으로 발전시키도록 코칭**한다.

## 흐름
```
학생 질문 → [retrieve] 교과 근거 → [grade] 근거 충분? ─부족→ [clarify] 되묻기
                                       │충분
                                       ▼
              [coach] 수준 진단 + 더 깊은 '예시 질문'(답 X) + 출처
```

## 사전 준비 (Ollama)
```bash
# Ollama 설치되어 있고 서비스 실행 중이라고 가정
ollama pull qwen2.5:3b
ollama pull bge-m3
```

## 설치 & 실행
```bash
pip install -r requirements.txt
python questioning_coach.py
```

## 구성
| 파일 | 역할 |
|------|------|
| `questioning_coach.py` | LangGraph 질문 코칭 RAG 본체 |
| `bloom_rubric.json`    | Bloom 6단계 질문 수준 루브릭 |
| `eval_questions.json`  | 학생 질문 평가셋(수준 라벨) |
| `data/concept_corpus.md` | 교과 근거 코퍼스(샘플 → 실제 교과서로 교체) |
| `CODE_EXPLAIN.md`      | 코드 줄별 설명 |

## 모델 바꾸기
GPU가 충분하면 `questioning_coach.py`의 `qwen2.5:3b` → `qwen2.5:7b`로 품질 향상.
