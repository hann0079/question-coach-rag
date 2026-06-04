"""
questioning_coach.py
[최신 기법] 자기교정 에이전트 RAG(Corrective/Agentic RAG, LangGraph) 기반
정보 교과 '학생 질문 생성 능력 코치'.

핵심: 학생 질문에 '답'하지 않는다. 대신
  ① 질문의 인지 수준을 Bloom 단계로 진단하고,
  ② 교과 근거에 기반해 '더 깊은 질문'으로 끌어올리도록 코칭한다(QFT의 Improve).
교육 목표 = 학생의 '질문 생성 능력' 신장.

[사전 준비]  ollama pull qwen2.5:3b && ollama pull bge-m3
[설치]       pip install -r requirements.txt
[실행]       python questioning_coach.py      (이 파일이 있는 폴더에서)
"""
import json
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

LLM   = ChatOllama(model="qwen2.5:3b", temperature=0)
EMBED = OllamaEmbeddings(model="bge-m3")

# ── 교과 근거 지식원 (폴더 내 data/ 사용 → 단독 실행 가능) ──
docs = TextLoader("data/concept_corpus.md", encoding="utf-8").load()
chunks = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50).split_documents(docs)
vs = Chroma.from_documents(chunks, EMBED, collection_name="concept")
retriever = vs.as_retriever(search_kwargs={"k": 2})

# ── Bloom 질문 수준 루브릭 (프롬프트에 주입) ──
rubric = json.load(open("bloom_rubric.json", encoding="utf-8"))["levels"]
RUBRIC_TXT = "\n".join(f"{lv['n']}. {lv['name']}: {lv['desc']} (예: {lv['stem']})" for lv in rubric)

class State(TypedDict):
    question: str
    docs: List[str]
    grade: str
    coaching: str

grade_prompt = ChatPromptTemplate.from_template(
    "학생 질문을 코칭하기에 [교과 근거]가 충분한지 판단하라. "
    "충분하면 '충분', 아니면 '부족' 한 단어만 출력하라.\n\n"
    "[학생 질문] {question}\n[교과 근거]\n{docs}")

coach_prompt = ChatPromptTemplate.from_template(
    "너는 정보 교과 '질문 코치'다. 학생이 만든 질문 자체를 더 좋게 만들도록 돕는다.\n"
    "절대 규칙: 질문의 '답'을 알려주지 마라. 오직 '질문을 발전시키는' 코칭만 한다.\n"
    "[Bloom 질문 수준]\n{rubric}\n\n"
    "할 일: (1) 학생 질문이 어느 수준인지 진단. (2) 잘한 점 한 줄. "
    "(3) 교과 근거를 활용해 한 단계 높은 수준의 '예시 질문'을 제시(답이 아니라 '질문'!). "
    "(4) 근거 개념을 출처로 표기.\n"
    "출력 형식:\n[질문 수준] (단계명/번호)\n[좋은 점] ...\n[더 깊은 질문으로] (한 단계 위 예시 질문 1~2개)\n[근거] (개념명)\n\n"
    "[학생 질문] {question}\n[교과 근거]\n{docs}")

def retrieve(state: State):
    return {"docs": [d.page_content for d in retriever.invoke(state["question"])]}

def grade(state: State):
    out = (grade_prompt | LLM | StrOutputParser()).invoke(
        {"question": state["question"], "docs": "\n".join(state["docs"])})
    return {"grade": "충분" if "충분" in out else "부족"}

def coach(state: State):
    out = (coach_prompt | LLM | StrOutputParser()).invoke(
        {"rubric": RUBRIC_TXT, "question": state["question"], "docs": "\n".join(state["docs"])})
    return {"coaching": out}

def clarify(state: State):
    return {"coaching": "[근거 부족] 어떤 개념에 대한 질문인지 조금 더 구체적으로 적어 줄래요? "
                        "예: '반복문', '변수'."}

def route(state: State):
    return state["grade"]

g = StateGraph(State)
g.add_node("retrieve", retrieve)
g.add_node("grade", grade)
g.add_node("coach", coach)
g.add_node("clarify", clarify)
g.add_edge(START, "retrieve")
g.add_edge("retrieve", "grade")
g.add_conditional_edges("grade", route, {"충분": "coach", "부족": "clarify"})
g.add_edge("coach", END)
g.add_edge("clarify", END)
app = g.compile()

if __name__ == "__main__":
    for item in json.load(open("eval_questions.json", encoding="utf-8")):
        result = app.invoke({"question": item["question"]})
        print("\n" + "=" * 60)
        print("학생 질문:", item["question"], f"(정답 수준 {item['expected_level']})")
        print(f"(근거 판정: {result['grade']})")
        print(result["coaching"])
