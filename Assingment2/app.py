import os
from typing import TypedDict, List

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3
)


# -----------------------------
# STATE
# -----------------------------
class BriefState(TypedDict):
    topic: str
    facts: List[str]
    insights: List[str]
    claim_count: int
    retry_count: int
    article: str
    note: str


# -----------------------------
# RESEARCHER NODE
# -----------------------------
def researcher(state: BriefState):

    topic = state["topic"]

    existing_facts = "\n".join(state["facts"])

    if state["retry_count"] > 0:
        prompt = f"""
Topic: {topic}

Existing facts:
{existing_facts}

Generate NEW facts only.
Do not repeat existing facts.

Provide exactly 7 numbered facts.
Facts must be specific and verifiable.
"""
    else:
        prompt = f"""
Topic: {topic}

Provide exactly 7 numbered facts.

Requirements:
- factual
- specific
- verifiable
- no generic statements
"""

    response = llm.invoke(prompt)

    facts = []

    for line in response.content.split("\n"):
        line = line.strip()
        if line:
            facts.append(line)

    combined = state["facts"] + facts

    print("\n======== RESEARCHER ========")
    print("Retry Count:", state["retry_count"])
    print("Facts Collected:", len(combined))

    return {
        "facts": combined
    }


# -----------------------------
# ANALYST NODE
# -----------------------------
def analyst(state: BriefState):

    facts_text = "\n".join(state["facts"])

    prompt = f"""
Analyze the following facts.

Facts:
{facts_text}

Tasks:
1. Create structured insights.
2. Count distinct factual claims.

Return in format:

CLAIM_COUNT: <number>

INSIGHTS:
- insight 1
- insight 2
- insight 3
"""

    response = llm.invoke(prompt)

    text = response.content

    claim_count = 0

    for line in text.split("\n"):
        if "CLAIM_COUNT:" in line:
            try:
                claim_count = int(
                    line.split(":")[1].strip()
                )
            except:
                claim_count = 0

    insights = []

    capture = False

    for line in text.split("\n"):
        if "INSIGHTS:" in line:
            capture = True
            continue

        if capture and line.strip():
            insights.append(line)

    print("\n======== ANALYST ========")
    print("claim_count =", claim_count)
    print("retry_count =", state["retry_count"])

    return {
        "claim_count": claim_count,
        "insights": insights
    }


# -----------------------------
# WRITER NODE
# -----------------------------
def writer(state: BriefState):

    insights = "\n".join(state["insights"])

    note = state.get("note", "")

    prompt = f"""
Topic: {state["topic"]}

Insights:
{insights}

{note}

Create a technical brief with:

1. Overview
   - 80 to 100 words

2. Key Considerations
   - 3 to 5 bullet points

3. Recommendation
   - 60 to 80 words
"""

    response = llm.invoke(prompt)

    print("\n======== WRITER ========")
    print("claim_count =", state["claim_count"])
    print("retry_count =", state["retry_count"])

    return {
        "article": response.content
    }


# -----------------------------
# QUALITY GATE
# -----------------------------
def quality_gate(state: BriefState):

    print("\n======== QUALITY GATE ========")
    print(
        f"claim_count={state['claim_count']} "
        f"retry_count={state['retry_count']}"
    )

    if state["claim_count"] >= 5:
        return "writer"

    if state["retry_count"] < 2:
        state["retry_count"] += 1
        return "researcher"

    state["note"] = (
        f"Research incomplete — only "
        f"{state['claim_count']} claims found."
    )

    return "writer"


# -----------------------------
# GRAPH
# -----------------------------
builder = StateGraph(BriefState)

builder.add_node("researcher", researcher)
builder.add_node("analyst", analyst)
builder.add_node("writer", writer)

builder.set_entry_point("researcher")

builder.add_edge(
    "researcher",
    "analyst"
)

builder.add_conditional_edges(
    "analyst",
    quality_gate,
    {
        "researcher": "researcher",
        "writer": "writer"
    }
)

builder.add_edge(
    "writer",
    END
)

graph = builder.compile()


# -----------------------------
# TESTING
# -----------------------------
if __name__ == "__main__":

    topics = [
        "Event-driven architecture",
        "GraphQL vs REST APIs"
    ]

    for topic in topics:

        print("\n\n")
        print("=" * 60)
        print("TOPIC:", topic)
        print("=" * 60)

        result = graph.invoke(
            {
                "topic": topic,
                "facts": [],
                "insights": [],
                "claim_count": 0,
                "retry_count": 0,
                "article": "",
                "note": ""
            }
        )

        print("\nFINAL BRIEF\n")
        print(result["article"])