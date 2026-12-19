import os
from typing import TypedDict
import requests
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

load_dotenv()

class DebateState(TypedDict, total=False):
    question: str
    context: str
    provider: str
    prosecutor: str
    defender: str
    analyst: str
    verdict: str

def ask_model(prompt: str, provider: str) -> str:
    """Call Gemini or a locally running Ollama model."""
    provider = provider.lower()

    if provider == "gemini":
        from google import genai

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")
        client = genai.Client(api_key=api_key)
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        response = client.models.generate_content(model=model, contents=prompt)
        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")
        return response.text.strip()

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "llama3.2")
        response = requests.post(
            f"{base_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=180,
        )
        response.raise_for_status()
        answer = response.json().get("response", "").strip()
        if not answer:
            raise RuntimeError("Ollama returned an empty response.")
        return answer

    raise ValueError("Provider must be either 'gemini' or 'ollama'.")

def case_details(state: DebateState) -> str:
    return (
        f"CASE: {state['question']}\n"
        f"ADDITIONAL CONTEXT: {state.get('context') or 'None supplied'}\n\n"
        "Be specific, fair, and distinguish facts from assumptions. "
        "Do not invent statistics, sources, laws, or evidence. "
        "If information is missing, say so."
    )

def prosecutor_agent(state: DebateState):
    prompt = (
        "You are the PROSECUTOR in Debate Court. Build the strongest reasonable "
        "case AGAINST the proposal or decision. Give 3-5 numbered arguments, "
        "risks, assumptions, and questions that should be answered. Avoid "
        "personal attacks.\n\n" + case_details(state)
    )
    return {"prosecutor": ask_model(prompt, state["provider"])}

def defender_agent(state: DebateState):
    prompt = (
        "You are the DEFENDER in Debate Court. Build the strongest reasonable "
        "case IN FAVOUR of the proposal or decision. Give 3-5 numbered "
        "arguments, likely benefits, conditions for success, and responses "
        "to common objections. Avoid unsupported claims.\n\n" + case_details(state)
    )
    return {"defender": ask_model(prompt, state["provider"])}

def analyst_agent(state: DebateState):
    prompt = (
        "You are the INDEPENDENT ANALYST. Compare both sides objectively. "
        "Identify strongest arguments, weak assumptions, trade-offs, missing "
        "information, potential biases, and what evidence would change the "
        "assessment. Do not simply split the difference.\n\n"
        + case_details(state)
        + "\n\nPROSECUTOR:\n" + state.get("prosecutor", "")
        + "\n\nDEFENDER:\n" + state.get("defender", "")
    )
    return {"analyst": ask_model(prompt, state["provider"])}

def judge_agent(state: DebateState):
    prompt = (
        "You are the JUDGE of Debate Court. Give a balanced, practical decision "
        "based on the case and the three agents' work. Use these headings: "
        "1. Verdict (support / oppose / conditional / insufficient information), "
        "2. Main reasons, 3. Key risks, 4. Conditions or safeguards, "
        "5. Recommended next steps, 6. Confidence (low / medium / high) and why. "
        "Do not claim certainty when evidence is incomplete. This is decision "
        "support, not a professional or legal ruling.\n\n"
        + case_details(state)
        + "\n\nPROSECUTOR:\n" + state.get("prosecutor", "")
        + "\n\nDEFENDER:\n" + state.get("defender", "")
        + "\n\nANALYST:\n" + state.get("analyst", "")
    )
    return {"verdict": ask_model(prompt, state["provider"])}

def build_debate_graph():
    graph = StateGraph(DebateState)
    graph.add_node("prosecutor", prosecutor_agent)
    graph.add_node("defender", defender_agent)
    graph.add_node("analyst", analyst_agent)
    graph.add_node("judge", judge_agent)

    graph.set_entry_point("prosecutor")
    graph.add_edge("prosecutor", "defender")
    graph.add_edge("defender", "analyst")
    graph.add_edge("analyst", "judge")
    graph.add_edge("judge", END)
    return graph.compile()

def run_debate(question: str, context: str = "", provider: str = "gemini"):
    app = build_debate_graph()
    initial_state: DebateState = {
        "question": question,
        "context": context,
        "provider": provider,
    }
    return app.invoke(initial_state)
