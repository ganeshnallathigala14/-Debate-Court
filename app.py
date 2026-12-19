import os
from pathlib import Path

import streamlit as st
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

from agents import run_debate


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Debate Court",
    page_icon="⚖️",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main {
    background: #0e1117;
}

.hero {
    padding: 1.4rem;
    border: 1px solid #394150;
    border-radius: 16px;
    background: linear-gradient(120deg, #18243a, #241b35);
}

.hero h1 {
    margin: 0;
    color: #f8fafc;
}

.hero p {
    color: #cbd5e1;
    margin-bottom: 0;
}

.agent-card {
    padding: 1rem;
    border: 1px solid #394150;
    border-radius: 12px;
    min-height: 130px;
    background: #171d29;
}

.verdict {
    padding: 1.2rem;
    border-radius: 12px;
    border: 1px solid #3b8f68;
    background: #10271e;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>⚖️ Debate Court</h1>
    <p>
        Multi-Agent AI Decision Support System ·
        Explore both sides before deciding
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR CONFIGURATION
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Configuration")

    provider = st.selectbox(
        "AI Provider",
        ["Gemini", "Ollama"]
    )

    if provider == "Gemini":

        st.caption("Google Gemini AI selected.")

        if os.getenv("GEMINI_API_KEY"):
            st.success("Gemini API key detected.")
        else:
            st.error("Gemini API key not found.")

    else:

        st.caption("Local Ollama AI selected.")
        st.info("Make sure Ollama is running locally.")

    st.divider()

    st.markdown("### 🤖 AI Agents")

    st.write("🟢 Prosecutor — Argues against")
    st.write("🔵 Defender — Argues in favour")
    st.write("🟣 Analyst — Evaluates both sides")
    st.write("🟠 Judge — Delivers final verdict")

    st.divider()

    st.caption("Powered by LangGraph and Generative AI")


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

st.subheader("📝 Submit a Decision or Question")

question = st.text_area(
    "What would you like the AI agents to debate?",
    placeholder="Example: Should Artificial Intelligence replace human teachers in the future?",
    height=130
)

context = st.text_area(
    "Additional Context (Optional)",
    placeholder="Add your goals, constraints, location, budget, or other relevant details.",
    height=90
)


# --------------------------------------------------
# START DEBATE
# --------------------------------------------------

if st.button(
    "⚖️ Start Debate",
    type="primary",
    use_container_width=True
):

    if not question.strip():

        st.warning("Please enter a question before starting the debate.")

    elif provider == "Gemini" and not os.getenv("GEMINI_API_KEY"):

        st.error(
            "GEMINI_API_KEY is missing. "
            "Please add your API key to the .env file."
        )

    else:

        try:

            with st.spinner(
                "⚖️ Debate Court is reviewing your case. Please wait..."
            ):

                result = run_debate(
                    question=question.strip(),
                    context=context.strip(),
                    provider=provider.lower()
                )

                st.session_state["last_result"] = result

                st.session_state["last_question"] = question.strip()

                st.session_state["last_context"] = context.strip()

                st.session_state["last_provider"] = provider

            st.success("Debate completed successfully!")

        except Exception as exc:

            st.error(f"Could not complete the debate: {exc}")

            st.info(
                "Check your API key, internet connection, "
                "provider settings, and model availability."
            )


# --------------------------------------------------
# DISPLAY DEBATE RESULTS
# --------------------------------------------------

if "last_result" in st.session_state:

    result = st.session_state["last_result"]

    st.divider()

    st.header("🏛️ Court Proceedings")

    st.caption(
        f"Case: {st.session_state['last_question']}"
    )

    st.caption(
        f"AI Provider: {st.session_state['last_provider']}"
    )

    # Four agent tabs

    tabs = st.tabs([
        "🟢 Prosecutor",
        "🔵 Defender",
        "🟣 Analyst",
        "⚖️ Judge's Verdict"
    ])

    agents = [
        ("prosecutor", "Arguments Against"),
        ("defender", "Arguments In Favour"),
        ("analyst", "Critical Evaluation"),
        ("verdict", "Final Decision")
    ]

    for tab, (key, title) in zip(tabs, agents):

        with tab:

            st.subheader(title)

            content = result.get(
                key,
                "No response was generated."
            )

            if key == "verdict":

                with st.container(border=True):

                    st.markdown(content)

            else:

                st.markdown(content)


    # --------------------------------------------------
    # CASE SUMMARY
    # --------------------------------------------------

    st.divider()

    st.subheader("📊 Case Summary")

    summary = pd.DataFrame([

        {
            "Agent": "Prosecutor",
            "Role": "Opposing Arguments",
            "Status": "✅ Completed"
        },

        {
            "Agent": "Defender",
            "Role": "Supporting Arguments",
            "Status": "✅ Completed"
        },

        {
            "Agent": "Analyst",
            "Role": "Evidence and Trade-offs",
            "Status": "✅ Completed"
        },

        {
            "Agent": "Judge",
            "Role": "Balanced Recommendation",
            "Status": "✅ Completed"
        }

    ])

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------
    # DOWNLOAD DEBATE REPORT
    # --------------------------------------------------

    st.divider()

    st.subheader("📥 Download Debate Report")

    report = "\n\n".join([

        "===================================",
        "          DEBATE COURT REPORT",
        "===================================",

        f"QUESTION:\n{st.session_state['last_question']}",

        f"ADDITIONAL CONTEXT:\n{st.session_state['last_context']}",

        f"AI PROVIDER:\n{st.session_state['last_provider']}",

        "===================================",

        f"PROSECUTOR:\n{result.get('prosecutor', '')}",

        f"DEFENDER:\n{result.get('defender', '')}",

        f"ANALYST:\n{result.get('analyst', '')}",

        f"JUDGE'S VERDICT:\n{result.get('verdict', '')}",

        "===================================",
        "END OF REPORT",
        "==================================="

    ])

    st.download_button(
        label="⬇️ Download Debate Report",
        data=report,
        file_name="debate_court_report.txt",
        mime="text/plain",
        use_container_width=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "⚖️ Debate Court is a Multi-Agent AI Decision Support System. "
    "Verify important claims independently. "
    "AI-generated verdicts are not a substitute for professional advice."
)