import streamlit as st
import PyPDF2
from lyzr_automata.ai_models.openai import OpenAIModel
from lyzr_automata import Agent, Task, Pipeline

# --- PAGE SETUP ---
st.set_page_config(page_title="Will They Actually Pay?", layout="wide")
st.title("🛡️ Will They Actually Pay?")
st.subheader("Adversarial AI simulates your insurance claim before you file it.")

# --- API KEY ---
api_key = st.text_input("Enter OpenAI API Key (for Lyzr models):", type="password")

if api_key:
    # Initialize the Lyzr OpenAI Model
    open_ai_text_model = OpenAIModel(
        api_key=api_key,
        parameters={"model": "gpt-4-turbo", "temperature": 0.5}
    )

    # --- UI: FILE UPLOAD & SCENARIO ---
    uploaded_file = st.file_uploader("Upload your Insurance Policy (PDF)", type=["pdf"])
    user_scenario = st.text_area("Describe the scenario (e.g., 'Tree fell on my roof during a storm, causing water damage.')")

    if uploaded_file and user_scenario and st.button("Simulate Claim Battle"):
        with st.spinner("Extracting policy data..."):
            # Quick PDF Extraction
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            policy_text = ""
            for page in range(min(5, len(pdf_reader.pages))): # Limit to first 5 pages for speed
                policy_text += pdf_reader.pages[page].extract_text()
            
            st.success("Policy extracted! Initiating Adversarial Agents...")

        with st.spinner("Agents are reviewing the policy and arguing..."):
            
            # --- LYZR AGENTS ---
            claimant_agent = Agent(
                role="Customer Filing Claim",
                prompt_persona="You are an anxious customer trying to get your insurance claim approved. You use the policy details to argue why your scenario is covered."
            )
            
            adjuster_agent = Agent(
                role="Claims Adjuster",
                prompt_persona="You are a ruthless insurance claims adjuster. Your goal is to save the company money. Scan the policy text specifically for exclusions, loopholes, and definitions that allow you to deny the claim."
            )

            judge_agent = Agent(
                role="Impartial Arbitrator",
                prompt_persona="You are an impartial judge. Review the arguments from the Claimant and the Adjuster based on the policy text, and deliver a final verdict on whether the claim will likely be paid or denied, and exactly why."
            )

            # --- LYZR TASKS ---
            task_claim = Task(
                name="Draft Claim Argument",
                model=open_ai_text_model,
                agent=claimant_agent,
                instructions=f"Based on this policy: {policy_text[:3000]}... and this scenario: {user_scenario}. Draft a strong argument for why this claim MUST be paid."
            )

            task_deny = Task(
                name="Draft Denial Argument",
                model=open_ai_text_model,
                agent=adjuster_agent,
                instructions=f"Based on this policy: {policy_text[:3000]}... and this scenario: {user_scenario}. Find the exact clauses to DENY this claim. Be ruthless."
            )

            # --- LYZR PIPELINE EXECUTION ---
            # Running tasks sequentially to simulate the back-and-forth
            pipeline = Pipeline(
                tasks=[task_claim, task_deny]
            )
            
            results = pipeline.execute()

            # Pass the results to the judge
            task_verdict = Task(
                name="Final Verdict",
                model=open_ai_text_model,
                agent=judge_agent,
                instructions=f"Customer Argument: {results[0].task_output}\n\nAdjuster Argument: {results[1].task_output}\n\nDeliver the final verdict. Will they pay? Give a percentage probability and cite the deciding clause."
            )
            
            verdict_pipeline = Pipeline(tasks=[task_verdict])
            verdict_result = verdict_pipeline.execute()

        # --- DISPLAY RESULTS ---
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.error("### 🧛‍♂️ The Adjuster's Attack")
            st.write(results[1].task_output)
            
        with col2:
            st.success("### 🧑‍💼 The Customer's Defense")
            st.write(results[0].task_output)

        st.markdown("---")
        st.warning("### ⚖️ The Final Verdict (Will They Pay?)")
        st.write(verdict_result[0].task_output)

else:
    st.info("Please enter your OpenAI API key to continue.")