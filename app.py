
import streamlit as st
import os
from dotenv import load_dotenv, find_dotenv
from agents import TriageAgent, MedicalKnowledgeAgent, DocumentationAgent

# Load environment variables
load_dotenv(find_dotenv())

# Page configuration
st.set_page_config(page_title="MediAgent-Orchestrator", page_icon="🏥", layout="wide")

# Title and Description
st.title("🏥 MediAgent-Orchestrator")
st.markdown("""
**Agentic AI Healthcare Triage System**
This system demonstrates an autonomous multi-agent workflow for patient intake, protocol verification, and medical documentation.
""")

# Sidebar
with st.sidebar:
    st.header("System Status")
    if os.getenv("OPENAI_API_KEY"):
        st.success("API Key Loaded")
    else:
        st.error("Missing OpenAI API Key")
        st.info("Please add OPENAI_API_KEY to your .env file.")
    
    st.markdown("---")
    st.markdown("### Agents Active:")
    st.success("✅ Triage Agent")
    st.success("✅ Knowledge Agent (RAG)")
    st.success("✅ Documentation Agent")

# helper to initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "triage_agent" not in st.session_state:
    st.session_state.triage_agent = TriageAgent()
if "knowledge_agent" not in st.session_state:
    st.session_state.knowledge_agent = MedicalKnowledgeAgent()
if "docs_agent" not in st.session_state:
    st.session_state.docs_agent = DocumentationAgent()

# Chat Interface
st.subheader("Patient Triage Chat")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Describe your symptoms..."):
    # User message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Triage Agent Response
    with st.chat_message("assistant"):
        with st.spinner("Triage Agent thinking..."):
            response = st.session_state.triage_agent.analyze(prompt)
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})

# Action Button for Protocol Check
st.markdown("---")
col1, col2 = st.columns([1, 2])

with col1:
    if st.button("🚨 Run Medical Protocol Check", type="primary"):
        if not st.session_state.messages:
            st.warning("Please chat with the Triage Agent first.")
        else:
            # Aggregate patient input for context
            symptoms_summary = " ".join([m["content"] for m in st.session_state.messages if m["role"] == "user"])
            
            with st.spinner("Consulting Medical Knowledge Base..."):
                evaluation, protocol_context = st.session_state.knowledge_agent.consult(symptoms_summary)
            
            with st.spinner("Generating SOAP Note..."):
                soap_note = st.session_state.docs_agent.create_note(symptoms_summary, evaluation)

            st.session_state.evaluation = evaluation
            st.session_state.protocol_context = protocol_context
            st.session_state.soap_note = soap_note

# Display Results
if "evaluation" in st.session_state:
    with col2:
        st.subheader("📋 Clinical Assessment")
        
        with st.expander("🔍 Medical Protocol Analysis", expanded=True):
            st.markdown(st.session_state.evaluation)
            st.info(f"**Reference Protocols:**\n\n{st.session_state.protocol_context}")
        
        with st.expander("📝 Generated SOAP Note (Doctor's View)", expanded=True):
            st.markdown(st.session_state.soap_note)
            st.download_button("Download Note", st.session_state.soap_note, file_name="soap_note.txt")

