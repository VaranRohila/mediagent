
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

# Mock Medical Knowledge Base
MEDICAL_DOCS = [
    """
    Protocol: Acute Upper Respiratory Infection (URI)
    Symptoms: Cough, sneezing, nasal congestion, rhinorrhea, fever, scratchy or sore throat, nasal breathing.
    Triage:
    - If difficulty breathing, high fever (>39C), or chest pain: REFER TO EMERGENCY.
    - Otherwise: Symptomatic treatment (Rest, Fluids, Antipyretics).
    """,
    """
    Protocol: Tension Headache
    Symptoms: Dull, aching head pain, sensation of tightness or pressure across forehead or on the sides and back of head.
    Triage:
    - If sudden severe headache ("thunderclap"), slurred speech, or vision loss: REFER TO EMERGENCY (Stroke protocol).
    - Otherwise: OTC analgesics, stress management.
    """,
    """
    Protocol: Gastroentiritis
    Symptoms: Watery diarrhea, abdominal cramps, nausea or vomiting, low-grade fever.
    Triage:
    - If signs of dehydration (dry mouth, no urine >8h), bloody stool, or severe pain: REFER TO EMERGENCY.
    - Otherwise: Rehydration therapy (ORS), bland diet.
    """
]

class MedicalKnowledgeBase:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.vector_store = self._initialize_vector_store()

    def _initialize_vector_store(self):
        docs = [Document(page_content=text.strip()) for text in MEDICAL_DOCS]
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        splits = text_splitter.split_documents(docs)
        
        # Persist in a local directory to avoid re-embedding every time
        persist_directory = "./chroma_db"
        return Chroma.from_documents(
            documents=splits, 
            embedding=self.embeddings, 
            persist_directory=persist_directory
        )

    def search(self, query, k=2):
        return self.vector_store.similarity_search(query, k=k)

if __name__ == "__main__":
    kb = MedicalKnowledgeBase()
    results = kb.search("patient has a bad headache and stiff neck")
    for res in results:
        print(f"Content: {res.page_content}\n---")
