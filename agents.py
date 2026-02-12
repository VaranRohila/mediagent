
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from knowledge import MedicalKnowledgeBase

class TriageAgent:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an empathetic medical triage assistant. Your goal is to gather symptoms from the patient. Ask clarifying questions if the input is vague. Be professional and calm. Do not provide a diagnosis. Only gather information."),
            ("human", "{input}")
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def analyze(self, patient_input):
        return self.chain.invoke({"input": patient_input})

class MedicalKnowledgeAgent:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.2)
        self.kb = MedicalKnowledgeBase()
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a senior medical consultant. Review the patient symptoms and the retrieved medical protocols. Identify strictly if there are any RED FLAGS or EMERGENCY indicators based on the protocols. If none, suggest standard supportive care steps based on the protocol. cite the protocol used."),
            ("human", "Symptoms: {symptoms}\n\nRelevant Protocols:\n{context}")
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def consult(self, symptoms):
        # Retrieve relevant docs
        docs = self.kb.search(symptoms, k=2)
        context = "\n\n".join([d.page_content for d in docs])
        
        evaluation = self.chain.invoke({"symptoms": symptoms, "context": context})
        return evaluation, context

class DocumentationAgent:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0.3)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a medical scribe. specific task: Create a SOAP Note (Subjective, Objective, Assessment, Plan) based on the patient interaction and consultant evaluation. Keep it professional and concise."),
            ("human", "Patient Symptoms: {symptoms}\n\nConsultant Evaluation: {evaluation}")
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def create_note(self, symptoms, evaluation):
        return self.chain.invoke({"symptoms": symptoms, "evaluation": evaluation})
