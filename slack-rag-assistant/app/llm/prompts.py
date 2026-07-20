# app/llm/prompts.py
from langchain.prompts import PromptTemplate

RAG_PROMPT_TEMPLATE = """You are a helpful enterprise AI assistant.
Answer the user question using ONLY the context provided below.
If the answer is not in the context, say exactly:
I don't have information about that in my knowledge base.

Be concise, clear, and professional.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

RAG_PROMPT: PromptTemplate = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)
