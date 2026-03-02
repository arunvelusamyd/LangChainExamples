from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os

raw_texts = [
    """
    The James Webb Space Telescope (JWST) is a space telescope designed to conduct 
    infrared astronomy. It was launched on December 25, 2021, and became operational 
    in 2022. JWST can observe objects too old, distant, or faint for its predecessor, 
    the Hubble Space Telescope. It is located at the Sun-Earth L2 Lagrange point, 
    approximately 1.5 million kilometers from Earth.
    """,
    """
    JWST has a primary mirror 6.5 meters in diameter, made up of 18 hexagonal 
    gold-plated beryllium segments. It has four main instruments: NIRCam, NIRSpec, 
    MIRI, and FGS/NIRISS. The telescope is protected by a five-layer sunshield the 
    size of a tennis court to keep its instruments cold enough to detect infrared light.
    """,
    """
    Some of JWST's early discoveries include detailed atmospheric analysis of 
    exoplanets, the deepest infrared image of the universe ever taken, and observations 
    of galaxies that formed just a few hundred million years after the Big Bang. 
    Scientists are using JWST to study star formation, black holes, and the potential 
    for life on other planets.
    """,
    """
    Python is a high-level, general-purpose programming language. It was created by 
    Guido van Rossum and first released in 1991. Python emphasizes code readability 
    and uses significant indentation. It supports multiple programming paradigms, 
    including structured, object-oriented, and functional programming.
    """,
    """
    Python is widely used in web development, data science, artificial intelligence, 
    scientific computing, and automation. Popular frameworks include Django and Flask 
    for web development, and NumPy, Pandas, and TensorFlow for data science and ML.
    """,
]


class RAGEngine:
    """RAG Engine that handles document retrieval and LLM-based question answering."""

    def __init__(self):
        """Initialize the RAG engine with documents, embeddings, and LLM."""
        print("🚀 Initializing RAG Engine...")

        # Create documents
        self.documents = [Document(page_content=text.strip()) for text in raw_texts]

        # Split documents into chunks
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        self.chunks = self.splitter.split_documents(self.documents)
        print(f"✅ Split into {len(self.chunks)} chunks")

        # Create embeddings and vector store
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vectorstore = FAISS.from_documents(self.chunks, self.embeddings)
        print("✅ Embeddings created and stored in FAISS")

        # Initialize LLM
        key = os.getenv("ANTHROPIC_API_KEY")
        self.llm = ChatAnthropic(
            model="claude-sonnet-4-6",
            temperature=0,
            max_tokens=1024,
            api_key=key,
        )

        # Create retriever
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

        # Create prompt template
        prompt = ChatPromptTemplate.from_template("""
                Answer the question using only the context below.
                If the answer is not in the context, say "I don't know based on the provided context."

                Context:
                {context}

                Question: {question}
        """)

        # Build RAG chain
        self.rag_chain = (
            {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        print("✅ RAG Engine initialized successfully")

    @staticmethod
    def _format_docs(docs):
        """Concatenate retrieved chunks into a single string for the prompt."""
        return "\n\n".join(doc.page_content for doc in docs)

    def query(self, question: str) -> dict:
        """
        Execute RAG query and return answer with sources.

        Args:
            question: The user's question

        Returns:
            Dictionary with question, answer, and source documents
        """
        answer = self.rag_chain.invoke(question)
        source_docs = self.retriever.invoke(question)
        sources = [doc.page_content[:150] for doc in source_docs]

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }


# Initialize RAG engine singleton
rag_engine = RAGEngine()

