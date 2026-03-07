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

documents = [Document(page_content=text.strip()) for text in raw_texts]

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_documents(documents)
print(f"✅ Split into {len(chunks)} chunks")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)
print("✅ Embeddings created and stored in FAISS")

key = os.getenv("ANTHROPIC_API_KEY")
llm = ChatAnthropic(
    model="claude-sonnet-4-6",
    temperature=0,
    max_tokens=1024,
    api_key=key,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})  # fetch top 3 chunks

prompt = ChatPromptTemplate.from_template("""
Answer the question using only the context below.
If the answer is not in the context, say "I don't know based on the provided context."

Context:
{context}

Question: {question}
""")

def format_docs(docs):
    """Concatenate retrieved chunks into a single string for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

questions = [
    "When was the James Webb Space Telescope launched?",
    "What are some discoveries made by JWST?",
    "What programming paradigms does Python support?",
]

for question in questions:
    print(f"\n{'='*60}")
    print(f"❓ Question: {question}")

    # Get answer
    answer = rag_chain.invoke(question)
    print(f"💬 Answer:   {answer}")

    # Show source chunks separately
    source_docs = retriever.invoke(question)
    print(f"\n📄 Retrieved {len(source_docs)} source chunk(s):")
    for i, doc in enumerate(source_docs, 1):
        print(f"   [{i}] {doc.page_content[:100]}...")


