import os
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_ollama import OllamaLLM, OllamaEmbeddings

from langfuse import get_client
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler

# ROUGE
from rouge_score import rouge_scorer

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()

# Langfuse client + handler
lf = get_client()
lf_handler = LangfuseCallbackHandler()

# ----------------------------
# LLM + Embeddings via Ollama
# ----------------------------
llm = OllamaLLM(
    model="mistral:7b",
    base_url="http://localhost:11434",
    temperature=0.2,
)

embed = OllamaEmbeddings(
    model="bge-m3",
    base_url="http://localhost:11434"
)

# ----------------------------
# Load documents into FAISS
# ----------------------------
loader = TextLoader("sample.txt", encoding="utf-8")  # fix encoding issue
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

vectorstore = FAISS.from_documents(chunks, embed)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ----------------------------
# Prompt Template
# ----------------------------
template = """
You are a helpful assistant.
Use the following context to answer the question.

Context: {context}

Question: {question}
Answer:
"""
prompt = PromptTemplate(
    template=template, input_variables=["context", "question"]
)

# ----------------------------
# Build QA Chain
# ----------------------------
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True,
)

# ----------------------------
# Run two prompt variants (A & B) inside a trace
# ----------------------------
question = "Who is Albert Einstein?"
reference_text = """
Albert Einstein was a renowned German-born theoretical physicist who significantly reshaped our understanding of the universe. Born on March 14, 1879, in Ulm, Germany, he displayed an early curiosity about nature and mathematics. Despite his unconventional academic path, Einstein pursued his studies in Switzerland, graduating from the Polytechnic Institute in Zurich.

Einstein initially faced challenges securing an academic post and worked at the Swiss Patent Office in Bern, where he quietly developed many of his groundbreaking theories. His most famous work, the theory of relativity, consists of two parts: the special theory of relativity (1905) and the general theory of relativity (1915). The former explains that space and time are interwoven into a four-dimensional structure called spacetime, and that the speed of light is constant regardless of the observer's motion or the source's motion.

The general theory of relativity expanded upon this by describing gravity as a curvature in spacetime caused by mass and energy. This revolutionary idea replaced Newton's law of universal gravitation and provided a more accurate explanation for phenomena such as the precession of Mercury's orbit and the bending of light around massive objects, like the sun during a solar eclipse.

Einstein's work has far-reaching implications in modern cosmology, GPS technology, particle physics, and even everyday electronics. Beyond science, he was a cultural icon—celebrated for his wit, humanitarian views, and deep sense of wonder about the mysteries of existence. His life continues to inspire scientists, thinkers, and dreamers across the globe, reminding us that curiosity and imagination can change the way humanity sees the universe.   

Einstein's personal life was marked by both triumphs and tragedies. He married Mileva Marić in 1903, and they had three children together. However, their relationship was fraught with difficulties, and they eventually divorced in 1919. Einstein remarried twice, first to Elsa Löwenthal (in 1915) and then to his cousin Elsa's secretary, Margot Niemoller (in 1932).

Throughout his life, Einstein was a tireless advocate for peace and justice. He spoke out against nuclear weapons, signed the Russell-Einstein Manifesto in 1955, which warned of the dangers of nuclear arms, and even refused to work on the Manhattan Project during World War II due to ethical concerns.

In conclusion, Albert Einstein was a brilliant physicist whose groundbreaking theories reshaped our understanding of the universe. His contributions to science, combined with his humanitarian views and deep sense of wonder, continue to inspire generations of thinkers and dreamers around the world.
"""

scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

with lf.start_as_current_span(name="rag_experiment") as root_span:
    # log input
    root_span.update_trace(
        input={"question": question}
    )

    print("\n--- Running Variant A ---")
    response_A = qa_chain.invoke(
        {"query": question},
        config={"callbacks": [lf_handler]},
    )
    print("Answer A:", response_A["result"])

    print("\n--- Running Variant B ---")
    response_B = qa_chain.invoke(
        {"query": question + " Explain in detail."},
        config={"callbacks": [lf_handler]},
    )
    print("Answer B:", response_B["result"])

    # log outputs
    root_span.update_trace(
        output={
            "variant_A": response_A["result"],
            "variant_B": response_B["result"]
        }
    )

    # ----------------------------
    # Calculate ROUGE-L scores
    # ----------------------------
    score_A = scorer.score(reference_text, response_A["result"])['rougeL'].fmeasure
    score_B = scorer.score(reference_text, response_B["result"])['rougeL'].fmeasure

    root_span.score(
        name="ROUGE_L_score_A",
        value=score_A,
        comment="ROUGE-L score for prompt variant A",
    )

    root_span.score(
        name="ROUGE_L_score_B",
        value=score_B,
        comment="ROUGE-L score for prompt variant B",
    )

    # ----------------------------
    # Decision span
    # ----------------------------
    decision_span = root_span.start_span(name="decision-making")
    chosen = "A" if score_A > score_B else "B"

    decision_span.score(
        name="final_choice",
        value=1,
        comment=f"Picked variant {chosen}"
    )

    decision_span.end()

    print(f"\n✅ Final choice: Variant {chosen}")

# ----------------------------
# Flush events to Langfuse
# ----------------------------
lf.flush()
