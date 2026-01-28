from typing import Optional, List, Dict, Any
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


from context_engineering.config import TOP_K_RESULTS
from context_engineering.domain.prompts import RAG_TEMPLATE
from context_engineering.domain.utils import format_docs


def build_rag_chain(
    retriever : VectorStoreRetriever,
    llm: Any,
    k: int = TOP_K_RESULTS,
    template: str = RAG_TEMPLATE
)-> Runnable:
    if k!=TOP_K_RESULTS:
        retriever.search_kwargs["k"] = k
    
    rag_prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        RunnableParallel(
            {
                "context": retriever | format_docs, "question" : RunnablePassthrough()
            }
        ) | rag_prompt | llm | StrOutputParser()
    )

    return rag_chain

class RAGService:
    def __init__(self, 
    retriever: VectorStoreRetriever,
    llm: Any,
    k: int = TOP_K_RESULTS,
    ):
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.chain = build_rag_chain(retriever, llm, k)

    
    def generate(self, query: str) -> Dict[str, Any]:
        start = time.time()

        evidence = self.retriever.invoke(query)

        answer = self.chain.invoke(query)

        elapsed = time.time() - start

        evidence_urls = list(set([doc.metadata['url'] for doc in evidence]))

        return {
            "answer" : answer,
            "evidence" : evidence,
            "evidence_urls" : evidence_urls,
            "generation_time" : elapsed,
            "num_docs": len(evidence)
        }
    
    def stream(self, query: str):
        for chunk in self.chain.stream(query):
            yield chunk
        
    def batch(self, queries: List[str]) -> List[Dict[str, Any]]:
        results = []
        for query in queries:
            result.append(self.generate(query))
        return results


__all__ = [
    "build_rag_chain",
    "RAGService",
]

