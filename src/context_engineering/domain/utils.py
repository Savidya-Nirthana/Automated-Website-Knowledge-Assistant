import re
from typing import List


def format_docs(docs: List)-> str:
    """ Format list of documents into a single context string. 

        Args: 
            docs: List of Document objects from LangChain
        
        Returns: 
            Formatted context string with page numbers and content
    
    """
    formatted = []
    for i, doc in enumerate(docs,1):
        url = doc.metadata.get("url", "N/A")
        title = doc.metadata.get("title", "N/A")
        content = doc.page_content[:500]
        formatted.append(
            f"[Source {i}: {url}]\n"
            f"Title: {title}\n"
            f"Content: {content}\n"
        )

    return "\n----\n".join(formatted)

