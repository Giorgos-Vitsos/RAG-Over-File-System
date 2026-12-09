from dataclasses import dataclass

QWEN3_QUERY="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"

@dataclass(frozen=True)
class ModelProfile:
    name:str
    query_prefix:str=""
    document_prefix:str=""
    max_tokens:int=2048
    fp16:bool=False

PROFILES={p.name.lower():p for p in [
    ModelProfile("jinaai/jina-embeddings-v5-text-small-retrieval","Query: ","Document: ",fp16=True),
    ModelProfile("BAAI/bge-m3",fp16=True),
    ModelProfile("Qwen/Qwen3-Embedding-0.6B",QWEN3_QUERY,fp16=True),
    ModelProfile("Qwen/Qwen3-Embedding-4B",QWEN3_QUERY,fp16=True),
    ModelProfile("Qwen/Qwen3-Embedding-8B",QWEN3_QUERY,fp16=True),
]}

def profile_for(name,prompts:dict[str, str]|None=None)->ModelProfile:
    if not name.strip():
        raise ValueError("embeddings model name is empty")
    if name.lower() in PROFILES:
        return PROFILES[name.lower()]
    if prompts is None:
        prompts={}
    return ModelProfile(name,prompts.get("query",""),prompts.get("document",prompts.get("passage","")))
