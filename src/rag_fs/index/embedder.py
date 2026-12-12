from dataclasses import dataclass,replace
import numpy as np
from rag_fs.config import ModelsConfig

QWEN3_QUERY="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"

class ModelNotDownloaded(RuntimeError):
    def __init__(self,model):
        super().__init__(f"the model {model} cant be located")
        self.model=model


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

def load_model(name,device:str|None):
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(name,device=device,local_files_only=True)#only if its on disk never download without perm
    except OSError as error:#not found
        raise ModelNotDownloaded(name) from error

class Embedder:
    def __init__(self,config:ModelsConfig,loader=load_model):
        if config.device=="auto":
            device=None
        else:
            device=config.device
        self.model=loader(config.embedding,device)
        self.profile=replace(profile_for(config.embedding,self.model.prompts),max_tokens=config.embedding_max_tokens)#replace cause its frozen for safety
        self.batch_size=config.batch_size
        if self.model.max_seq_length is None:
            self.model.max_seq_length=self.profile.max_tokens
        else:
            self.model.max_seq_length=min(self.model.max_seq_length,self.profile.max_tokens)
        if self.profile.fp16 and str(self.model.device).startswith("cuda"):#fast mode only if possible and stable
            self.model.half()
        self.dimension=self.model.get_embedding_dimension() or 0

    def encode(self,texts,prefix)->np.ndarray:
        if not texts:
            return np.zeros((0,self.dimension),dtype=np.float32)
        vectors=self.model.encode(list(texts),prompt=prefix,batch_size=self.batch_size,show_progress_bar=False)
        vectors=np.asarray(vectors,dtype=np.float32)
        if not np.isfinite(vectors).all():
            raise ValueError(f"model {self.profile.name} has broken numbers that can happen from fp16. Try changing to fp32")
        return vectors

    def embed_documents(self,texts)->np.ndarray:
        return self.encode(texts,self.profile.document_prefix)

    def embed_query(self,text)->np.ndarray:
        return self.encode([text],self.profile.query_prefix)[0]