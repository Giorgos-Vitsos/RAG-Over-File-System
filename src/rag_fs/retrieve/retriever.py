import time
from pathlib import Path
from rag_fs.config import RetrievalConfig
from rag_fs.index.store import SearchIndex
from rag_fs.index.greeklish import greek_question
from rag_fs.models import Hit,RetrievalResult
from rag_fs.retrieve.fusion import rrf

MODES=("bm25","dense","hybrid")

def ms_since(start:float)->float:
    return (time.perf_counter()-start)*1000

def ranks_of(found:list[tuple[str,float]])->dict[str,int]:#chunk->location
    return {chunk_id:place for place,(chunk_id,_) in enumerate(found,start=1)}

class Retriever:
    def __init__(self,config:RetrievalConfig,index:SearchIndex,vectors=None,embedder=None):
        self.config=config
        self.index=index
        self.vectors=vectors
        self.embedder=embedder
        self.paths=dict(zip(index.keyword.chunk_ids,index.keyword.file_paths))

    def search(self,question:str,mode:str|None=None)->RetrievalResult:
        if mode is None:#default
            mode=self.config.retriever
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}, use one of {', '.join(MODES)}")
        if not question.strip():
            raise ValueError("give a question")
        if mode!="bm25" and (self.vectors is None or self.embedder is None):
            raise ValueError(f"mode {mode} needs the vectors and the model, run embed first")
        n=self.config.pool_size
        timings:dict[str,float]={}#each part how long it took
        total_time=time.perf_counter()
        bm25:list[tuple[str,float]]=[]
        dense:list[tuple[str,float]]=[]
        if mode in ("bm25","hybrid"):
            start=time.perf_counter()
            bm25=self.index.search(question,n)#we search for tokens that match
            timings["bm25"]=ms_since(start)
        if mode in ("dense","hybrid"):
            assert self.vectors is not None and self.embedder is not None#needed for pyright
            start=time.perf_counter()
            vector=self.embedder.embed_query(greek_question(question,self.index.lookup))#we get the vectors 
            timings["embed_query"]=ms_since(start)
            start=time.perf_counter()
            dense=self.vectors.search(vector,n)#we search for vectors that match
            timings["dense"]=ms_since(start)
        if mode=="hybrid":
            start=time.perf_counter()
            found=rrf([bm25,dense],k=self.config.rrf_k,n=n)
            timings["fusion"]=ms_since(start)
        elif mode=="bm25":
            found=bm25
        else:
            found=dense
        bm25_ranks=ranks_of(bm25)#empty dict if it didnt run
        dense_ranks=ranks_of(dense)
        pool=[]
        for chunk_id,score in found:
            hit=Hit(chunk_id=chunk_id,file_path=Path(self.paths[chunk_id]),score=score,bm25_rank=bm25_ranks.get(chunk_id),dense_rank=dense_ranks.get(chunk_id))
            pool.append(hit)
        timings["total"]=ms_since(total_time)
        return RetrievalResult(question=question,mode=mode,pool=pool,final=pool[:self.config.top_k],timings=timings)#only the best k

def rank_files(hits:list[Hit])->list[Path]:#chunk to file
    files:list[Path]=[]
    for hit in hits:
        if hit.file_path not in files:
            files.append(hit.file_path)
    return files
