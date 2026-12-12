from collections.abc import Sequence
import numpy as np
from rag_fs.config import ModelsConfig
from rag_fs.index.embedder import ModelNotDownloaded

def load_cross_encoder(name,device:str|None):
    from sentence_transformers import CrossEncoder

    try:
        return CrossEncoder(name,device=device,local_files_only=True)
    except OSError as error:
        raise ModelNotDownloaded(name) from error

class Reranker:
    def __init__(self,config:ModelsConfig,loader=load_cross_encoder):
        if config.reranker.strip()=="":
            raise ValueError("no reranker selection found")
        if config.device=="auto":
            device=None
        else:
            device=config.device
        self.name=config.reranker
        self.model=loader(config.reranker,device)
        self.batch_size=config.batch_size
        if self.model.max_seq_length is None:
            self.model.max_seq_length=config.reranker_max_tokens
        else:
            self.model.max_seq_length=min(config.reranker_max_tokens,self.model.max_seq_length)
        if str(self.model.device).startswith("cuda"):
            self.model.half()

    def score(self,question:str,texts:Sequence[str])->list[float]:#sequenc anything that is list like
        if not texts:
            return []
        pairs=[(question,text) for text in texts]#chunk and question
        scores=self.model.predict(pairs,batch_size=self.batch_size,show_progress_bar=False)
        scores=np.asarray(scores,dtype=np.float64).reshape(-1)#some models give a col
        if len(scores)!=len(texts):
            raise ValueError(f"model {self.name} gave {len(scores)} scores for {len(texts)} texts")
        if not np.isfinite(scores).all():
            raise ValueError(f"model {self.name} has broken numbers that can happen from fp16. Try changing to fp32")
        return [float(s) for s in scores]