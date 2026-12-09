import hashlib
import sqlite3
from pathlib import Path
from typing import Callable
import numpy as np
from rag_fs.index.embedder import Embedder,ModelProfile

def signature(profile:ModelProfile)->str:
    return f"{profile.name}|{profile.max_tokens}|{profile.document_prefix}"

def text_key(signature:str,text:str)->str:#\0 so we can distinguish signature and text
    return hashlib.sha256((signature+"\0"+text).encode("utf-8")).hexdigest()

class VectorCache:
    def __init__(self,path:Path):
        path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, signature TEXT NOT NULL, vector BLOB NOT NULL)")
        self.db.commit()

    def get(self,keys:list[str])->dict[str,np.ndarray]:
        found={}
        for start in range(0,len(keys),900):#old sqlite takes max 999
            part=keys[start:start+900]
            marks=",".join("?"*len(part))#dynamic num of arguments
            for key,blob in self.db.execute(f"SELECT key, vector FROM vectors WHERE key IN ({marks})",part):
                found[key]=np.frombuffer(blob,dtype=np.float16).astype(np.float32)
        return found

    def put(self,signature:str,keys:list[str],vectors)->None:
        if len(keys)!=len(vectors):
            raise ValueError("every key needs one vector")
        rows=[]
        for key,vector in zip(keys,vectors):
            rows.append((key,signature,np.asarray(vector,dtype=np.float16).tobytes()))#float16 so half size we dont lose accuracy
        self.db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",rows)
        self.db.commit()

    def signatures(self)->dict[str,int]:#vectors per model
        return dict(self.db.execute("SELECT signature, COUNT(*) FROM vectors GROUP BY signature"))

    def remove(self,signature:str)->int:
        removed=self.db.execute("DELETE FROM vectors WHERE signature = ?",(signature,)).rowcount
        self.db.commit()
        self.db.execute("VACUUM")#resize the file
        return removed

    def __len__(self)->int:
        return self.db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]

    def close(self)->None:
        self.db.close()

def embed_all(embedder:Embedder,cache:VectorCache,texts:list[str],save_every:int=256,progress:Callable[[int,int],None]|None=None)->np.ndarray:
    if save_every<1:
        raise ValueError("save_every must be 1 or more")
    if not texts:
        return np.zeros((0,embedder.dimension),dtype=np.float32)
    sign=signature(embedder.profile)
    keys=[text_key(sign,text) for text in texts]
    found=cache.get(list(dict.fromkeys(keys)))#what already exists
    missing={}
    for key,text in zip(keys,texts):
        if key not in found and key not in missing:#copies are done only once
            missing[key]=text
    todo=sorted(missing,key=lambda key:(-len(missing[key]),key))#big first so we can catch fail early
    for start in range(0,len(todo),save_every):#we split them in groups so we can save them early if something happens we dont lose everything
        group=todo[start:start+save_every]
        vectors=embedder.embed_documents([missing[key] for key in group])
        cache.put(sign,group,vectors)#we save instanly
        for key,vector in zip(group,vectors):
            found[key]=np.asarray(vector,dtype=np.float16).astype(np.float32)#same as what the cache gives
        if progress is not None:#log func
            progress(start+len(group),len(todo))
    return np.stack([found[key] for key in keys])
