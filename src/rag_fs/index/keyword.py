import math
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
from scipy import sparse
from rag_fs.index.tokenizer import TokenizerOptions, tokenize
from rag_fs.models import Chunk

K1=1.2#the step so each additional sighting doesnt count as much as the first
B=0.75#how much big chunks are punished


def tokenize_all(texts: list[str], options: TokenizerOptions = TokenizerOptions(), workers: int = 1) -> list[list[str]]:
    work=partial(tokenize, options=options)
    if workers <= 1 or len(texts)<2:#the overhead is suboptimal for workers
        out=[]
        for text in texts:
            out.append(work(text))
        return out
    size=max(1,len(texts)//(workers * 4))
    context=multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:#starts the workers
        return list(pool.map(work, texts, chunksize=size))

class KeywordIndex:
    def __init__(self,options:TokenizerOptions=TokenizerOptions(),k1:float=K1,b:float=B):
        self.options=options#question and chunk must be tokenize the same way
        self.k1=k1
        self.b=b
        self.chunk_ids:list[str]=[]
        self.file_paths:list[str]=[]
        self.vocabulary:dict[str, int]={}
        self.lengths=np.zeros(0, dtype=np.int64)
        self.matrix=sparse.csc_matrix((0, 0), dtype=np.int32) #r=chunks and c=words

    @classmethod
    def build(cls,chunks:list[Chunk],options:TokenizerOptions=TokenizerOptions(),workers:int= 1,k1:float=K1,b:float = B)->"KeywordIndex":
        index=cls(options,k1,b)
        ids=[]
        paths=[]
        for chunk in chunks:
            ids.append(chunk.chunk_id)
            paths.append(str(chunk.file_path))
        if len(set(ids)) != len(ids):
            raise ValueError("chunk ids must be unique")
        token_lists = tokenize_all([chunk.index_text for chunk in chunks], options, workers)
        rows, cols, counts = [], [], []
        for row, tokens in enumerate(token_lists):#row is the pos of the chunk
            for term, count in Counter(tokens).items():
                col=index.vocabulary.setdefault(term, len(index.vocabulary))#new word goes to new col
                rows.append(row)
                cols.append(col)
                counts.append(count)
        index.chunk_ids=ids
        index.file_paths=paths
        index.lengths = np.array([len(tokens) for tokens in token_lists], dtype=np.int64)
        shape=(len(chunks), len(index.vocabulary))#we need it because csc will remove empty but we need to know the locations
        index.matrix=sparse.csc_matrix((counts, (rows, cols)), shape=shape, dtype=np.int32)
        return index

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def document_frequencies(self) -> dict[str, int]:
        df = np.diff(self.matrix.indptr)
        return {term: int(df[col]) for term, col in self.vocabulary.items()}#token with its appearances

    def search(self, groups: list[list[str]], n: int = 10) -> list[tuple[str, float]]:
        size = len(self.chunk_ids)
        if size == 0 or n < 1:#nothing to search
            return []
        avgdl= self.lengths.mean()
        if avgdl == 0:#only empty chunks
            return []
        norm=self.k1 * (1 - self.b + self.b * self.lengths / avgdl)#normalize based on length and chatter
        scores = np.zeros(size)
        for group in groups:#groups counts as one
            cols=sorted({self.vocabulary[term] for term in group if term in self.vocabulary})#we ignore words not in the corpus
            if not cols:
                continue
            tf = np.asarray(self.matrix[:, cols].sum(axis=1)).ravel().astype(np.float64)# counts of the variants added
            df = np.count_nonzero(tf)#we count chunks with variants once each
            idf = math.log(1+(size-df+0.5)/(df+0.5))#rare words count more
            scores += idf * tf * (self.k1 + 1) / (tf + norm)
        hits = [(self.chunk_ids[i], float(scores[i])) for i in np.flatnonzero(scores > 0)]#we only hold the ones that scored
        hits.sort(key=lambda hit: (-hit[1], hit[0])) 
        return hits[:n]
