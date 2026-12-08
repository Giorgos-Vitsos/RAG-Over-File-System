import pickle
from dataclasses import dataclass
from pathlib import Path
from rag_fs.index.keyword import KeywordIndex
from rag_fs.index.greeklish import GreeklishLookup,expand_query
from rag_fs.index.typos import TypoIndex
from rag_fs.index.tokenizer import TokenizerOptions,tokenize

VERSION=1

@dataclass
class SearchIndex:
    keyword:KeywordIndex
    lookup:GreeklishLookup
    typos:TypoIndex

    @classmethod
    def build(cls,chunks,options=TokenizerOptions(),workers=1):
        keyword=KeywordIndex.build(chunks,options,workers)
        freq=keyword.document_frequencies()
        greeklish=GreeklishLookup(freq)
        typos=TypoIndex(freq)
        return cls(keyword,greeklish,typos)

    def save(self,path:Path,source:str):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp=path.with_name(path.name+".temp")
        with temp.open("wb") as f:
            pickle.dump({"version": VERSION,"source": source},f)#source is the hash so we know if it changes
            pickle.dump(self,f)
        temp.replace(path)

    @classmethod
    def load(cls,path:Path,source:str):
        if not path.is_file():
            raise FileNotFoundError(f"{path} couldnt be located, run index first")
        index=None
        try:
            with path.open("rb") as f:
                label=pickle.load(f)
                if label=={"version": VERSION,"source": source}:#if the label doesnt match then we skip reading the big file
                    index=pickle.load(f)
        except Exception as e:
            raise ValueError("invalid index,run index again") from e
        if not isinstance(index,cls):
            raise ValueError("invalid index,run index again")
        return index

    def search(self,question,n:int=10):
        tokens=tokenize(question,self.keyword.options)
        expanded=expand_query(tokens,self.lookup,self.typos)
        return self.keyword.search(expanded,n)#n is the number of anwsers