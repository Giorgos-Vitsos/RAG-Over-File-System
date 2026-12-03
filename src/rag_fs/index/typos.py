import re
import zlib
import numpy as np
from rag_fs.index.tokenizer import STOP_WORDS

PREFIX = 7#the number of char we check 
PLAIN = re.compile(r"[^\W\d_]+")

def max_distance(word)->int:
    if len(word)<3:
        return 0
    elif len(word)<6:
        return 1
    else:
        return 2

def osa_distance(a,b,limit)->int:
    d=abs(len(a)-len(b))
    if d>limit:
        return limit+1
    prev=list(range(len(b)+1))
    prev2=prev
    for i in range(1,len(a)+1):#for each letter in a
        cur=[i]+[0]*len(b)
        best=i
        for j in range(1,len(b)+1):#b letter in j-1
            if a[i-1]==b[j-1]:
                cost=0
            else:
                cost=1
            value=min(prev[j]+1,cur[j-1]+1,prev[j-1]+cost)#each is a cost, 1=delete,2=insert,3=change
            if i>1 and j>1 and a[i-1]==b[j-2] and a[i-2]==b[j-1]:#swap
                value=min(value,prev2[j-2]+1)
            cur[j]=value
            best=min(best,value)
        if best>limit:
            return limit+1
        prev2,prev=prev,cur
    return min(prev[len(b)],limit+1)

def deletions(word,k)->set[str]:
    out={word}
    frontier={word}
    if k<1:
        return {word}
    if not word:
        return {""}
    for _ in range(k):
        nxt=set()
        for s in frontier:
            for i in range(len(s)):
                nxt.add(s[:i]+s[i+1:])#we skip the current character
        out.update(nxt)
        frontier=nxt
    return out

def stable_hash(text)->int:
    data=text.encode("utf-8")
    crc32=zlib.crc32(data)
    adler32=zlib.adler32(data)
    return (crc32<<32)|adler32#we combine them so we dont have as many overlaps

class TypoIndex:
    def __init__(self,vocabulary,min_df=1,distance=max_distance):
        self.words=[]
        self.vocabulary=vocabulary
        self.distance=distance
        for word,df in vocabulary.items():
            if PLAIN.fullmatch(word) and df>=min_df and word not in STOP_WORDS:
                self.words.append(word)
        keys=[]
        owners=[]
        for i,w in enumerate(self.words):
            for d in deletions(w[:PREFIX],distance(w)):
                keys.append(stable_hash(d))
                owners.append(i)
        keys=np.array(keys,dtype=np.uint64)
        owners=np.array(owners,dtype=np.int32)
        order=np.argsort(keys,kind="stable")
        self.keys=keys[order]
        self.owners=owners[order]

    def near(self,word,limit:int|None=3)->list[str]:
        if word in self.vocabulary or not PLAIN.fullmatch(word) or self.distance(word)==0:#no reason or no way to check
            return []
        hashes=[]
        for d in deletions(word[:PREFIX],self.distance(word)):
            hashes.append(stable_hash(d))
        hashes=np.array(hashes,dtype=np.uint64)
        lo=np.searchsorted(self.keys,hashes,side="left")#the location it first appears
        hi=np.searchsorted(self.keys,hashes,side="right")#the location after it last apears so we can make a space
        candidates=set()
        for (a,b) in zip(lo,hi):
            candidates.update(self.owners[a:b].tolist())
        found=[]
        for i in candidates:
            w=self.words[i]
            d=osa_distance(word,w,self.distance(word))#we check the true match score
            if d<=self.distance(word):
                found.append((d,-self.vocabulary[w],w))
        found.sort()
        out=[]
        for i in found:
            out.append(i[2])
        if limit is None:
            return out
        else:
            return out[:limit]


