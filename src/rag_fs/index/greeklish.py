import re
from rag_fs.index.tokenizer import STOP_WORDS

GREEK_PAIRS = {"ου": "u", "αι": "e", "ει": "i", "οι": "i", "υι": "i", "αυ": "av", "ευ": "ev",
               "μπ": "b", "ντ": "d", "γκ": "g", "γγ": "g"}
GREEK_ONE = {
    "α": "a","β": "v","γ": "g","δ": "d","ε": "e","ζ": "z","η": "i","θ": "th","ι": "i","κ": "k","λ": "l",
    "μ": "m","ν": "n","ξ": "x","ο": "o","π": "p","ρ": "r","σ": "s","τ": "t","υ": "i","φ": "f","χ": "x",
    "ψ": "ps","ω": "o"
}
LATIN_PAIRS = {"th": ["th", "ti"], "ch": ["x"], "ks": ["x"], "ph": ["f"], "ou": ["u"], "ai": ["e","ai"],
               "ei": ["i","ei"], "oi": ["i","oi"], "ui": ["i"], "au": ["av"], "af": ["av", "af"], "eu": ["ev"],
               "ef": ["ev", "ef"], "ey": ["ev"], "ay": ["av"], "oo": ["u"], "mp": ["b"], "nt": ["d"], "gk": ["g"], "gg": ["g"]}
LATIN_ONE = {"b": ["b", "v"], "c": ["k"], "h": ["i", "x"], "u": ["u", "i"], "w": ["o"], "y": ["i","g"], "8": ["th"],"0":["th"],"3":["x"]}
MAX_KEYS=64#the number of different char tries 
KEEP = frozenset({"os", "meta", "pos", "ton", "tin","pros","ego","su","sas"})#english that shouldnt get mixed with greek
SHORT_FORMS={"gt":"γιατι","dld":"δηλαδη","nmz":"νομιζω","nmzw":"νομιζω","tpt":"τιποτα","tpta":"τιποτα","kt":"κατι","ksr":"ξερω","tn":"την","mn":"μην","sn":"σαν"}
GREEK = re.compile(r"[α-ω]")
LATIN_WORD = re.compile(r"[a-z038]*[a-z][a-z038]*")

class GreeklishLookup:
    vocabulary:dict[str,int]

    def __init__(self,vocabulary:dict[str,int]):
        self.vocabulary=vocabulary
        self.by_key={}
        for word in vocabulary:
            if is_greek(word):
                key=greek_key(word)
                self.by_key.setdefault(key, []).append(word)
        self.stop_keys=set()
        for word in STOP_WORDS:
            if is_greek(word):
                self.stop_keys.add(greek_key(word))

    def is_small(self,word)->bool:
        if word in SHORT_FORMS :
            return SHORT_FORMS[word] in STOP_WORDS
        if not is_latin(word) or word in KEEP:
            return False
        return bool(latin_keys(word) & self.stop_keys)

    def to_greek(self,word,limit=3)->list[str]:
        if word in SHORT_FORMS:
            return [SHORT_FORMS[word]]
        if not is_latin(word):
            return []
        found=set()
        for key in latin_keys(word):
            found.update(self.by_key.get(key,[]))
        ranked=sorted(found,key=lambda greek:(-self.vocabulary[greek],greek))#sort by freq and the alphabeticaly
        return ranked[:limit]
        
        

def is_greek(word:str)->bool:
    greek=re.search(GREEK,word)
    if greek is not None:
        return True
    return False

def is_latin(word:str)->bool:
    latin=re.fullmatch(LATIN_WORD,word)
    if latin is not None:
        return True
    return False

def single(key: str) -> str:
    return re.sub(r"(.)\1+", r"\1", key)

def greek_key(word: str) -> str:
    out, i = [], 0
    while i < len(word):
        if word[i:i + 2] in GREEK_PAIRS:
            out.append(GREEK_PAIRS[word[i:i + 2]])
            i += 2
        else:
            out.append(GREEK_ONE.get(word[i], word[i]))
            i += 1
    return single("".join(out))

def latin_keys(word: str) -> set[str]:
    keys, i = [""], 0
    while i < len(word):
        if word[i:i + 2] in LATIN_PAIRS:
            options, i = LATIN_PAIRS[word[i:i + 2]], i + 2
        else:
            options, i = LATIN_ONE.get(word[i], [word[i]]), i + 1
        keys = [k + o for k in keys for o in options][:MAX_KEYS]
    return {single(k) for k in keys}

def expand_query(tokens:list[str],lookup:GreeklishLookup)-> list[list[str]]:
    out=[]
    for token in tokens:
        if not is_latin(token):#already greek or num
            out.append([token])                    
            continue
        if lookup.is_small(token):#too small to care
            continue
        group=[]
        if token not in SHORT_FORMS:
            group.append(token)                   
        for greek in lookup.to_greek(token):
            if greek not in STOP_WORDS:
                group.append(greek)
        out.append(group)
    return out

    