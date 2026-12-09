import re
from rag_fs.index.tokenizer import STOP_WORDS,normalize
from rag_fs.index.typos import TypoIndex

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
NEAR_KEY_LENGTH = 6#the number of chars we need to search
KEEP = frozenset({"os", "meta", "pos", "ton", "tin","pros","ego","su","sas"})#english that shouldnt get mixed with greek
SHORT_FORMS={"gt":"γιατι","dld":"δηλαδη","nmz":"νομιζω","nmzw":"νομιζω","tpt":"τιποτα","tpta":"τιποτα","kt":"κατι","ksr":"ξερω","tn":"την","mn":"μην","sn":"σαν"}
GREEK = re.compile(r"[α-ω]")
LATIN_WORD = re.compile(r"[a-z038]*[a-z][a-z038]*")
EDGES = re.compile(r"^\W+|\W+$")

class GreeklishLookup:
    vocabulary:dict[str,int]
    near_keys: TypoIndex | None

    def __init__(self,vocabulary:dict[str,int],near:bool=True):
        self.vocabulary=vocabulary
        self.by_key={}
        key_df={}
        for word in vocabulary:
            if is_greek(word):
                key=greek_key(word)
                self.by_key.setdefault(key, []).append(word)
                key_df[key]=max(key_df.get(key,0),vocabulary[word])
        self.stop_keys=set()
        if near:
            self.near_keys=TypoIndex(key_df,distance=near_key_distance)
        else:
            self.near_keys=None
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
        if not found and self.near_keys is not None:
            for key in latin_keys(word):
                for near_key in self.near_keys.near(key,limit=None):
                    found.update(self.by_key[near_key])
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

def expand_query(tokens:list[str],lookup:GreeklishLookup,typos:TypoIndex|None=None)-> list[list[str]]:
    out=[]
    for token in tokens:
        if not is_latin(token):#already greek or num
            group=[token]
            if typos is not None:
                group.extend(typos.near(token))
            out.append(group)                    
            continue
        if lookup.is_small(token):#too small to care
            continue
        group=[]
        if token not in SHORT_FORMS:
            group.append(token)
        greek=[]                   
        for g in lookup.to_greek(token):
            if g not in STOP_WORDS:
                greek.append(g)
        group.extend(greek)
        if not greek and typos is not None:
            group.extend(typos.near(token))
        out.append(group)
    return out

def near_key_distance(key)->int:
    if len(key)>=NEAR_KEY_LENGTH:
        return 1
    else:
        return 0

def final_sigma(word:str)->str:
    if word.endswith("σ"):
        word=word[:-1]+"ς"
    return word

def greek_question(question:str,lookup: GreeklishLookup)->str:
    out=[]
    changed_flag=False
    for part in question.split():
        word=EDGES.sub("",normalize(part))
        if not is_latin(word):#greek
            out.append(part)#we keep the original to not lose data
        elif word in SHORT_FORMS and SHORT_FORMS[word] not in STOP_WORDS:#abreviation
            out.append(SHORT_FORMS[word])
            changed_flag=True
        elif lookup.is_small(word):
            out.append(None)
        else:
            similars=lookup.to_greek(word)
            keep=[]
            for similar in similars:
                if similar not in STOP_WORDS:
                    keep.append(similar)
            if keep and lookup.vocabulary.get(keep[0],0)>lookup.vocabulary.get(word,0):#the greek is most known that the english 
                out.append(final_sigma(keep[0]))
                changed_flag=True
            else:
                out.append(part)
    if not changed_flag:
        return question
    final_out=[]
    for i in out:
        if i is not None:
            final_out.append(i)
    return " ".join(final_out)
