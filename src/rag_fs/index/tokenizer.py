from dataclasses import dataclass
import unicodedata
import re

STOP_WORDS = frozenset({
    "ο", "η", "το", "οι", "τα", "του", "τησ", "των", "τον", "την", "τουσ", "τισ",
    "στο", "στη", "στην", "στον", "στα", "στουσ", "στισ", "στου", "στησ",
    "ενασ", "μια", "μιασ", "ενα", "ενοσ", "και", "κι", "να", "θα", "δεν", "μη",
    "μην", "με", "σε", "απο", "για", "προσ", "μετα", "κατα", "χωρισ", "οτι",
    "πωσ", "που", "ποιοσ", "ποια", "ποιο", "ποιεσ", "ποιοι", "τι", "ειναι",
    "ειμαι", "ηταν", "εχει", "εχω", "μου", "σου", "μασ", "σασ", "αυτο","κατι",
    "αυτοσ", "αυτη", "αυτα", "αυτεσ", "αυτοι", "εγω", "εσυ", "εμεισ","τιποτα",
    "εσεισ", "αλλα", "ομωσ", "αν", "λεει", "λενε","γιατι","δηλαδη","σαν",
    "the", "a", "an", "of", "to", "on", "at", "are", "was", "were", "be",
    "been", "how", "what", "which", "who", "why", "when", "my", "me", "i",
    "you", "your", "does", "did", "can", "could", "about", "please", "tell",
    "show"
})
OUTER=re.compile(r"[./\\:@]")
INNER=re.compile(r"[-_]") 
COMPOUND=re.compile(r"\w+(?:(?::\\|://|[-./\\:@])\w+)*")

@dataclass(frozen=True)
class TokenizerOptions:
    stop_words:bool=True

def strip_accents(text:str)->str:
    normalized=unicodedata.normalize("NFKD", text)
    output=[]
    for c in normalized:
        if unicodedata.combining(c)==0:#not combining
            output.append(c)
    return "".join(output)

def normalize(text:str)->str:
    return strip_accents(text).lower().replace("ς","σ")

def camel_parts(piece:str)->list[str]:
    prev=None
    cur=None
    cuts=[0]
    pieces=[]
    for i,c in enumerate(piece):
        cur=c
        if prev is None:
            prev=cur
            continue
        if (prev.islower() and cur.isupper()) or (prev.isupper() and cur.isupper() and i+1<len(piece) and piece[i+1].islower()):#change between upper and lower
            cuts.append(i)
        prev=cur
    cuts.append(len(piece))
    for i in range(len(cuts)-1):
        pieces.append(piece[cuts[i]:cuts[i+1]])
    return pieces

def digit_parts(part:str)->list[str]:
    parts=[]
    cuts=[0]
    for i,c in enumerate(part):
        if (c.isdigit() and i+1<len(part) and not part[i+1].isdigit()) or (not c.isdigit() and i+1<len(part) and part[i+1].isdigit()):#we hace switch between digit and char
            cuts.append(i+1)
    cuts.append(len(part))
    for i in range(len(cuts)-1):
        parts.append(part[cuts[i]:cuts[i+1]])
    if len(parts)==2:
        return parts
    else:
        return [part]

def compound_tokens(c):
    out=[c]#the normal is always in
    if "." in c:
        out.append(c[:c.rindex(".")])#without extension
    for seg in OUTER.split(c):
        if not seg:
            continue
        out.append(seg)
        pieces=[]
        for piece in INNER.split(seg):
            if piece:
                pieces.append(piece)
        if INNER.search(seg):
            out.append("".join(pieces))
        for piece in pieces:
            out.append(piece)
            for part in camel_parts(piece):
                out.append(part)
                out.extend(digit_parts(part))#because it already returns list
    return out

def tokenize(text:str,options:TokenizerOptions=TokenizerOptions())->list[str]:
    result=[]
    for match in COMPOUND.finditer(strip_accents(text)):
        tokens={}                                
        for token in compound_tokens(match.group()):#we get all forms
            token=token.lower().replace("ς","σ")
            if not any(ch.isalnum() for ch in token):
                continue                           
            if options.stop_words and token in STOP_WORDS:
                continue
            tokens[token]=None
        result.extend(tokens)
    return result