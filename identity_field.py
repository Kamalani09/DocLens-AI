"""Local, uncached lookup for complete Aadhaar fields in the native text layer."""
import re
from core import Part
from layout import open_layout

def valid_uid(value):
    if not re.fullmatch(r'[2-9][0-9]{11}',value):
        return False
    # Verhoeff permutation and dihedral group multiplication.
    perm=(1,5,7,6,2,8,3,0,9,4)
    state=0
    for i,digit in enumerate(map(int,reversed(value))):
        for _ in range(i%8):
            digit=perm[digit]
        rotation=(state + (digit if state<5 else -digit))%5
        state=rotation+5*((state>=5) ^ (digit>=5))
    return state==0


def uid_question(q):
    return bool(re.search(r'\ba+dha+r\b',q,re.I) and
                re.search(r'\b(number|no|digits?|uid)\b',q,re.I)
                and not re.search(r'\b(phone|mobile|enrol+ment|virtual|vid)\b',q,re.I))


def uid_field(source):
    found={}
    with open_layout(source) as doc:
        for page in doc:
            text=page.get_text()
            if not re.search(r'\b(?:a+dha+r|uidai)\b',text,re.I):
                continue
            for line in text.splitlines():
                match=re.fullmatch(r'\s*(?:a+dha+r(?:\s*(?:number|no\.?))?\s*[:.-]?\s*)?([2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4})\s*',line,re.I)
                if match:
                    digits=re.sub('[ -]','',match[1])
                    if valid_uid(digits):
                        found.setdefault(digits,page.number+1)
    if len(found)!=1:
        return 'I could not verify a unique Aadhaar number. Check the original document.',[]
    digits,page=next(iter(found.items()))
    return digits,[Part(page,'Aadhaar','XXXX XXXX '+digits[-4:])]
