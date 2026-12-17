"""Offline regression checks for per-document hybrid ranking."""
from unittest.mock import patch
from grounding import PassageRanker
from core import Part

def embed(labels):
    return [[1.,0.] for _ in labels]

with patch('grounding.encoder',return_value=embed):
    for n in (12,100):
        parts=[Part(1,'Text',f'Item {i} cost estimate') for i in range(n)]
        parts.append(Part(2,'Text','Rare zircon shipment'))
        rank=PassageRanker(parts)
        question='Where is the zircon shipment?'
        first=rank.retrieve(question,parts[:3])
        assert first[0].page==2 and rank.new_vectors>0
        assert rank.retrieve(question,parts[:3])==first and rank.new_vectors==0
        assert not PassageRanker(parts).vectors
        assert rank.bm25('zircon').max()>rank.bm25('estimate').max()
print('Hybrid retrieval, session isolation and embedding reuse passed')
