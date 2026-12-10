def rrf(rankings:list[list[tuple[str, float]]],k=60,n=None):#n is the number of results
    if k<0 or (n is not None and n<0):
        raise ValueError("k and n must be 0 or more for reciprocal rank rusion")
    fusion={}
    for ranking in rankings:
        seen=set()
        for place,(chunk_id,_) in enumerate(ranking,start=1):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            fusion[chunk_id]=fusion.get(chunk_id,0)+1/(k+place)#if both have the same chunk we add them
    ranked=sorted(fusion.items(),key=lambda item:(-item[1],item[0]))
    if n is None:
        return ranked
    return ranked[:n]
    