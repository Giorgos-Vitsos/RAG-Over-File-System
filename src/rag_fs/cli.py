from pathlib import Path
from collections import Counter
import argparse
import sys
from rag_fs.config import ChunkingConfig,Config,CorpusConfig,load_config
from rag_fs.ingest.file_scanner import ScannerResult,file_sha256,scan
from rag_fs.ingest.snapshot import build_snapshot,compare_snapshot,read_snapshot,write_snapshot
from rag_fs.models import Document,save_jsonl,load_jsonl,Chunk
from rag_fs.index.store import SearchIndex
from rag_fs.logs import show_warnings
import json
import random
import time

STATUSES=["ok","ocr","empty","failed","unsupported"]

def main(argv:list[str]|None=None):
    show_warnings()
    parser=argparse.ArgumentParser(description="RAG over a local file system")
    commands=parser.add_subparsers(dest="command",required=True)
    scan_cmd=commands.add_parser("scan",help="report what the file scanner finds")
    scan_cmd.add_argument("roots",nargs="+",type=Path)
    scan_cmd.add_argument("--max-mb",type=int,default=CorpusConfig.max_file_size_mb)
    ingest_cmd=commands.add_parser("ingest",help="read the corpus into documents")
    ingest_cmd.add_argument("config",type=Path)
    ingest_cmd.add_argument("--rebuild",nargs="*",metavar="EXT",help="read these extensions again, or everything without any")
    show_cmd=commands.add_parser("show",help="show the parsed text")
    show_cmd.add_argument("config",type=Path)
    show_cmd.add_argument("file",nargs="?",default=None)
    show_cmd.add_argument("--status",choices=STATUSES)
    show_cmd.add_argument("--quality",action="store_true",default=False)
    show_cmd.add_argument("--chunks",action="store_true",default=False)
    chunk_cmd=commands.add_parser("chunk", help="chunks the parsed data")
    chunk_cmd.add_argument("config",type=Path)
    chunk_cmd.add_argument("--sample",type=int,metavar="N",help="returns samples of the chunking")
    freeze_cmd=commands.add_parser("freeze",help="save the list of corpus files and their hashes")
    freeze_cmd.add_argument("config",type=Path)
    freeze_cmd.add_argument("--force",action="store_true",default=False,help="replace a snapshot that exists")
    verify_cmd=commands.add_parser("verify",help="check the corpus against the snapshot")
    verify_cmd.add_argument("config",type=Path)
    verify_cmd.add_argument("--list",action="store_true",default=False,help="also print which files changed")
    index_cmd=commands.add_parser("index",help="build the search index from the chunks")
    index_cmd.add_argument("config",type=Path)
    embed_cmd=commands.add_parser("embed",help="make the vectors of the chunks for the dense search")
    embed_cmd.add_argument("config",type=Path)
    search_cmd=commands.add_parser("search",help="find the chunks that match a question")
    search_cmd.add_argument("config",type=Path)
    search_cmd.add_argument("question",nargs="*")
    search_cmd.add_argument("-n",type=int,default=10,help="how many results")
    search_cmd.add_argument("--text",action="store_true",default=False,help="also print the text of each result")
    search_cmd.add_argument("--mode",choices=["bm25","dense","hybrid"],default=None,help="without it, the retriever of the yaml")

    args=parser.parse_args(argv)
    if args.command=="scan":
        run_scan(args)
    elif args.command=="ingest":
        run_ingest(args,parser)
    elif args.command=="show":
        run_show(args,parser)
    elif args.command=="chunk":
        run_chunk(args,parser)
    elif args.command=="freeze":
        run_freeze(args,parser)
    elif args.command=="verify":
        run_verify(args,parser)
    elif args.command=="index":
        run_index(args,parser)
    elif args.command=="embed":
        run_embed(args,parser)
    elif args.command=="search":
        run_search(args,parser)

def run_show(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from rag_fs.ingest.quality import quality_reasons
    config=load_config(args.config)
    if sum([args.file is not None,args.status is not None,args.quality])!=1:
        parser.error("Wrong number of arguments give one of: a file, --status, --quality")
    if args.chunks and args.file is None:
        parser.error("--chunks needs a file")
    out=Path(config.ingest.documents)
    if not out.is_file():
        parser.error("No parsed text, run ingestion first")
    docs=load_jsonl(Document,out)
    if args.status is not None:
        paths=[]
        for doc in docs:
            if doc.parse_status==args.status:
                paths.append(str(doc.file_path))
        for path in sorted(paths):#all with the status asked
            print(path)
    elif args.quality:
        for doc in sorted(docs,key=lambda d: str(d.file_path)):
            reasons=quality_reasons(doc)
            if reasons:
                print(f"{doc.file_path}: {', '.join(reasons)}")
    else:
        found=[]
        for doc in docs:
            if str(doc.file_path)==args.file or doc.file_path.name==args.file:
                found.append(doc)
        if not found:
            parser.error(f"No {args.file} was found in the parsed files")
        for doc in found:
            if args.chunks:
                print_chunks(doc,config.chunking)
            else:
                print_doc(doc)

def print_doc(doc:Document)->None:
    from rag_fs.ingest.quality import quality_reasons
    text=doc.raw_text
    print(f"{doc.file_path}    ({doc.root_id})")
    print()
    print(f"status:{doc.parse_status}    type:{doc.content_type}    len:{len(text)}")
    reasons=quality_reasons(doc)
    if reasons:
        print(f"quality:{', '.join(reasons)}")
    print()
    print(text)

def run_freeze(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    config=load_config(args.config)
    if not config.corpus.roots:
        parser.error("The config has no corpus roots")
    snapshot=build_snapshot(scan(config.corpus).files)
    path=Path(config.ingest.snapshot)
    try:
        write_snapshot(snapshot,path,force=args.force)
    except FileExistsError:
        parser.error(f"{path} exists, the corpus is already frozen; use --force to replace it")
    print(f"Froze {snapshot['count']} files in {path}")
    print(f"digest {snapshot['digest']}")

def run_verify(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    config=load_config(args.config)
    path=Path(config.ingest.snapshot)
    if not path.is_file():
        parser.error(f"No snapshot in {path}, run freeze first")
    try:
        snapshot=read_snapshot(path)
    except ValueError as e:
        parser.error(str(e))
    diff=compare_snapshot(snapshot,scan(config.corpus).files)
    if diff.ok:
        print(f"Same as the snapshot: {snapshot['count']} files, digest {snapshot['digest']}")
        return
    print(f"Changed since the snapshot ({snapshot['count']} files, digest {snapshot['digest']}):")
    print(f"added {len(diff.added)}, removed {len(diff.removed)}, changed {len(diff.changed)}")
    if args.list:
        for kind,keys in (("added",diff.added),("removed",diff.removed),("changed",diff.changed)):
            for root_id,rel in keys:
                print(f"{kind}: {root_id}/{rel}")
    sys.exit(1)

def run_scan(args:argparse.Namespace)->None:
    roots=[]
    for r in args.roots:
        roots.append(r.expanduser().resolve())
    config=CorpusConfig(roots=roots,max_file_size_mb=args.max_mb)
    result=scan(config)
    print(f"Scanned {len(roots)} roots")
    print()
    print_results(result)

def run_ingest(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from rag_fs.ingest.cache import drop_cached,open_cache,load_manifest,save_manifest#slow imports, so only when needed
    from rag_fs.ingest.pipeline import read_files
    config=load_config(args.config)
    if not config.corpus.roots:
        parser.error("The config has no corpus roots")
    db=open_cache(Path(config.ingest.cache))
    if args.rebuild is not None:#if we have rebuild command
        if args.rebuild:
            exts=[]
            for text in args.rebuild:
                exts.append(ext_of(text))
            drop_cached(db,exts)
        else:#without extensions we rebuild everything
            drop_cached(db,None)
    result=scan(config.corpus,load_manifest(db))
    save_manifest(db,result.files)
    inner_ignored=[]#ignored inside archives
    docs=read_files(result.files,config.corpus,config.ocr,db,config.ingest.workers,show_progress,inner_ignored)
    print(file=sys.stderr)#ends the progress line
    out=Path(config.ingest.documents)
    out.parent.mkdir(parents=True,exist_ok=True)
    save_jsonl(docs,out)
    print_summary(docs,ScannerResult(result.files,result.ignored+inner_ignored))

def run_chunk(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from rag_fs.ingest.chunker import chunk_doc,length_stats
    config=load_config(args.config)
    if args.sample is not None:
        if args.sample<1:
            parser.error("Sample should be at least 1")
    documents=Path(config.ingest.documents)
    if not documents.is_file():
        parser.error("No parsed texts, run ingestion first")
    docs=load_jsonl(Document,documents)
    chunks=[]
    for doc in docs:#for each parsed file we chunk it
        chunks.extend(chunk_doc(doc,config.chunking))
    out=Path(config.chunking.chunks_dir)#the folder where we save the chunks
    out.mkdir(parents=True,exist_ok=True)
    name=f"chunks-{config.chunking.strategy}"#different name for different strategies
    save_jsonl(chunks,out/f"{name}.jsonl")
    by_type={}
    for chunk in chunks:
        kind=chunk.content_type
        if kind not in by_type:
            by_type[kind]=[]
        by_type[kind].append(chunk)
    stats={
        "strategy": config.chunking.strategy,
        "settings": {"narrative_words": config.chunking.narrative_words, "overlap": config.chunking.overlap, "tabular_rows": config.chunking.tabular_rows},
        "documents": len(docs),
        "all": length_stats(chunks),
        "by_type": {},
    }
    for kind in sorted(by_type):
        stats["by_type"][kind]=length_stats(by_type[kind])
    (out/f"{name}.stats.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Chunks {len(chunks)} from {len(docs)} documents ({config.chunking.strategy})")
    print()
    for kind in sorted(by_type):
        print(stats_line(kind,stats["by_type"][kind]))
    print(stats_line("all",stats["all"]))
    if args.sample is not None:
        print_sample(by_type,args.sample,config.seed)

def vectors_path_helper(config:Config):
    return Path(config.index.folder)/f"vectors-{config.chunking.strategy}.pkl"#different path for each strategy

def find_paths(config:Config,parser:argparse.ArgumentParser)->tuple[Path,Path]:
    strategy=config.chunking.strategy#each strategy has its own files
    chunks_path=Path(config.chunking.chunks_dir)/f"chunks-{strategy}.jsonl"
    index_path=Path(config.index.folder)/f"index-{strategy}.pkl"
    if not chunks_path.is_file():
        parser.error("no chunks, run chunk first")
    return chunks_path,index_path

def run_index(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    config=load_config(args.config)
    chunks_path,index_path=find_paths(config,parser)
    start=time.perf_counter()
    source=file_sha256(chunks_path)#so later we know if the chunks changed
    chunks=load_jsonl(Chunk,chunks_path)
    index=SearchIndex.build(chunks,workers=config.ingest.workers)
    index.save(index_path,source)
    seconds=time.perf_counter()-start
    words=len(index.keyword.vocabulary)
    print(f"Indexed {len(chunks)} chunks, {words} words ({config.chunking.strategy}) in {seconds:.1f} s")

def run_embed(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    from rag_fs.index.embedder import Embedder,ModelNotDownloaded
    from rag_fs.index.vector_cache import VectorCache,embed_all,signature
    from rag_fs.index.vectors import VectorIndex

    config=load_config(args.config)
    chunks_path,_=find_paths(config,parser)
    vectors_path=vectors_path_helper(config)
    start=time.perf_counter()
    source=file_sha256(chunks_path)
    chunks=load_jsonl(Chunk,chunks_path)
    try:
        embedder=Embedder(config.models)
    except ModelNotDownloaded as e:
        parser.error(f"the model {e.model} is not downloaded")
    cache=VectorCache(Path(config.index.vector_cache))
    try:
        before=len(cache)
        vectors=embed_all(embedder,cache,[chunk.index_text for chunk in chunks],progress=show_embed_progress)
        new=len(cache)-before
    finally:
        cache.close()
    print(file=sys.stderr)
    index=VectorIndex.build(chunks,vectors)
    index.save(vectors_path,source,signature(embedder.profile))
    seconds=time.perf_counter()-start
    print(f"Embedded {len(chunks)} chunks, {new} new, with {embedder.profile.name} ({config.chunking.strategy}) in {seconds:.1f} s")

def show_embed_progress(done:int,total:int)->None:
    print(f"\r\033[Kembedded {done}/{total} chunks",end="",file=sys.stderr,flush=True)

def run_search(args:argparse.Namespace,parser:argparse.ArgumentParser)->None:
    config=load_config(args.config)
    question=" ".join(" ".join(args.question).split())#cleans up the question
    if args.question and not question:
        parser.error("give a question")
    if args.n<1:
        parser.error("-n should be at least 1")

    from dataclasses import replace
    from rag_fs.retrieve.retriever import MODES,Retriever

    if args.mode is not None:
        mode=args.mode
    else:
        mode=config.retrieval.retriever
    if mode not in MODES:
        parser.error(f"unknown mode {mode} in retrieval.retriever, use one of {', '.join(MODES)}")
    chunks_path,index_path=find_paths(config,parser)
    vectors_path=vectors_path_helper(config)
    if mode!="bm25" and not vectors_path.is_file():#cant find vectors so we error before loading to save time
        parser.error(f"file {vectors_path} cannot be found, try run embed first")
    start=time.perf_counter()
    source=file_sha256(chunks_path)
    try:
        index=SearchIndex.load(index_path,source)
    except (FileNotFoundError,ValueError) as e:
        parser.error(str(e))
    vectors,embedder=None,None#bm25 dont need them
    if mode!="bm25":
        vectors,embedder=load_dense(config,parser,vectors_path,source)#load only if needed
    retrieval=replace(config.retrieval,pool_size=max(config.retrieval.pool_size,args.n),top_k=args.n)
    retriever=Retriever(retrieval,index,vectors,embedder)
    seconds=time.perf_counter()-start
    texts={}
    if args.text:
        for chunk in load_jsonl(Chunk,chunks_path):
            texts[chunk.chunk_id]=chunk.index_text#we make a dict with the text related to the chunk
    print(f"load {seconds*1000:.0f} ms")
    if question:#one question and we stop
        answer(retriever,mode,question,texts,config.index.query_log)
        return
    print("ctrl+d to stop")
    try:
        while True:#stays loaded for all
            question=" ".join(input("> ").split())
            if question:
                answer(retriever,mode,question,texts,config.index.query_log)
    except (EOFError,KeyboardInterrupt):
        print()

def load_dense(config,parser,vectors_file,source):#loads vectors and models
    from rag_fs.index.embedder import Embedder,ModelNotDownloaded
    from rag_fs.index.vector_cache import signature
    from rag_fs.index.vectors import VectorIndex

    try:
        embedder=Embedder(config.models)#loads the dense model
    except ModelNotDownloaded as e:
        parser.error(str(e))
    try:
        vectors=VectorIndex.load(vectors_file,source,signature(embedder.profile))#loads the vectors
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))
    return vectors,embedder

def answer(retriever,mode:str,question:str,texts:dict[str,str],query_log:str)->None:
    from rag_fs.retrieve.retriever import rank_files

    result=retriever.search(question,mode)
    log_question(question,query_log)#for testing dont forget to stop writing on final product
    if not result.final:
        print("No results")
    for place,hit in enumerate(result.final,start=1):
        if mode=="hybrid":
            print(f"{place}. {hit.score:.4f} {hit.chunk_id}  [B{hit.bm25_rank or '-'} D{hit.dense_rank or '-'}]")
        else:
            print(f"{place}. {hit.score:.3f} {hit.chunk_id}")
        if texts:
            print(texts[hit.chunk_id])
            print()
    if result.final:
        print("files: "+", ".join(path.as_posix() for path in rank_files(result.final)))
    stages=", ".join(f"{name} {ms:.1f}" for name,ms in result.timings.items() if name!="total")
    print(f"search {result.timings['total']:.1f} ms ({stages})")

def log_question(question:str,path:str)->None:
    if not path:#no log
        return
    out=Path(path).expanduser()
    out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,"a",encoding="utf-8") as f:
        f.write(question+"\n")

def stats_line(name:str,stats:dict)->str:
    words=stats["words"]
    chars=stats["chars"]
    return (f"{name}: {stats['chunks']} chunks, {stats['empty']} empty, "
            f"words {words['mean']:.1f}/{words['median']:.1f}/{words['p90']}, chars {chars['mean']:.1f}/{chars['median']:.1f}/{chars['p90']}")
    
def print_sample(by_type:dict[str,list[Chunk]],sample:int,seed:int)->None:
    for kind in sorted(by_type):
        not_empty=[]
        for c in by_type[kind]:
            if c.text:#only chunks with text, the empty ones have nothing to check
                not_empty.append(c)
        if not not_empty:#none of this type
            continue
        winner=random.Random(seed).sample(not_empty,min(sample,len(not_empty)))
        print()
        print(f"=== {kind}: {len(winner)} of {len(not_empty)} ===")
        for c in winner:
            print_chunk(c)

def print_chunks(doc:Document,chunking:ChunkingConfig)->None:
    from rag_fs.ingest.chunker import chunk_doc
    chunks=chunk_doc(doc,chunking)
    print(f"{doc.file_path}    ({doc.root_id})")
    print()
    print(f"chunks {len(chunks)} ({chunking.strategy})")
    print()
    for c in chunks:
        print_chunk(c)

def print_chunk(chunk:Chunk)->None:
    print(f"--- {chunk.chunk_id}")
    print(chunk.index_text)
    print()            

def ext_of(text:str)->str:
    text=text.lower()
    if not text.startswith("."):
        text="."+text
    return text

def show_progress(done:int,total:int,where:str="")->None:#where: the archive whose files are read, empty for the corpus
    inside=f" in {where}" if where else ""
    print(f"\r\033[Kread {done}/{total} files{inside}",end="",file=sys.stderr,flush=True)

def print_summary(docs:list[Document],result:ScannerResult)->None:
    statuses=Counter()
    by_ext={}
    for doc in docs:
        statuses[doc.parse_status]+=1
        ext=doc.ext or "(none)"
        if ext not in by_ext:
            by_ext[ext]=Counter()
        by_ext[ext][doc.parse_status]+=1
    print(f"Documents {len(docs)}")
    for status in STATUSES:
        if statuses[status]>0:
            print(f"{status} {statuses[status]}")
    print()
    for ext,counts in sorted(by_ext.items(),key=lambda item: -sum(item[1].values())):#most documents first
        parts=[]
        for status in STATUSES:
            if counts[status]>0:
                parts.append(f"{status} {counts[status]}")
        print(ext+" "+", ".join(parts))
    print()
    print(f"Ignored {len(result.ignored)}")
    for reason,count in count_ignored_by_reason(result).most_common():
        print(f"{reason} {count}")

def print_results(result: ScannerResult):
    total_bytes=0
    for f in result.files:
        total_bytes+=f.size
    print(f"Found {len(result.files)} files ({human_readable_bytes(total_bytes)})")
    file_count=count_by_extension(result)
    for file_type,count in file_count.most_common():
        print(f"{file_type} \t {count}")
    print()
    print(f"Ignored files {len(result.ignored)}")
    ignore_count=count_ignored_by_reason(result)
    for reason,count in ignore_count.most_common():
        print(f"{reason} \t {count}")

def count_by_extension(result: ScannerResult)->Counter:
    file_count=Counter()
    for file in result.files:
        file_type=file.rel_path.suffix.lower()
        if file_type=="":
            file_type="(none)"
        file_count[file_type]+=1
    return file_count

def count_ignored_by_reason(result: ScannerResult)->Counter:
    ignore_count=Counter()
    for file in result.ignored:
        ignore_count[file[1]]+=1
    return ignore_count

def human_readable_bytes(size: int)->str:
    num=size
    unit=["B","KB","MB","GB","TB"]
    loop_count=0
    while num>=1024 and loop_count<len(unit)-1:
        num/=1024
        loop_count+=1
    return f"{num:.1f} {unit[loop_count]}"

if __name__ == "__main__":
    main()