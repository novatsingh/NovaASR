"""Fetch pinned public assets. Each large sample reads only shard zero, then retains its first 64 rows."""
import argparse, subprocess, json, hashlib, tempfile
from pathlib import Path
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
main='hf-audio/open-asr-leaderboard'
root='de79e57adf9983993bcc72586d7313460825f5eb'
vcb='besimple-ai/voice-code-bench','bef2824f83ef1c796f3e79731a3b0741708730df'
ec='ArtificialAnalysis/Earnings22-Cleaned-AA-chunked','27f7d0056d593231974a752ce03c1e965da69b3f'
sources={n:(main,root,n+'/test-00000-of-%05d.parquet'%k) for n,k in [
    ('urgent2024',1),('urgent2024_clean',1),('voxpopuli_cleaned_aa',1),('gigaspeech_cleaned',8),('ami_cleaned',3),('spgispeech',38)]}
sources['monsoon_en_in']=('VoiceArena/Monsoon_en_IN_test','bc1da7b42ef6e2853123c97bf6d22067e4802d11','data/test-00000-of-00004.parquet')
sources['voicearena_entity']=('VoiceArena/Entity_ASR_Dataset','7f6d570ae8d1650b6d4c68839416d6ec77711841','data/test-00000-of-00004.parquet')
samples={'monsoon_en_in','voicearena_entity','spgispeech','ami_cleaned','gigaspeech_cleaned'}
def download(dest,repo,pin,name):
    dest=Path(dest)
    if dest.exists():return
    dest.parent.mkdir(exist_ok=True,parents=True)
    url=f'https://huggingface.co/datasets/{repo}/resolve/{pin}/{name}'
    part=dest.with_suffix(dest.suffix+'.part')
    subprocess.run(['curl','--retry','3','--max-time','600','-fsSL',url,'-o',str(part)],check=True)
    part.replace(dest)
def fetch(d,name):
    if name in sources:
        final=d/(name+'.parquet')
        if final.exists():return
        if name in samples:
            with tempfile.TemporaryDirectory(dir=d) as td:
                p=Path(td)/'shard.parquet'
                download(p,*sources[name])
                q=pq.ParquetFile(p,memory_map=True)
                with pq.ParquetWriter(str(final)+'.partial',q.schema_arrow,compression='NONE',
                                      use_dictionary=False,write_batch_size=1) as o:
                    for i,b in enumerate(q.iter_batches(batch_size=2,use_threads=False)):
                        o.write_batch(b)
                        if i==31:break
                if pq.ParquetFile(str(final)+'.partial').metadata.num_rows!=64:
                    raise RuntimeError('Expected at least 64 examples')
                Path(str(final)+'.partial').replace(final)
        else: download(final,*sources[name])
        print(name, pq.ParquetFile(final).metadata.num_rows,flush=True)
    else:
        if name=='earnings22_cleaned_aa_chunked':
            download(d/'parent.jsonl','ArtificialAnalysis/Earnings22-Cleaned-AA','5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276','earnings22_cleaned_aa_v1.jsonl')
            download(d/'chunk.jsonl',*ec,'earnings22_cleaned_aa_chunked_v1.jsonl')
            repo,folder,meta,limit=ec,'earn','chunk.jsonl',341
        elif name=='voice_code_bench':
            download(d/'vcb.jsonl',*vcb,'data/metadata.jsonl')
            repo,folder,meta,limit=vcb,'vcb','vcb.jsonl',16
        else:raise ValueError(name)
        records=list(map(json.loads,(d/meta).read_text().splitlines()))[:limit]
        def one(row):
            f=Path(row['file_name']).name
            download(d/folder/f,*repo,('data/' if folder=='vcb' else '')+'audio/'+f)
        with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(one,records))
        print(name,len(records),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+');p.add_argument('--data',type=Path,required=True)
    a=p.parse_args();a.data.mkdir(exist_ok=True,parents=True)
    for key in a.names:fetch(a.data,key)
