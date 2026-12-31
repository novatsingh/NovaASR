"""Independent local evaluation of pinned public test files. Audio is the only model input."""
import sys, json, time, io, resource, argparse, hashlib
from pathlib import Path
import numpy as np, soundfile as sf, soxr, pyarrow.parquet as pq
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'leaderboard'/'novaasr'))
from novaasr_runtime import Engine
from normalizer import EnglishTextNormalizer, eval_utils, voice_arena_entity
norm=EnglishTextNormalizer()
def decode(src):
    x,sr=sf.read(src,dtype='float32',always_2d=True)
    x=x.mean(axis=1)
    return x if sr==16000 else soxr.resample(x,sr,16000,quality='HQ')
def rows(d,name):
    if name=='voice_code_bench':
        for r in list(map(json.loads,open(d/'vcb.jsonl')))[:16]:
            yield dict(id=r['audio_id'],text=r['transcripts']['acoustic']),decode(d/'vcb'/Path(r['file_name']).name)
    elif name=='earnings22_cleaned_aa_chunked':
        parents={r['id']:r['transcript'] for r in map(json.loads,open(d/'parent.jsonl'))}
        for row in map(json.loads,open(d/'chunk.jsonl')):
            row['text']=parents[row['parent_id']]
            yield row,decode(d/'earn'/Path(row['file_name']).name)
    else:
        for part in pq.ParquetFile(d/(name+'.parquet'),memory_map=True).iter_batches(batch_size=8,use_threads=False):
            for r in part.to_pylist():
                src=r.pop('audio')
                if name=='voicearena_entity':
                    from normalizer.entity_audio import decode as decode_entity
                    yield r,decode_entity(src)['array']
                else:yield r,decode(io.BytesIO(src['bytes']))
def evaluate(args,name):
    start=time.perf_counter()
    count,seen,empty=0,0,0
    duration,elapsed=0.,0.
    chunks={}
    with Engine(args.exe,args.weights) as m, open(args.out/(name+'.jsonl'),'x',encoding='utf8') as f:
        m.warmup()
        stack=[]
        def run():
            nonlocal count,empty,elapsed,duration
            if not stack:return
            audios=[a for _,a in stack]
            t=time.perf_counter()
            preds=m.transcribe(audios)
            dt=time.perf_counter()-t
            elapsed+=dt
            for (r,a),p in zip(stack,preds,strict=True):
                sec=len(a)/16000
                duration+=sec;count+=1;empty+=int(not p)
                entry=dict(audio_filepath=r['id'],text=r['text'],pred_text=p,duration=sec,time=dt/len(stack))
                if 'parent_id' in r:
                    key=r['parent_id']; ix=r['chunk_index']
                    chunks.setdefault(key,[r['text'],[]])[1].append((ix,p))
                    entry.update(parent_id=key,chunk_index=ix)
                if name=='voice_code_bench':entry.update(audio_id=r['id'],voice_code_bench_revision='bef2824f83ef1c796f3e79731a3b0741708730df')
                print(json.dumps(entry,ensure_ascii=False),file=f)
            stack.clear();f.flush()
            if count%64==0:print(name,count,round(elapsed,2),round(duration/elapsed,2),flush=True)
        for r,x in rows(args.data,name):
            seen+=1
            if norm(r['text']).strip() not in ('','ignore time segment in scoring'):
                stack.append((r,x))
                if len(stack)==args.batch:run()
        run()
    for text,group in chunks.values():
        assert [i for i,_ in sorted(group)]==list(range(len(group)))

    expected={'urgent2024':1000,'urgent2024_clean':1000,'voxpopuli_cleaned_aa':628,'earnings22_cleaned_aa_chunked':341}
    if name in expected:assert seen==expected[name]
    peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024
    if name not in expected: assert seen==(16 if name=='voice_code_bench' else 64)
    manifest=list(map(json.loads,open(args.out/(name+'.jsonl'))))
    extra={}
    if name=='voicearena_entity':
        entity=voice_arena_entity.score_manifest(manifest,voice_arena_entity.MAPS_DIR,num_workers=1)
        extra['entity_accuracy_pct']=entity['entity_accuracy']
        manifest=voice_arena_entity.map_normalize(manifest,voice_arena_entity.MAPS_DIR)
    merged=eval_utils.merge_chunked_manifest(manifest)
    scores=eval_utils.align_manifests([merged],num_workers=1)[0]
    n,s,d,i=(scores[k] for k in ['ref_len','sub','del','ins'])
    extra.update(scope='full' if name in expected else 'prefix',device='CPU',weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest())
    result=dict(dataset=name,rows=seen,scored_clips=count,scoring_units=len(chunks) or count,blank_predictions=empty,
       ref_words=n,substitutions=s,deletions=d,insertions=i,wer_pct=100*(s+d+i)/n,
       audio_seconds=duration,transcription_seconds=elapsed,rtfx=duration/elapsed,local_wall_s=time.perf_counter()-start,
       worker_peak_rss_mib=peak,**extra,
       raw_manifest_sha256=hashlib.sha256((args.out/(name+'.jsonl')).read_bytes()).hexdigest(),batch=args.batch)
    print(json.dumps(result),flush=True)
    (args.out/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name'); p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--exe',default=root/'build'/'novaasr',type=Path);p.add_argument('--weights',required=True,type=Path)
    p.add_argument('--batch',type=int,default=16)
    args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    evaluate(args,args.name)
