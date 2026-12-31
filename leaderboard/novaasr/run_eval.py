"""Open ASR English adapter for NovaASR 1.5. Use inside the pinned leaderboard checkout."""
import argparse, hashlib, os, sys, time
from pathlib import Path
import numpy as np
from huggingface_hub import hf_hub_download
from normalizer import data_utils, entity_audio, voice_code_bench, eval_utils
from novaasr_runtime import Engine

HASH='a7547163b706ce8535683efa7ed765bf3013052cfeaee57ed7b609bef9c2bbb3'
def verify(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    if h.hexdigest()!=HASH:raise ValueError('Checkpoint mismatch')
    return p

def main(args):
    weights=verify(args.weights or hf_hub_download(args.model_id,'novaasr-q8.bin',revision=args.revision))
    if not 1<=args.batch_size<=64:raise ValueError('Use a batch size of 1–64')
    vcb=voice_code_bench.is_voice_code_bench(args.dataset_path)
    chunked=data_utils.is_chunked_dataset(args.dataset_path)
    data=data_utils.load_data(args)
    if args.max_eval_samples>0:
        if chunked:raise ValueError('Chunked data needs every chunk for session scoring')
        data=data.take(args.max_eval_samples) if args.streaming else data.select(range(min(len(data),args.max_eval_samples)))
    data=data_utils.prepare_data(data,sampling_rate=16000,normalize_text=not vcb)
    data=entity_audio.prepare(data,args.dataset_path)
    keys=voice_code_bench.MANIFEST_KEYS if vcb else data_utils.CHUNK_METADATA_KEYS if chunked else []
    extra={k:[] for k in keys}
    lengths,times,ids,refs,preds=[],[],[],[],[]
    with Engine(args.exe,weights) as m:
        m.warmup()
        for batch in data.iter(batch_size=args.batch_size):
            clips=[entity_audio.decode(a) for a in batch['audio']]
            if any(c['sampling_rate']!=16000 for c in clips):raise ValueError('Expected 16 kHz')
            xs=[np.asarray(c['array'],dtype=np.float32) for c in clips]
            n=len(xs)
            start=time.perf_counter()
            texts=m.transcribe(xs)
            dt=time.perf_counter()-start
            if len(texts)!=n:raise RuntimeError('Missing prediction')
            lengths.extend(len(x)/16000 for x in xs)
            times.extend([dt/n]*n)
            preds.extend(texts)
            refs.extend(batch['original_text'])
            batch['audio']=clips
            ids.extend(data_utils.extract_audio_filepaths_from_batch(batch,n))
            for key in keys:extra[key].extend(batch[key])
            if len(preds)%512==0:print('Clips:',len(preds),flush=True)
    if not preds:raise RuntimeError('Empty dataset')
    path=data_utils.write_manifest(refs,preds,args.model_id,args.dataset_path,args.dataset or '',args.split,
          audio_length=lengths,transcription_time=times,audio_filepaths=ids,extra_fields=extra)
    print('Raw manifest:',path,'RTFx:',sum(lengths)/sum(times))
    if args.dataset_path!=entity_audio.DATASET:
        print('WER and counts:',eval_utils.score_manifest(eval_utils.read_manifest(path),num_workers=1))
    else:print('Run official entity scoring with the maps in the checkout.')
    return path

def parse():
    p=argparse.ArgumentParser()
    p.add_argument('--model_id',required=True)
    p.add_argument('--revision',required=True)
    p.add_argument('--weights',type=Path,help='Offline verification only')
    p.add_argument('--exe',default='/opt/novaasr/novaasr-cuda')
    p.add_argument('--language',choices=['en'],default='en')
    p.add_argument('--dataset_path',default='hf-audio/open-asr-leaderboard')
    p.add_argument('--dataset_revision',required=True)
    p.add_argument('--dataset',default='')
    p.add_argument('--split',default='test')
    p.add_argument('--batch_size',type=int,default=64)
    p.add_argument('--max_eval_samples',type=int,default=-1)
    p.add_argument('--streaming',action='store_true')
    return p.parse_args()
if __name__=='__main__':main(parse())
