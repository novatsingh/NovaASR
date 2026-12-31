"""Offline end-to-end test. Replace only the remote dataset fetch with four pinned local rows."""
from pathlib import Path
import sys, argparse, tempfile, os
from unittest.mock import patch
import pyarrow.parquet as pq
from datasets import Dataset
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'leaderboard'/'novaasr'))
import run_eval
from normalizer import eval_utils, data_utils, voice_arena_entity, entity_audio
p=argparse.ArgumentParser()
p.add_argument('parquet',type=Path);p.add_argument('weights',type=Path)
a=p.parse_args()
rows=next(pq.ParquetFile(a.parquet,memory_map=True).iter_batches(batch_size=4,use_threads=False)).to_pylist()
batch=Dataset.from_list(rows)
args=argparse.Namespace(model_id='local/NovaASR-Base-EN',revision='local',dataset_path=entity_audio.DATASET,
     dataset='',split='test',streaming=False,batch_size=4,max_eval_samples=-1,exe=root/'build'/'novaasr',
     weights=a.weights.resolve())
with tempfile.TemporaryDirectory() as tmp,patch.object(data_utils,'load_data',return_value=batch):
    here=os.getcwd()
    try:
        os.chdir(tmp)
        manifest=eval_utils.read_manifest(run_eval.main(args))
        assert [x['audio_filepath'] for x in manifest]==[x['id'] for x in rows]
        assert all(x['time']>0 and x['duration']>0 for x in manifest)
        print('4 clips passed',voice_arena_entity.score_manifest(manifest,voice_arena_entity.MAPS_DIR,num_workers=1)['wer'])
    finally:os.chdir(here)
