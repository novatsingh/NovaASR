"""Verify local evidence against the pinned project's end-to-end scoring function."""
import sys,json,hashlib
from pathlib import Path
from normalizer import eval_utils,voice_arena_entity
for summary in sorted(Path(sys.argv[1]).glob('*.json')):
    info=json.loads(summary.read_text())
    manifest=summary.with_suffix('.jsonl')
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==info['raw_manifest_sha256']
    rows=eval_utils.read_manifest(str(manifest))
    assert len(rows)==info['scored_clips'] and len(set(str(r['audio_filepath']) for r in rows))==len(rows)
    if summary.stem=='voicearena_entity':
        rows=voice_arena_entity.map_normalize(rows,voice_arena_entity.MAPS_DIR)
    if summary.stem=='earnings22_cleaned_aa_chunked':
        assert len(eval_utils.merge_chunked_manifest(rows))==6
    actual=eval_utils.score_manifest(rows,num_workers=1)
    assert abs(actual['wer']-info['wer_pct'])<=.00501
    assert abs(actual['rtfx']-info['rtfx'])<=.000051
    for k in ('substitutions','deletions','insertions'):
        assert actual[k[:3]]==info[k]
    print(summary.stem,len(rows),actual['wer'],actual['rtfx'])
