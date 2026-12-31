"""End-to-end transport, input validation, isolation and repeatability tests."""
import argparse, subprocess, tempfile, sys, os, wave, hashlib
from pathlib import Path
import numpy as np
g=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(g/'leaderboard'/'novaasr'))
from novaasr_runtime import Engine, pcm
p=argparse.ArgumentParser()
p.add_argument('weights',type=Path);p.add_argument('--exe',type=Path,default=g/'build'/'novaasr')
p.add_argument('--sample',type=Path,help='Optional 16 kHz mono PCM16 speech')
args=p.parse_args()
assert hashlib.sha256(args.weights.read_bytes()).hexdigest()=='a7547163b706ce8535683efa7ed765bf3013052cfeaee57ed7b609bef9c2bbb3'
cmd=[args.exe,args.weights]
for x in [[],[[1]], [np.nan]]:
    try:pcm(x)
    except ValueError:continue
    raise AssertionError('Invalid PCM accepted')
with Engine(*cmd) as e:
    a=np.zeros(16001,dtype=np.float32)
    b=np.zeros(39,dtype=np.float32)
    assert e.transcribe([a,b])==['','']
    assert e.transcribe([b]*64)==['']*64
    if args.sample:
        with wave.open(str(args.sample)) as f:
            assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
            x=np.frombuffer(f.readframes(16000*9),dtype='<i2')/32768.
            y=np.frombuffer(f.readframes(16000*9),dtype='<i2')/32768.
        single=[e.transcribe([s])[0] for s in [x,y]]
        assert all(single) and single[0]!=single[1]
        assert e.transcribe([x,y,a,x])==[single[0],single[1],'',single[0]]
        assert e.transcribe([y,x])==single[::-1]
        assert e.transcribe([x])[0]==single[0]
        print('Isolation and ordering passed')
with tempfile.TemporaryDirectory() as tmp:
    bad=Path(tmp)/'invalid'
    bad.write_bytes(b'not-a-model')
    for opts in [[args.exe,bad,'--worker'],cmd+[bad],cmd+['--worker']]:
        r=subprocess.run(opts,input=b'\x01\x00',capture_output=True)
        assert r.returncode==1 and b'error:' in r.stderr
print('CLI, silence, short inputs, 64-item batch and rejection tests passed')
