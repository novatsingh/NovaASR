"""Report weights, tensor counts and binary targets without estimating parameters from disk size."""
from pathlib import Path
import re
path=Path(__file__).resolve().parent/'src'/'model.h'
layout=path.read_text().split("layout[][3]=")[1].split(';')[0]
rows=[tuple(map(int,t)) for t in re.findall(r'\{(\d+),(\d+),(\d+)\}',layout)]
assert len(rows)==203
print('Original logical layout, including position tables, tied token matrix counted once:',sum(n for _,n,_ in rows))
print('Retained logical tensor elements, including position tables:',sum(1024*512 if off==1822720 else 225*512 if off==4894720 else n for off,n,_ in rows))
print('Separate acoustic coverage estimator:',19968)

print('NovaASR 1.5.0 release checksums (SHA-256)')
print((path.parents[1]/'releases'/'SHA256SUMS').read_text().rstrip())
