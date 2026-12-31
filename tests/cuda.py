"""Compile-time validation of both code images. Does not require a GPU."""
from pathlib import Path
import re
src=Path(__file__).resolve().parents[1]/'src'
abi={k:int(v) for k,v in re.findall(r'X\((\w+),(\d+)\)',(src/'native.c').read_text().split('#define ENUM')[0])}
assert len(abi)==20
for arch in ('89','90'):
    cubin=(src/'bin'/f'sm{arch}.cubin').read_bytes()
    assert cubin[:4]==b'\x7fELF' and cubin[48]==int(arch)
    ptx=(src/'bin'/f'sm{arch}.ptx').read_text().rstrip('\0')
    assert '.target sm_'+arch in ptx
    functions={k:args.count('.param') for k,args in re.findall(r'\.entry\s+(\w+)\s*\((.*?)\)',ptx,re.S)}
    assert functions==abi,(functions,abi)
    assert all(k.encode()+b'\0' in cubin for k in abi)
    print(f'sm_{arch} has all {len(abi)} entry points with matching arities')
