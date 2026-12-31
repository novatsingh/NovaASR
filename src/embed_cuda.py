from pathlib import Path
with open('cuda_blobs.h','w') as out:
 for arch in (89,90):
    b=Path(f'bin/sm{arch}.cubin').read_bytes()
    assert b[:4]==b'\x7fELF' and b[48]==arch
    print(f'static const unsigned char sm{arch}[]={{',file=out)
    for i in range(0,len(b),24):
        print(','.join(map(str,b[i:i+24]))+',',file=out)
    print('};',file=out)
