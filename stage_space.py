"""Build a dedicated Space tree from the engine and one checked local checkpoint."""
import hashlib,sys,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
def stage(model,dst):
    if hashlib.sha256(model.read_bytes()).hexdigest()!='a7547163b706ce8535683efa7ed765bf3013052cfeaee57ed7b609bef9c2bbb3':
        raise ValueError('Wrong checkpoint')
    dst.mkdir(parents=True,exist_ok=False)
    for name in ('Dockerfile','server.py','index.html','README.md'):
        shutil.copy2(root/'demo'/name,dst/name)
    for name in ('build.sh','NOTICE.md'):
        shutil.copy2(root/name,dst/name)
    shutil.copytree(root/'licenses',dst/'licenses')
    (dst/'src').mkdir()
    for f in (root/'src').iterdir():
        if f.suffix in ('.c','.h','.salt') and f.name not in ('nvbuild.c','cuda_blobs.h'):
            shutil.copy2(f,dst/'src'/f.name)
    shutil.copy2(model,dst/'novaasr-q8.bin')
    (dst/'.gitattributes').write_text('*.bin filter=lfs diff=lfs merge=lfs -text\n')
if __name__=='__main__':stage(Path(sys.argv[1]),Path(sys.argv[2]))
