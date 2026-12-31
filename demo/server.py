"""Bounded HTTPS-proxy target for the public Space. Only raw 16 kHz PCM crosses the wire."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter
from threading import BoundedSemaphore
import os, json, subprocess, struct, hashlib
here=Path(__file__).resolve().parent
page=(here/'index.html').read_bytes()
engine=Path(os.environ.get('NOVAASR_ENGINE',here/'build'/'novaasr')).resolve()
model=Path(os.environ.get('NOVAASR_MODEL',here/'novaasr-q8.bin')).resolve()
with model.open('rb') as inp:
    if hashlib.file_digest(inp,'sha256').hexdigest()!='a7547163b706ce8535683efa7ed765bf3013052cfeaee57ed7b609bef9c2bbb3':
        raise RuntimeError('Unexpected checkpoint')
slots=BoundedSemaphore(1)
class Demo(BaseHTTPRequestHandler):
    timeout=20
    def log_message(self,*args):pass
    def send(self,status,data,kind='application/json'):
        payload=data if isinstance(data,bytes) else json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Content-Length',str(len(payload)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src blob:; object-src 'none'; base-uri 'none'")
        self.end_headers()
        if self.command!='HEAD':self.wfile.write(payload)
    def do_GET(self):
        if self.path.split('?',1)[0]=='/':self.send(200,page,'text/html')
        elif self.path=='/health':self.send(200,{'ok':True})
        else:self.send(404,{'error':'No such route'})
    do_HEAD=do_GET
    def do_POST(self):
        if self.path!='/api/transcribe':return self.send(404,{'error':'No such route'})
        try:n=int(self.headers.get('Content-Length','0'))
        except ValueError:n=0
        if self.headers.get('Content-Type')!='application/octet-stream' or n<3200 or n>9600000 or n%2 or self.headers.get('Transfer-Encoding'):
            return self.send(400,{'error':'Send 0.1 to 300 seconds of mono 16 kHz PCM16.'})
        if not slots.acquire(False):return self.send(429,{'error':'The demo is busy. Please retry in a moment.'})
        try:
            raw=self.rfile.read(n)
            if len(raw)!=n:return self.send(400,{'error':'Incomplete audio.'})
            start=perf_counter()
            out=subprocess.run([str(engine),str(model),'--worker'],input=struct.pack('<II',1,n//2)+raw,
                               capture_output=True,check=True,timeout=180).stdout
            dt=perf_counter()-start
            if len(out)<8 or out[:4]!=b'SA15' or struct.unpack('<I',out[4:8])[0]!=len(out)-8:raise ValueError('Output length')
            self.send(200,{'text':out[8:].decode(errors='replace'),'seconds':dt,'duration':n/32000})
        except (OSError,ValueError,subprocess.SubprocessError):
            self.send(503,{'error':'Could not finish transcription. Try a shorter clip.'})
        finally:slots.release()
if __name__=='__main__':
    ThreadingHTTPServer((os.environ.get('HOST','127.0.0.1'),int(os.environ.get('PORT','7860'))),Demo).serve_forever()
