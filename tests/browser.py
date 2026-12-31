"""Use a known non-silent sample prepared by the tester."""
from playwright.sync_api import sync_playwright
import os,sys,requests
from pathlib import Path
sample=Path(sys.argv[1])
url=os.environ.get('NOVAASR_URL','http://127.0.0.1:7860')
assert requests.post(url+'/api/transcribe',data=b'x').status_code==400
assert requests.get(url+'/health').json()['ok']
with sync_playwright() as w:
    b=w.chromium.launch(executable_path=os.environ.get('CHROMIUM','/usr/bin/chromium'),args=['--disable-dev-shm-usage','--disable-gpu'])
    p=b.new_page(viewport={'width':1200,'height':900},accept_downloads=True)
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.goto(url)
    p.locator('#file').set_input_files(str(sample))
    p.locator("#go:enabled").wait_for(timeout=90000)
    p.locator('#go').click()
    p.locator("#go:enabled").wait_for(timeout=90000)
    out=p.locator('#text').input_value()
    assert len(out)>3,p.locator('#status').text_content()
    with p.expect_download() as saved:p.locator('#save').click()
    assert Path(saved.value.path()).read_text()==out
    p.locator('#clear').click()
    assert not p.locator('#text').input_value()
    for width in (360,720,1280):
        p.set_viewport_size({'width':width,'height':880})
        assert p.evaluate('document.body.scrollWidth<=innerWidth')
    assert not errors,errors
    print('Browser upload, recognition, export, reset and responsive checks passed')
    b.close()
