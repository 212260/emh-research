import pathlib
import json, time, pathlib, requests
out=pathlib.Path(str(pathlib.Path(__file__).resolve().parents[2]) + '/data/tw/ref_20261226/listing_history'); out.mkdir(exist_ok=False)
def get(name,url,params):
    for a in range(3):
        try:
            r=requests.get(url,params={**params,'response':'json'},timeout=90); j=r.json(); break
        except Exception as e:
            j=None; time.sleep(5)
    if j is None: print('FAIL',name); return None
    (out/f'{name}.json').write_bytes(r.content); time.sleep(1.5); return j
def info(j):
    t=j['tables'][0] if 'tables' in j else j
    return len(t.get('data',[])), t.get('totalCount',t.get('total'))
a=get('twse_newlisting','https://www.twse.com.tw/rwd/zh/company/newlisting',{'yy':'all'})
b=get('twse_delisted','https://www.twse.com.tw/rwd/zh/company/suspendListing',{})
print('twse_new',info(a),'twse_del',info(b))
for kind in ('latest','deListed'):
    s=[]
    for y in range(1994,2027):
        j=get(f'tpex_{kind}_{y}','https://www.tpex.org.tw/www/zh-tw/company/'+kind,{'date':str(y),'code':'','select':'all'})
        if j is None: s.append((y,'FAIL')); continue
        ok=str(j.get('date'))==str(y)
        s.append((y, info(j) if ok else 'bad:'+str(j.get('date'))))
    print(kind,s)
