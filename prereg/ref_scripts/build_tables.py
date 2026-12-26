import pathlib
import json, sys
import pandas as pd
P=str(pathlib.Path(__file__).resolve().parents[2]) + '/'
D=P+'data/tw/ref_20261226/'
J=lambda n: json.load(open(D+n+'.json',encoding='utf-8-sig'))
L=[(r['公司代號'],r['上市日期'],'twse') for r in J('twse_listed')]+[(r['SecuritiesCompanyCode'],r['DateOfListing'],'tpex') for r in J('tpex_listed')]
L=pd.DataFrame(L,columns=['stock_id','list_date','market'])
L['stock_id']=L.stock_id.str.strip(); L['list_date']=pd.to_datetime(L.list_date.str.strip(),format='%Y%m%d',errors='coerce')
L=L.dropna().sort_values('list_date').drop_duplicates('stock_id')
def roc(s):
    s=str(s).replace('/',''); return pd.Timestamp(year=int(s[:-4])+1911,month=int(s[-4:-2]),day=int(s[-2:]))
def num(x): return float(str(x).replace(',',''))
A=[]
tw=J('twse_reduction')['data']; tp=J('tpex_reduction')['tables'][0]
assert len(tp['data'])==tp['totalCount']
for src,rows in (('twse_reduction',tw),('tpex_reduction',tp['data'])):
    for r in rows: A.append((r[1].strip(),roc(r[0]),num(r[3]),num(r[4]),src))
for r in J('split')['data']: A.append((r['stock_id'],pd.Timestamp(r['date']),r['before_price'],r['after_price'],'split'))
for r in J('par_value')['data']: A.append((r['stock_id'],pd.Timestamp(r['date']),r['before_close'],r['after_ref_close'],'par_value'))
A=pd.DataFrame(A,columns=['stock_id','date','prev_close','ref_price','source']).drop_duplicates(['stock_id','date'])
for n,t in (('listing',L),('actions',A)):
    f=D+n+'.parquet'
    t.to_parquet(f)
print('listing',len(L),'actions',len(A)); print(A.groupby('source').date.agg(['count','min','max']).to_string())
u=pd.read_csv(P+'data/tw/universe_full.csv',dtype={'stock_id':str})
u=u[u.stock_id.str.fullmatch(r'[1-9]\d{3}') & ~u.stock_id.str.startswith('91')]
m=u.stock_id.isin(L.stock_id)
print('universe',len(u),'with list date',m.sum()); print('missing by delisted',u[~m].delisted.value_counts().to_dict(), 'total delisted', int(u.delisted.sum()))
ld=dict(zip(L.stock_id,L.list_date)); mk=dict(zip(L.stock_id,L.market))
c={'twse':[0,0],'tpex':[0,0]}
for s in u[m].stock_id:
    try: px=pd.read_parquet(P+f'data/tw/px_{s}.parquet',columns=['date','Trading_Volume'])
    except FileNotFoundError: continue
    if px.empty: continue
    n=((pd.to_datetime(px.date)<ld[s])&(px.Trading_Volume>0)).sum()
    c[mk[s]][0]+=1; c[mk[s]][1]+=int(n>500)
print('[total, >500 rows before list date]',c)
