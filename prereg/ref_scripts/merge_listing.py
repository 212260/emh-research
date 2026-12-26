import pathlib
import json, collections, numpy as np, pandas as pd
P=str(pathlib.Path(__file__).resolve().parents[2]) + '/data/tw/'; D=P+'ref_20261226/'; H=D+'listing_history/'
J=lambda f: json.load(open(f,encoding='utf-8-sig'))
def roc(s):
    s=str(s).strip().replace('/','').replace('-','').replace('.','')
    if len(s)<6 or not s.isdigit(): return pd.NaT
    return pd.Timestamp(year=int(s[:-4])+1911,month=int(s[-4:-2]),day=int(s[-2:]))
tw=J(H+'twse_newlisting.json'); f=tw['fields']; rec=collections.defaultdict(list); note={}
for r in tw['data']:
    s=str(r[f.index('公司代號')]).strip(); d=roc(r[f.index('股票上市買賣日期')])
    if pd.notna(d): rec[s].append((d,'twse_new')); note[s]=str(r[f.index('備註')])
for y in range(2005,2027):
    for r in J(H+f'tpex_latest_{y}.json')['tables'][0]['data']:
        d=roc(r[3])
        if pd.notna(d): rec[str(r[1]).strip()].append((d,'tpex_new'))
cur=pd.read_parquet(D+'listing.parquet')
for r in cur.itertuples(): rec[r.stock_id].append((r.list_date,'current_'+r.market))
print('notes',collections.Counter(note.values()).most_common(10))
u=pd.read_csv(P+'universe_full.csv',dtype={'stock_id':str})
u=u[u.stock_id.str.fullmatch(r'[1-9]\d{3}') & ~u.stock_id.str.startswith('91')]
rows=[]; basis=collections.Counter()
for s,dl in zip(u.stock_id,u.delisted):
    ev=rec.get(s,[])
    transfer='櫃' in note.get(s,'')
    has_otc=any(k=='tpex_new' or k=='current_tpex' for _,k in ev)
    if not ev: d,b=pd.Timestamp('1900-01-01'),'no_record_pre_coverage'
    elif transfer and not has_otc: d,b=pd.Timestamp('1900-01-01'),'transfer_from_pre2005_otc'
    else: d,b=min(ev)[0],'record'
    rows.append((s,d,b,dl)); basis[(b,dl)]+=1
L=pd.DataFrame(rows,columns=['stock_id','list_date','basis','delisted'])
L.to_parquet(D+'listing_merged.parquet'); print(sorted(basis.items()))
st=collections.Counter(); late=[]
for r in L.itertuples():
    px=pd.read_parquet(P+f'px_{r.stock_id}.parquet')
    if px.empty: continue
    px=px[(px.Trading_Volume>0)&(px.close>0)]
    if px.empty: continue
    dt=pd.to_datetime(px.date)
    if r.basis!='record':
        if dt.iloc[0]>pd.Timestamp('2005-06-01'): late.append((r.stock_id,str(dt.iloc[0].date()),r.delisted,r.basis))
    else:
        ref=px.close-px.spread; big=(px.spread/ref.where(ref>0)).abs()>0.105
        st['record']+=1
        st['has_rows_before']+=int((dt<r.list_date).any())
        st['big_moves_after_listing']+=int(big[(dt>r.list_date+pd.Timedelta(days=30))&(dt>='2015-06-01')].sum())
        st['big_moves_before']+=int(big[dt<r.list_date].sum())
print(dict(st)); print('no-record/transfer but price starts after 2005-06:',len(late), late[:15])
