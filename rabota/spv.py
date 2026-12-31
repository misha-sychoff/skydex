# N308: razvorachivaet szhatyj spisok edinic v tablicu dlya cep308.py / cep308g.py
import json,gzip,sys,pandas as pd
def razv(f):
    O=[]
    for kl,o,pre,tail,L,P in json.loads(gzip.open(f).read()):
        for i,(u,r,d,t) in enumerate(L): O.append((kl,o,u,r,d,(P[i] if P else pre)+'/'+u+'/'+(t or tail)))
    return pd.DataFrame(O,columns=['kl','ord','uz','ra','dec','url'])
if __name__=='__main__': T=razv(sys.argv[1]); T.to_parquet(sys.argv[2]); print(len(T),T.kl.nunique(),T.url.iloc[0])
