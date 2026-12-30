
import requests,re,html,time,csv,sys,os
UA={'User-Agent':'python-requests (citizen astronomy research)'}
U='https://breakthroughinitiatives.org/opendatasearch'; ses=requests.Session()
out='/content/bl/spisok.csv'; F=open(out,'a',newline=''); W=csv.writer(F); vid=set()
def stranica(pr,ft,m,rg,p):
    q=dict(project=pr,file_type=ft,mjd='%.3f'%m,mjd_range='%.3f'%rg,target='all',search='Search',page=p,perPage=100)
    for k in range(6):
        try:
            r=ses.get(U,params=q,headers=UA,timeout=120)
            if r.status_code==200: return r.text
        except Exception as e: pass
        time.sleep(5*(k+1))
    return ''
def stroki(h):
    i=h.find('</th>',h.rfind('<th>')); O=[]
    for tr in re.findall(r'<tr[^>]*>(.*?)</tr>',h[i:],flags=re.S):
        td=re.findall(r'<td[^>]*>(.*?)</td>',tr,flags=re.S); u=re.findall(r'href="([^"]+)"',tr)
        if len(td)>=10 and u: O.append([re.sub(r'<[^>]+>','',x).strip() for x in td[:10]]+[html.unescape(u[-1])])
    return O
def okno(pr,ft,a,b):
    m=(a+b)/2; rg=(b-a)/2; n=0
    for p in range(1,51):
        S=stroki(stranica(pr,ft,m,rg,p)); 
        for s in S:
            if s[-1] not in vid: vid.add(s[-1]); W.writerow(s); n+=1
        F.flush(); time.sleep(.25)
        if len(S)<100: break
    else:
        if b-a>.02: okno(pr,ft,a,m); okno(pr,ft,m,b)
        return
    print(pr,ft,'%.2f-%.2f'%(a,b),'stranic',p,'novyh',n,'vsego',len(vid),flush=True)
for pr in ('GBT','Parkes'):
    for ft in ('HDF5','filterbank'):
        a=57300.
        while a<61400: okno(pr,ft,a,a+40); a+=40
print('KONEC',len(vid),flush=True)
