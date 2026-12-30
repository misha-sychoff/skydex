
import requests,re,html,time,csv
UA={'User-Agent':'python-requests (citizen astronomy research)'}
U='https://breakthroughinitiatives.org/opendatasearch'; ses=requests.Session(); F=open('/content/bl/spisok.csv','a',newline=''); W=csv.writer(F); vid=set()
def stranica(m,rg,p):
    q=dict(project='GBT',file_type='HDF5',mjd='%.3f'%m,mjd_range='%.3f'%rg,target='all',search='Search',page=p,perPage=100)
    for k in range(6):
        try:
            r=ses.get(U,params=q,headers=UA,timeout=120)
            if r.status_code==200: return r.text
        except Exception: pass
        time.sleep(5*(k+1))
    return ''
def okno(a,b):
    m=(a+b)/2; rg=(b-a)/2; n=0
    for p in range(1,51):
        h=stranica(m,rg,p); i=h.find('</th>',h.rfind('<th>')); S=[]
        for tr in re.findall(r'<tr[^>]*>(.*?)</tr>',h[i:],flags=re.S):
            td=re.findall(r'<td[^>]*>(.*?)</td>',tr,flags=re.S); u=re.findall(r'href="([^"]+)"',tr)
            if len(td)>=10 and u: S.append([re.sub(r'<[^>]+>','',x).strip() for x in td[:10]]+[html.unescape(u[-1])])
        for s in S:
            if s[-1] not in vid:
                vid.add(s[-1]); n+=1
                if '.0002.' in s[-1]: W.writerow(s)
        F.flush(); time.sleep(.25)
        if len(S)<100: break
    else:
        if b-a>.02: okno(a,m); okno(m,b)
        return
    print('%.2f-%.2f'%(a,b),'stranic',p,'novyh',n,'vsego',len(vid),flush=True)
a=57380.
while a<59000: okno(a,min(a+40,59000)); a+=40
print('KONEC',len(vid),flush=True)
