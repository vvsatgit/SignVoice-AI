"""Plot recorded coordinates from the INCLUDE archive for noncommercial practice."""
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json,zipfile
from pathlib import Path
from functools import lru_cache
from .include import ZIP

labels='HELLO|THANK YOU|MOTHER|FATHER|HAPPY|GOOD MORNING|HOW ARE YOU|HOSPITAL|SCHOOL|FRIEND'.split('|')
out=Path('../frontend/public/practice')
out.mkdir(exist_ok=True)
data=json.loads(Path('reports/evaluation/manifest.json').read_text())
bg='#100c18'
ink='#faf5ff'
muted='#cabbdc'
colors=['#ffbf58','#60e5db']
@lru_cache(None)
def font(size,bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/'+('segoeuib' if bold else 'segoeui')+'.ttf',size)

def choose(z,label):
    options=[]
    for r in data:
        if r['label']!=label:continue
        a=np.load(z.open(r['video_id']))[:,:,:2]*[1.55,1]
        width=np.linalg.norm(a[:,11]-a[:,12],axis=1)
        if min(width)<.03:continue
        a/=np.median(width)
        h=a[:,33:].reshape(len(a),2,21,2)
        valid=np.ptp(h,axis=2).max(axis=2)>.001
        active=valid & (h.mean(axis=2)[:,:,1]<1.1)
        if not active.any():continue
        t=np.where(active.any(axis=1))[0]
        lo,hi=t[0],t[-1]+1
        if hi-lo<10:continue
        jump=np.linalg.norm(np.diff(h.mean(axis=2),axis=0),axis=2)
        score=active[lo:hi].mean()+.25*valid.mean()-.035*np.max(jump)-.08*np.sum(np.diff(valid.astype(int),axis=0)!=0)
        options.append((score,a[lo:hi],valid[lo:hi],r['video_id']))
    _,a,v,path=max(options,key=lambda x:x[0])
    print(label,len(a),path)
    return a,v

def draw(d,p,valid,cx,cy,scale):
    def point(x,y):return (round(cx+x*scale),round(cy+y*scale))
    def dot(x,y,r,c):
        d.ellipse((x-r,y-r,x+r,y+r),fill=c)
    def path(points,c,w):
        d.line(points,fill=c,width=w,joint='curve')
        for x,y in points:dot(x,y,w//2,c)
    pts=[point(*q) for q in p]
    body='#534764'
    s=scale
    d.rounded_rectangle((*point(-.40,.69),*point(.40,1.60)),radius=int(.16*s),fill='#342c45')
    path([pts[11],pts[12]],body,int(.16*s))
    d.ellipse((*point(-.235,-.33),*point(.235,.29)),fill='#514361',outline='#9482ad',width=2)
    for x in (-.09,.09): dot(*point(x,-.07),max(2,s*.015),muted)
    path([point(-.055,.13),point(.055,.13)],muted,2)
    dot(*point(0,0),2,muted)
    for i,c in enumerate(colors):
        j=33+i*21
        path([pts[11+i],pts[13+i],pts[j] if valid[i] else pts[15+i]],body,int(.105*s))
    for i,c in enumerate(colors):
        if not valid[i]:continue
        h=pts[33+i*21:54+i*21]
        d.polygon([h[k] for k in [0,1,5,9,13,17]],fill=['#9b622a','#217d7d'][i])
        for k in [1,5,9,13,17]:
            line=[h[0]]+h[k:k+4]
            path(line,bg,max(4,int(s*.038)))
            path(line,c,max(2,int(s*.022)))
            dot(*line[-1],max(2,int(s*.019)),ink)

def panel(a,v,t,w):
    img=Image.new('RGB',(w,w),'#211a2e')
    h=a[:,33:].reshape(len(a),2,21,2)[v].reshape(-1,2)
    h=h[h[:,1]<1.55]
    span=max(1.22,abs(h[:,0]).max()+.08)
    top=min(-.47,h[:,1].min()-.1)
    scale=w/max(2*span,1.65-top)
    draw(ImageDraw.Draw(img),a[t],v[t],w/2,-top*scale,scale)
    return img

sheet=Image.new('RGB',(1800,2070),bg)
d=ImageDraw.Draw(sheet)
d.text((52,27),'10 Indian Sign Language signs',font=font(56,True),fill=ink)
d.text((56,110),'Follow each row from left to right.  Face the signer.',font=font(29),fill=muted)
d.text((1170,115),'Your right hand',font=font(26,True),fill=colors[1])
d.text((1440,115),'Your left hand',font=font(26,True),fill=colors[0])
with zipfile.ZipFile(ZIP) as z:
    for n,label in enumerate(labels):
        a,v=choose(z,label)
        x=44+868*(n%2); y=181+363*(n//2)
        d.rounded_rectangle((x,y,x+844,y+344),20,fill='#211a2e',outline='#483760',width=2)
        d.text((x+22,y+10),f'{n+1:02d}',font=font(29,True),fill='#bd8cff')
        d.text((x+85,y+8),label,font=font(32,True),fill=ink)
        for k,f in enumerate([.14,.5,.86]):
            sheet.paste(panel(a,v,round(f*(len(a)-1)),270),(x+10+k*277,y+61))
            if k:d.text((x+k*277-2,y+148),'›',font=font(42),fill='#b790ff')
        frames=[panel(a,v,t,480) for t in range(len(a))]
        frames[0].save(out/(label.replace(' ','-')+'.gif'),save_all=True,append_images=frames[1:],loop=0,
                       duration=[75]*(len(a)-1)+[750],comment='INCLUDE / ushnish, CC BY-NC-SA 4.0. Projected landmarks.')
d.text((50,2005),'SignVoice AI    /    INCLUDE · Sridhar et al.    /    MediaPipe landmarks by ushnish · CC BY-NC-SA 4.0    /    2D motion study',font=font(24),fill=muted)
sheet.save(out/'ISL.png')
sheet.resize((720,828)).save(out/'overview.png')
