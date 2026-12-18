"""Extend existing train set to 120 images per category, seed 42."""
import csv, hashlib, random
from pathlib import Path
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
I=DATA/'images/train'; L=DATA/'labels/train'

def main():
    """Дополняет обучающую выборку до 120 кадров каждой категории с фиксированным seed. Обновляет разметку и манифест, не затрагивая val и test."""
    rng=random.Random(42); nr=np.random.default_rng(42)
    with (DATA/'manifest.csv').open(encoding='utf-8-sig') as f:
        reader=csv.DictReader(f); fields=list(reader.fieldnames); rows=[r for r in reader if not r['id'].startswith('aug120_')]
    for folder in (I,L):
        for p in folder.glob('aug120_*'): p.unlink()
    for category in ('joint_rust','surface_rust','coating_damage','background'):
        group=[r for r in rows if r['split']=='train' and r['class']==category]
        originals=[r for r in group if not r['parent']]
        rng.shuffle(originals)
        for j in range(120-len(group)):
            row=originals[j%len(originals)]; source=row['id']; name='aug120_'+source+'_'+str(j)
            with Image.open(I/(source+'.jpg')) as f: im=f.convert('RGB')
            flip=rng.random()<.5; brightness=round(rng.uniform(.78,1.22),3); contrast=round(rng.uniform(.82,1.18),3)
            if flip: im=ImageOps.mirror(im)
            im=ImageEnhance.Brightness(im).enhance(brightness)
            im=ImageEnhance.Contrast(im).enhance(contrast)
            saturation=round(rng.uniform(.85,1.15),3); im=ImageEnhance.Color(im).enhance(saturation)
            blur=round(rng.uniform(.25,.65),3) if j%3==0 else 0
            if blur: im=im.filter(ImageFilter.GaussianBlur(blur))
            noise=round(rng.uniform(1,3),3) if j%3==1 else 0
            if noise: im=Image.fromarray(np.clip(np.asarray(im,dtype=np.float32)+nr.normal(0,noise,(im.height,im.width,1)),0,255).astype('uint8'))
            dest=I/(name+'.jpg'); im.save(dest,quality=95)
            labels=[]
            for line in (L/(source+'.txt')).read_text().splitlines():
                c,x,y,w,h=line.split(); labels.append(f'{c} {1-float(x):.8f} {y} {w} {h}' if flip else line)
            (L/(name+'.txt')).write_text('\n'.join(labels)+ ('\n' if labels else ''),encoding='utf-8')
            rows.append(dict(row,id=name,parent=source,flip=int(flip),brightness=brightness,contrast=contrast,saturation=saturation,blur=blur,noise=noise,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    fields=list(dict.fromkeys(fields+['saturation','blur','noise']))
    with (DATA/'manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    for p in DATA.rglob('*.cache'): p.unlink()
    print('Train: 120 images per category')
if __name__=='__main__': main()
