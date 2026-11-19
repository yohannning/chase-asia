from _fig import *  # data and code locations (analysis/10_figures/_fig.py)
# Compose main Fig. 3: panels a-c (Fig3_status2020.png from fig34.py) above the humidity map d (Fig4_humidity_map.png from fig34.py)
from PIL import Image, ImageDraw, ImageFont
a=Image.open('Fig3_status2020.png').convert('RGB'); b=Image.open('Fig4_humidity_map.png').convert('RGB')
w=max(a.width,b.width); b2=b.resize((w,int(b.height*w/b.width))) if b.width!=w else b
c=Image.new('RGB',(w,a.height+b2.height+30),'white'); c.paste(a,(0,0)); c.paste(b2,(0,a.height+30))
f=ImageFont.truetype('DejaVuSans-Bold.ttf',int(w*0.018)); ImageDraw.Draw(c).text((int(w*0.01),a.height+30),'d',fill='black',font=f)
c.save('Fig3_status2020_map.png',dpi=(300,300))
