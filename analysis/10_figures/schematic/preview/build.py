import re,sys
src=open(sys.argv[1]).read()
m={'b4b06655de1a879e2a0dcf049e023b07':'../eq2/vddchart2','2848a88b3fb681a10ed1691345471226':'../eq2/vddchart','c48d8cefbf5b6d7602ed46653987c5cf':'../eq2/h','afb4971fce46e4b74c7faf048cc898a0':'../eq2/lam','b54c6d7798af46592687490014bb45a8':'tbal','6949a98dbde1fdf0e67dc0d5009c0689':'dtlat','957602c278c8d27ace36e9fd97b335d8':'vdd2','8a5e733d8a32b756e6d475113cfc98e3':'q','237d8e7cb836d2c95479ef40c4ffb71e':'lat','61dcef29e2dd952a3768f3b4ce246305':'e','b8ebebdf444fc3a5419effeac2cbf4f8':'win'}
for k,v in m.items(): src=src.replace('/_blob/'+k,('%s.png'%v) if v.startswith('../') else '../eq/%s.png'%v)
lines=[]
def rep(mt):
    a=mt.group(0)
    g=lambda n: float(re.search(n+r'="([\d.]+)"',a).group(1))
    col=re.search(r'color:(#\w+)',a).group(1); w=re.search(r'border-width:(\d+)',a).group(1)
    head='head="none"' not in a
    lines.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="%s" %s/>'%(g('x1'),g('y1'),g('x2'),g('y2'),col,w,'marker-end="url(#ah)"' if head else ''))
    return ''
src=re.sub(r'<x-connector[^>]*></x-connector>',rep,src)
src=src.replace('<aside>','<aside style="display:none">')
svg='<svg width="1920" height="1080" style="position:absolute;left:0;top:0;pointer-events:none;overflow:visible"><defs><marker id="ah" markerWidth="4" markerHeight="4" refX="3" refY="2" orient="auto"><path d="M0,0 L4,2 L0,4 z" fill="context-stroke"/></marker></defs>'+''.join(lines)+'</svg>'
src=src.replace('</section>',svg+'</section>').replace(" style=\"background","  style=\"position:relative;width:1920px;height:1080px;overflow:hidden;background",1)
open(sys.argv[2],'w').write('<html><head><style>*{margin:0;padding:0;box-sizing:border-box}</style></head><body>'+src+'</body></html>')
