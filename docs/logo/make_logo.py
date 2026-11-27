"""CCMD logo (docs/logo/ccmd_logo_light.svg, ccmd_logo_dark.svg).
Three Coulomb collisions of a light particle with a heavy one of the opposite charge, at the same energy
and different impact parameters: exact attractive two-body (Kepler) hyperbolae x = a cosh t, y = b sinh t
drawn from the focus (the heavy particle), b/a = 0.7, 1.2, 2.0. The closest collision is highlighted.
Wordmark: Inter Display SemiBold (SIL Open Font License), converted to outlines.
usage: python3 docs/logo/make_logo.py   (needs numpy, matplotlib and the Inter font file)"""
import numpy as np
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties

FONT = "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"

def text_path(s, size):
    tp = TextPath((0, 0), s, size=size, prop=FontProperties(fname=FONT))
    v, c = tp.vertices, tp.codes
    out, i = [], 0
    while i < len(c):
        if c[i] == 1: out.append("M %.2f %.2f" % (v[i, 0], -v[i, 1])); i += 1
        elif c[i] == 2: out.append("L %.2f %.2f" % (v[i, 0], -v[i, 1])); i += 1
        elif c[i] == 3:
            out.append("Q %.2f %.2f %.2f %.2f" % (v[i, 0], -v[i, 1], v[i + 1, 0], -v[i + 1, 1])); i += 2
        elif c[i] == 4:
            out.append("C %.2f %.2f %.2f %.2f %.2f %.2f" % (v[i, 0], -v[i, 1], v[i + 1, 0], -v[i + 1, 1], v[i + 2, 0], -v[i + 2, 1])); i += 3
        elif c[i] == 79: out.append("Z"); i += 1
        else: i += 1
    return " ".join(out), v[:, 0].min(), v[:, 0].max()

def fan(name, bas=(0.7,1.2,2.0), R=3.2, light="#E07A2E", heavy="#1F3A5F", text="#1F3A5F", others="#1F3A5F", bg=None, w=11):
    a=1.0
    curves=[]
    for ba in bas:
        b=ba*a; c=np.hypot(a,b); t=np.linspace(-4,4,4000)
        rel=np.c_[a*np.cosh(t)-c, b*np.sinh(t)]
        rel=rel[np.linalg.norm(rel,axis=1)<R]
        curves.append(rel)
    allp=np.vstack(curves); S=190/max(np.ptp(allp[:,0]),np.ptp(allp[:,1]))
    cx=150-S*(allp[:,0].min()+allp[:,0].max())/2; cy=120-S*(allp[:,1].min()+allp[:,1].max())/2
    tf=lambda P: np.c_[cx+S*P[:,0], cy-S*P[:,1]]
    s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 330" width="300" height="330"><title>CCMD</title>']
    if bg: s.append('<rect width="300" height="330" fill="%s"/>'%bg)
    for i,cv in enumerate(curves):
        Q=tf(cv); col= light if i==0 else others; op=1.0 if i==0 else (0.55 if i==1 else 0.3)
        d="M "+" L ".join("%.2f %.2f"%(x,y) for x,y in Q[::8])+" L %.2f %.2f"%tuple(Q[-1])
        s.append('<path d="%s" fill="none" stroke="%s" stroke-opacity="%.2f" stroke-width="%.1f" stroke-linecap="round"/>'%(d,col,op,w))
    Q=tf(curves[0]); s.append('<circle cx="%.2f" cy="%.2f" r="%.1f" fill="%s"/>'%(Q[-1,0],Q[-1,1],w*1.15,light))
    f=tf(np.zeros((1,2)))[0]; s.append('<circle cx="%.2f" cy="%.2f" r="%.1f" fill="%s"/>'%(f[0],f[1],w*1.5,heavy))
    tp,x0,x1=text_path("CCMD",66); s.append('<path transform="translate(%.2f 308)" d="%s" fill="%s"/>'%(150-(x0+x1)/2,tp,text))
    s.append('</svg>'); open(name,'w').write("\n".join(s))

if __name__ == "__main__":
    fan("ccmd_logo_light.svg")
    fan("ccmd_logo_dark.svg", light="#E07A2E", heavy="#8FB3E0", text="#E6EDF3", others="#8FB3E0")
