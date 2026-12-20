"""Figure 2: a schematic of the two regimes (no data).

(a) Ordered levels live on one surface, so a query between two of them lands somewhere meaningful.
(b) Each categorical level owns its own surface, so there is no between to interpolate through.
Drawn as shaded relief on synthetic surfaces; nothing here is computed from experiment data.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d

from . import style as S
from ._common import save


def two_regimes(inp, out_dir):
    with plt.rc_context(S.RC_SCHEMATIC):
        return _draw_figure(out_dir)


def _draw_figure(out_dir):
    N=150; STRIDE=7
    g=np.linspace(0,1,N); X,Y=np.meshgrid(g,g)
    def basin(x,y):
        return -(1.15*np.exp(-((x-.52)**2+(y-.48)**2)/.055)
                 +.30*np.exp(-((x-.20)**2+(y-.78)**2)/.040))+.35*((x-.5)**2+(y-.5)**2)
    def ridges(x,y):
        return -(.75*np.exp(-((y-.42-.10*np.sin(3.1*np.pi*x))**2)/.012)
                 +.40*np.exp(-((y-.78-.06*np.sin(2.2*np.pi*x))**2)/.010))+.25*(x-.45)**2
    def saddle(x,y):
        return .9*((x-.5)**2-(y-.5)**2)-.55*np.exp(-((x-.74)**2+(y-.74)**2)/.030)
    def surface(x,y):
        return (0.62*np.exp(-((x-.30)**2+(y-.32)**2)/.11)
                +0.45*np.exp(-((x-.74)**2+(y-.70)**2)/.07)
                +0.20*np.exp(-((x-.72)**2+(y-.22)**2)/.05)+0.10*y)

    def draw(ax,f,z0,*,amp,levels,stride=STRIDE):
        Z=f(X,Y); Zn=(Z-Z.min())/np.ptp(Z)
        ax.plot_surface(X,Y,Zn*amp+z0,cmap='turbo',linewidth=.14,edgecolors='white',
                        rstride=stride,cstride=stride,antialiased=True,shade=True)
        ax.contour(X,Y,Zn,levels=levels,zdir='z',offset=z0-.028,cmap='winter',
                   linewidths=.7,alpha=.85)
        return Z
    def frame(ax,aspect,elev=28,azim=-58):
        ax.set_axis_off(); ax.set_box_aspect(aspect); ax.view_init(elev=elev,azim=azim)
        try: ax.set_proj_type('ortho')
        except Exception: pass

    fig=plt.figure(figsize=(6.5,2.95))
    axa=fig.add_subplot(1,2,1,projection='3d')
    axb=fig.add_subplot(1,2,2,projection='3d')
    fig.subplots_adjust(left=.005,right=.995,top=.90,bottom=.02,wspace=.02)

    # ---- (a) ordinal: catalog levels on one surface, run laid along a drawn mesh line ----
    AMP=.46
    Z=draw(axa,surface,0.0,amp=AMP,levels=7)
    zmin,rng=Z.min(),np.ptp(Z)
    lift=lambda u,v:(surface(np.asarray(u,float),np.asarray(v,float))-zmin)/rng*AMP
    ROW=49; assert ROW%STRIDE==0, 'the run must sit on a drawn mesh line'
    y0=g[ROW]; COLS=[21,42,63,84,105,126]
    assert all(c%STRIDE==0 for c in COLS), 'catalog levels must sit on mesh intersections'
    xs=g; ys=np.full_like(xs,y0)
    axa.plot(xs,ys,lift(xs,ys)+.010,color='#111111',lw=1.7,solid_capstyle='round',zorder=40)
    # Markers via plot, not scatter: mplot3d depth-sorts a scatter COLLECTION by its mean
    # depth, so points spread over a hill vanish behind it. Line3D honours zorder per artist.
    for xx,zz in zip(g[COLS],lift(g[COLS],np.full(len(COLS),y0))+.016):
        axa.plot([xx],[y0],[zz],marker='o',ms=4.4,color='black',mec='white',mew=.8,zorder=41)
    qx=float(.5*(g[COLS[2]]+g[COLS[3]])); qz=float(lift(qx,y0))
    axa.plot([qx],[y0],[qz+.020],marker='o',ms=6.0,mfc='white',mec='#1a66d6',mew=1.8,zorder=42)
    axa.set_zlim(-.04,.56); frame(axa,(1,1,.82),elev=30)

    # ---- (b) categorical: three unrelated surfaces; one design read off all three ----
    for f,z0 in ((basin,0.00),(ridges,0.42),(saddle,0.84)):
        draw(axb,f,z0,amp=.20,levels=6)
    PX,PY=.52,.48; zs=[]
    for f,z0 in ((basin,0.00),(ridges,0.42),(saddle,0.84)):
        Zf=f(X,Y); zz=float((f(np.array(PX),np.array(PY))-Zf.min())/np.ptp(Zf)*.20+z0); zs.append(zz)
        axb.plot([PX],[PY],[zz+.012],marker='o',ms=5.2,mfc='white',mec='#111111',mew=1.4,zorder=50)
    axb.plot([PX,PX],[PY,PY],[min(zs),max(zs)],color='#555555',lw=.8,ls=(0,(1.6,1.8)),zorder=49)
    axb.set_zlim(-.06,1.12); frame(axb,(1,1,1.45))
    for yy,lab in ((.70,'level A'),(.50,'level B'),(.30,'level C')):
        axb.text2D(.045,yy,lab,transform=axb.transAxes,fontsize=7.8,color='#222222')

    fig.canvas.draw()
    _x,_y,_=proj3d.proj_transform(qx,y0,qz+.02,axa.get_proj())
    axa.annotate('a query between two catalog\nlevels lands on the same surface',
                 xy=tuple(axa.transAxes.inverted().transform(axa.transData.transform((_x,_y)))),
                 xycoords='axes fraction', xytext=(.03,.90), textcoords='axes fraction',
                 fontsize=7.0,color='#333333',ha='left',va='center',
                 bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1.2),
                 arrowprops=dict(arrowstyle='-',color='#777777',lw=.6,shrinkA=2,shrinkB=3))
    axb.text2D(.52,.90,'one design, three\nunrelated responses',transform=axb.transAxes,
               fontsize=7.0,color='#333333',ha='left',va='center')

    for ax,tag,title in ((axa,'a','the ordinal regime'),(axb,'b','the categorical regime')):
        ax.text2D(.5,1.045,f'({tag})  {title}',transform=ax.transAxes,ha='center',va='top',
                  fontsize=8.2,color='#101010',fontweight='bold')
    # Example lines removed (author 2026-11-07): caption material, and the figure reclaims
    # the bottom band with them gone.
    fig.add_artist(Line2D([.5,.5],[.04,.93],color='#bfbdb3',lw=.6,zorder=0))

    return save(fig, out_dir, 'fig_two_regimes_iso')
