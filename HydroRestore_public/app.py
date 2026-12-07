"""HydroRestore V5.2 - diagnostic comparatif en écoulement uniforme."""
from dataclasses import dataclass, replace, asdict
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import plotly.graph_objects as go
from plotly.subplots import make_subplots

G = 9.81
RHO = 1000.

@dataclass(frozen=True)
class Section:
    b: float = 8.0       # largeur du fond (m)
    z: float = 0.0       # talus H/V
    n: float = 0.025     # Manning lit mineur
    I: float = 0.001     # pente m/m
    H: float = 2.0       # hauteur de berge (m)
    L: float = 8.0       # largeur de chaque lit majeur (m)
    nf: float = 0.065    # Manning lit majeur


def geometrie(h, s):
    """Sous-sections de débitance; interfaces fictives exclues des périmètres."""
    d = min(h, s.H)
    T0 = s.b + 2*s.z*s.H
    A0 = d*(s.b+s.z*d) + max(h-s.H, 0)*T0
    P0 = s.b + 2*d*np.sqrt(1+s.z**2)
    if h <= s.H:
        return [(A0,P0,s.n)], s.b+2*s.z*h
    e = h-s.H
    # Lit majeur horizontal, borné par des parois verticales idéalisées.
    return [(A0,P0,s.n),(s.L*e,s.L+e,s.nf),(s.L*e,s.L+e,s.nf)], T0+2*s.L


def debit(h,s):
    zones,_ = geometrie(h,s)
    return np.sqrt(s.I)*sum(A*(A/P)**(2/3)/n for A,P,n in zones)


def calcul(Q,s,d50=20.,theta_c=0.045):
    if Q <= 0 or min(s.b,s.n,s.I,s.H,s.L,s.nf,d50,theta_c)<=0 or s.z<0:
        raise ValueError('Paramètres strictement positifs (talus éventuellement nul).')
    hi=max(1.,s.H)
    while debit(hi,s)<Q: hi*=2
    h=brentq(lambda x:debit(x,s)-Q,0.,hi,xtol=1e-12)
    zones,T=geometrie(h,s)
    A=sum(a for a,p,n in zones); P=sum(p for a,p,n in zones); R=A/P
    V=Q/A; tau=RHO*G*R*s.I
    a0,p0,n0=zones[0]; tau0=RHO*G*a0/p0*s.I
    theta=tau0/((2650.-RHO)*G*d50/1000.)
    q0=np.sqrt(s.I)*a0*(a0/p0)**(2/3)/n0
    return {'Hauteur (m)':h,'Vitesse moyenne (m/s)':V,'Section mouillée (m²)':A,
            'Rayon hydraulique (m)':R,'Froude global indicatif':V/np.sqrt(G*A/T),
            'Contrainte globale (Pa)':tau,'Contrainte lit mineur (Pa)':tau0,
            'Shields lit mineur':theta,'Rapport Shields / seuil':theta/theta_c,
            'Débit plein bord (m³/s)':debit(s.H,s),
            'Débit lit majeur (%)':100*max(0.,Q-q0)/Q,
            'Submersion lit majeur (m)':max(0.,h-s.H)}


def profil(s,h,limx,limy):
    w=s.b/2; t=w+s.z*s.H; l=t+s.L; top=limy[1]
    x=[-l,-l,-t,-w,w,t,l,l]; y=[top,s.H,s.H,0,0,s.H,s.H,top]
    if h<=s.H:
        a=w+s.z*h; wx=[-a,-w,w,a,-a]; wy=[h,0,0,h,h]
    else:
        wx=[-l,-l,-t,-w,w,t,l,l,-l]; wy=[h,s.H,s.H,0,0,s.H,s.H,h,h]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=wx,y=wy,fill='toself',name='Eau',mode='lines',line=dict(color='#167bb5'),fillcolor='rgba(33,147,206,.38)'))
    fig.add_trace(go.Scatter(x=x,y=y,name='Terrain',mode='lines',line=dict(color='#8a6945',width=3)))
    fig.add_hline(y=s.H,line_dash='dot',line_color='#888',annotation_text='Plein bord')
    fig.update_layout(height=360,margin=dict(l=55,r=20,t=65,b=65),xaxis=dict(title='Distance transversale (m)',range=limx,autorange=False,fixedrange=True),yaxis=dict(title='Altitude relative (m)',range=limy,autorange=False,fixedrange=True),legend=dict(orientation='h',x=0,y=1.12,yanchor='bottom'))
    return fig


def critical_flow(s,d50,tc):
    target=tc*(2650-RHO)*G*d50/1000
    def stress(h):
        a,p,_=geometrie(h,s)[0][0]
        return RHO*G*a/p*s.I
    hi=s.H
    while stress(hi)<target: hi*=2
    return debit(brentq(lambda h:stress(h)-target,0,hi),s)


def wet_segments(x,z,h):
    for x1,x2,z1,z2 in zip(x[:-1],x[1:],z[:-1],z[1:]):
        if min(z1,z2)>=h: continue
        if z1>h: x1=x1+(x2-x1)*(h-z1)/(z2-z1); z1=h
        elif z2>h: x2=x1+(x2-x1)*(h-z1)/(z2-z1); z2=h
        yield (x1,x2),(z1,z2)


def profile_geometry(x,z,h):
    A=P=0.
    for (x1,x2),(z1,z2) in wet_segments(x,z,h):
        A+=(x2-x1)*(2*h-z1-z2)/2
        P+=np.hypot(x2-x1,z2-z1)
    return A,P


def solve_profile(Q,x,z,n,I):
    if len(x)<3 or not np.isfinite(x).all() or not np.isfinite(z).all() or not (np.diff(x)>0).all():
        raise ValueError('Profil invalide : au moins trois points finis et x strictement croissant.')
    lo=min(z); hi=min(z[0],z[-1])
    if hi<=lo: raise ValueError('Les extrémités doivent être plus hautes que le fond.')
    # Un seul chenal connecté : profil monotone de chaque côté du fond.
    k=int(np.argmin(z))
    if (np.diff(z[:k+1])>0).any() or (np.diff(z[k:])<0).any():
        raise ValueError('Profil non monotone de part et d’autre du fond : chenaux multiples non pris en charge.')
    def flow(h):
        A,P=profile_geometry(x,z,h)
        return np.sqrt(I)*A*(A/P)**(2/3)/n if P>0 else 0.
    if flow(hi)<=Q: raise ValueError('Débit trop élevé : le niveau atteint une extrémité du profil. Étendre le levé.')
    h=brentq(lambda h:flow(h)-Q,lo,hi)
    return h,*profile_geometry(x,z,h)


def validation():
    rows=[]
    def check(label,expected,actual):
        rows.append({'Test':label,'Référence':expected,'Calcul':actual,'Erreur absolue':abs(expected-actual),'Réussi':bool(np.isclose(expected,actual,rtol=1e-8,atol=1e-9))})
    # Cas rectangulaire : b=10, h=2, A=20, P=14.
    s=Section(b=10,z=0,n=.03,I=.001,H=3)
    q=20*(20/14)**(2/3)*np.sqrt(.001)/.03
    r=calcul(q,s); check('Rectangle : hauteur',2,r['Hauteur (m)']); check('Rectangle : vitesse',q/20,r['Vitesse moyenne (m/s)'])
    # Trapèze b=6, z=2, h=1 : A=8, P=6+2 sqrt(5).
    s=Section(b=6,z=2,n=.04,I=.002,H=2)
    q=8*(8/(6+2*np.sqrt(5)))**(2/3)*np.sqrt(.002)/.04
    check('Trapèze : hauteur',1,calcul(q,s)['Hauteur (m)'])
    # Section composée : b=8, H=2, L=8 ; h=3, A0=24, P0=12 ; Af=8, Pf=9.
    s=Section(); q=np.sqrt(.001)*(24*2**(2/3)/.025+2*8*(8/9)**(2/3)/.065)
    r=calcul(q,s); check('Section composée : hauteur',3,r['Hauteur (m)']); check('Section composée : aire',40,r['Section mouillée (m²)'])
    check('Section composée : part du majeur',100*np.sqrt(.001)*2*8*(8/9)**(2/3)/.065/q,r['Débit lit majeur (%)'])
    qb=16*(16/12)**(2/3)*np.sqrt(.001)/.025
    check('Plein bord : débit',qb,debit(2,s)); check('Plein bord : hauteur',2,calcul(qb,s)['Hauteur (m)'])
    check('Continuité du débit au plein bord',qb,debit(2+1e-10,s))
    qc=critical_flow(s,20,.045); check('Seuil Shields : inversion',1,calcul(qc,s,20,.045)['Rapport Shields / seuil'])
    x=np.array([-2.,0.,2.]); z=np.array([2.,0.,2.]); A,P=profile_geometry(x,z,1.)
    check('Profil triangulaire : aire',1,A); check('Profil triangulaire : périmètre',2*np.sqrt(2),P)
    q=A*(A/P)**(2/3)*np.sqrt(.001)/.03
    check('Profil triangulaire : niveau',1,solve_profile(q,x,z,.03,.001)[0])
    return pd.DataFrame(rows)



def import_guide(st, kind, key):
    """Aide locale au format des fichiers importés."""
    with st.expander('Comment préparer mon fichier CSV ?', expanded=False):
        if kind == 'topo':
            st.markdown("""**Profil topographique en travers**

- `x` : distance horizontale le long du profil (m), de gauche à droite.
- `z` : altitude du terrain ou du fond immergé (m), dans un même référentiel vertical.
- Au moins 3 points numériques, sans cellule vide ; `x` strictement croissant, sans doublon.
- Prolonger le profil au-delà des berges, jusqu'à des extrémités suffisamment hautes.
- Après import, renseigner les abscisses des deux limites du lit mineur (sommet des berges). Les valeurs automatiques ne sont que des propositions.
- Pour comparer deux profils, utiliser le même repère horizontal et vertical. Un levé terrestre seul ne renseigne pas nécessairement le fond immergé.
""")
            example = 'x,z\n-25,5.0\n-12,2.4\n-6,2.2\n-3,0.3\n0,0.0\n3,0.2\n7,2.0\n15,2.5\n25,5.0\n'
            st.caption('Exemple fictif : limites du lit mineur x = -6 m et x = 7 m.')
        else:
            st.markdown("""**Chronique des débits moyens journaliers**

- `date` : date au format AAAA-MM-JJ (ex. 2024-01-01).
- `Q` : débit moyen journalier en m³/s, numérique et positif ou nul.
- Une ligne par jour observé ; ne pas remplacer les jours manquants par zéro.
- Aucun doublon avec des débits contradictoires. Les colonnes supplémentaires sont ignorées.
""")
            example = 'date,Q\n2024-01-01,18.5\n2024-01-02,21.0\n2024-01-03,15.2\n'
            st.caption('Exemple fictif : trois jours uniquement, non utilisables pour un bilan annuel complet.')
        if key == 'legacy':
            st.caption('Dans ce module uniquement, le profil doit descendre puis remonter sans chenaux multiples.')
            example = 'x,z\n-12,3\n-6,2\n-4,0\n4,0\n6,2\n12,3\n'
        st.code(example, language='text')
        st.markdown('Dans Excel : créer les deux colonnes avec les en-têtes exacts, puis **Enregistrer sous → CSV UTF-8**. Utiliser un point comme séparateur décimal (12.5), et une virgule ou un point-virgule entre les colonnes. Ne pas ajouter les unités dans les cellules.')
        st.download_button('Télécharger le modèle CSV', example, 'modele_'+kind+'.csv', 'text/csv', key='guide_'+key)


def clean_daily(d):
    d=pd.DataFrame({'date':pd.to_datetime(d['date'],errors='coerce').dt.normalize(),'Q':pd.to_numeric(d['Q'],errors='coerce')})
    d=d.dropna(); d=d[np.isfinite(d.Q)&(d.Q>=0)]
    if d.groupby('date').Q.nunique().gt(1).any(): raise ValueError('Débits contradictoires pour une même date.')
    return d.drop_duplicates('date').sort_values('date').reset_index(drop=True)


def fetch_daily(code,start,end):
    import requests
    rows=[]
    # Requêtes annuelles pour limiter la pagination et le volume.
    for year in range(start.year,end.year+1):
        lo=max(start,pd.Timestamp(year,1,1).date()); hi=min(end,pd.Timestamp(year,12,31).date())
        url='https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab'
        params=dict(code_entite=code,grandeur_hydro_elab='QmnJ',date_debut_obs_elab=str(lo),date_fin_obs_elab=str(hi),size=1000,format='json')
        while url:
            r=requests.get(url,params=params,timeout=35); r.raise_for_status(); j=r.json(); rows.extend(j['data']); url=j.get('next'); params=None
    if not rows: raise ValueError('Aucune observation retournée.')
    d=pd.DataFrame(rows)
    if 'code_qualification' in d: d=d[d.code_qualification.astype(str)!='4']
    return clean_daily(pd.DataFrame({'date':d.date_obs_elab,'Q':pd.to_numeric(d.resultat_obs_elab,errors='coerce')/1000})),pd.DataFrame(rows)


def annual_indicators(d,a,b,d50,tc,start,end):
    idx=pd.date_range(start,end,freq='D'); q=d.set_index('date').Q.reindex(idx)
    out=pd.DataFrame({'Q':q}); thresholds={}
    for label,s in [('Avant',a),('Après',b)]:
        qb=debit(s.H,s); qc=critical_flow(s,d50,tc); thresholds[label]=(qb,qc)
        out[label+' débordement']=(q>qb).where(q.notna()); out[label+' mobilité']=(q>=qc).where(q.notna())
    rows=[]
    for year,g in out.groupby(out.index.year):
        n=int(g.Q.count()); row={'Année':year,'Jours attendus':len(g),'Jours observés':n,'Couverture (%)':100*n/len(g),'Débit moyen (m³/s)':g.Q.mean()}
        for col in out.columns[1:]:
            count=int(g[col].sum()) if n else np.nan
            row[col+' (j)']=count; row[col+' (%)']=100*count/n if n else np.nan
        rows.append(row)
    return out,pd.DataFrame(rows),thresholds


def hydrology_tab(st,a,b,d50,tc):
    from datetime import date
    st.subheader('Chroniques hydrologiques et fréquence des sollicitations')
    st.info('Débits observés + géométries hypothétiques : expérimentation de scénarios, pas diagnostic validé de la station.')
    mode=st.radio('Source des débits',['Hub’Eau','CSV personnel'],horizontal=True,key='hydmode')
    c1,c2=st.columns(2); start=c1.date_input('Début',date(2020,1,1),key='hydstart'); end=c2.date_input('Fin',date(2024,12,31),key='hydend')
    if end<start or (end-start).days>3653: st.error('Choisir une période valide de dix ans maximum.'); return
    if mode=='Hub’Eau':
        code=st.text_input('Code station', 'Q931251001',key='hydcode').strip()
        st.caption('Code par défaut : Nive à Cambo-les-Bains. Hub’Eau, QmnJ ; conversion L/s → m³/s. Les données peuvent être provisoires.')
        if st.button('Récupérer les débits',key='fetchhyd'):
            try:
                with st.spinner('Interrogation de Hub’Eau…'):
                    d,raw=fetch_daily(code,start,end)
                st.session_state['hyd_data']=(code,start,end,d,raw)
            except Exception as e: st.error(f'Téléchargement impossible : {e}. Utiliser le mode CSV si nécessaire.'); return
        saved=st.session_state.get('hyd_data')
        if saved is None or saved[:3]!=(code,start,end): return
        d,raw=saved[3:]; st.download_button('Exporter les observations brutes',raw.to_csv(index=False).encode('utf-8-sig'),'observations_hubeau.csv','text/csv')
    else:
        import_guide(st, 'debit', 'hyd')
        f=st.file_uploader('CSV : colonnes date (AAAA-MM-JJ), Q (m³/s)',type=['csv'],key='hydfile')
        if f is None: return
        try: d=clean_daily(pd.read_csv(f,sep=None,engine='python'))
        except Exception as e: st.error(str(e)); return
    daily,annual,thresholds=annual_indicators(d,a,b,d50,tc,start,end)
    n=int(daily.Q.count())
    if not n: st.warning('Aucun débit valide dans la période.'); return
    st.metric('Couverture des observations',f'{n}/{len(daily)} jours ({100*n/len(daily):.1f} %)')
    st.caption('Jours manquants exclus du dénominateur des fréquences ; années incomplètes à interpréter avec prudence.')
    fig=go.Figure(go.Scatter(x=daily.index,y=daily.Q,name='Débit moyen journalier',line=dict(color='#2878a0'),connectgaps=False))
    for label,(qb,qc) in thresholds.items():
        color='#69798b' if label=='Avant' else '#087e89'
        fig.add_hline(y=qb,line_color=color,line_dash='dash',annotation_text=label+' plein bord')
        fig.add_hline(y=qc,line_color=color,line_dash='dot',annotation_text=label+' Shields')
    fig.update_layout(height=470,yaxis_title='Débit (m³/s)'); st.plotly_chart(fig,width='stretch')
    fig=go.Figure()
    for col in [c for c in annual if c.endswith('(%)') and c!='Couverture (%)']:
        fig.add_bar(x=annual['Année'].astype(str),y=annual[col],name=col)
    fig.update_layout(barmode='group',yaxis_title='% des jours observés',height=420); st.plotly_chart(fig,width='stretch')
    st.dataframe(annual.round(2),hide_index=True,width='stretch')
    st.dataframe(pd.DataFrame(thresholds,index=['Plein bord (m³/s)','Mobilité indicative (m³/s)']).round(3),width='stretch')
    st.warning('Les moyennes journalières peuvent masquer les pointes de crue. Fréquences de dépassement théoriques, sans propagation ni stockage de crue, sans validation terrain. Le seuil de Shields ne prouve pas un transport réel.')
    st.download_button('Exporter le bilan annuel',annual.to_csv(index=False,sep=';').encode('utf-8-sig'),'bilan_annuel.csv','text/csv')
    st.download_button('Exporter la chronique analysée',daily.to_csv(sep=';',index_label='date').encode('utf-8-sig'),'chronique.csv','text/csv')


@dataclass(frozen=True)
class Topo:
    x: tuple
    z: tuple
    left: float
    right: float
    n: float=.035
    nf: float=.065
    I: float=.001
    source: str='Profil fictif'


def topo_prepare(x,z,left,right,n,nf,I,source='Profil fictif'):
    x=np.asarray(x,float); z=np.asarray(z,float)
    if len(x)<3 or len(x)!=len(z) or not np.isfinite(x).all() or not np.isfinite(z).all() or not (np.diff(x)>0).all():
        raise ValueError('x doit être strictement croissant ; coordonnées finies en mètres.')
    if not x[0]<left<right<x[-1] or min(n,nf,I)<=0: raise ValueError('Bornes du lit mineur ou paramètres invalides.')
    xx=np.unique(np.r_[x,left,right]); zz=np.interp(xx,x,z)
    s=Topo(tuple(xx),tuple(zz),left,right,n,nf,I,source)
    if min(np.interp([left,right],xx,zz))<=min(zz) or min(zz[0],zz[-1])<=max(np.interp([left,right],xx,zz)):
        raise ValueError('Les berges doivent dépasser le fond et les extrémités dépasser les deux berges.')
    return s


def topo_parts(s,h):
    x=np.asarray(s.x); z=np.asarray(s.z); dx=np.diff(x); dz=np.diff(z)
    d1=h-z[:-1]; d2=h-z[1:]; lo=np.minimum(d1,d2); hi=np.maximum(d1,d2)
    frac=np.ones_like(dx); partial=(lo<0)&(hi>0); frac[hi<=0]=0; frac[partial]=hi[partial]/(hi[partial]-lo[partial])
    area=dx*frac*(np.maximum(d1,0)+np.maximum(d2,0))/2
    perim=np.hypot(dx,dz)*frac; width=dx*frac
    mid=(x[:-1]+x[1:])/2
    return [(float(area[m].sum()),float(perim[m].sum()),float(width[m].sum()),n) for m,n in [(mid<s.left,s.nf),((mid>=s.left)&(mid<=s.right),s.n),(mid>s.right,s.nf)]]


def topo_flow(s,h):
    return np.sqrt(s.I)*sum(a*(a/p)**(2/3)/n for a,p,w,n in topo_parts(s,h) if p>0)


def topo_levels(s):
    return min(s.z),min(s.z[0],s.z[-1]),float(np.interp(s.left,s.x,s.z)),float(np.interp(s.right,s.x,s.z))


def topo_result(s,Q,d50,tc):
    low,high,bl,br=topo_levels(s); cap=topo_flow(s,high)
    if not 0<Q<cap: raise ValueError(f'Débit hors domaine topographique (capacité limite {cap:.2f} m³/s).')
    h=brentq(lambda h:topo_flow(s,h)-Q,low,high,xtol=1e-10)
    if not np.isclose(topo_flow(s,h),Q,rtol=1e-6,atol=1e-7): raise ValueError('Transition de géométrie non résolue ; résultat non fourni.')
    parts=topo_parts(s,h); A=sum(p[0] for p in parts); P=sum(p[1] for p in parts); T=sum(p[2] for p in parts); a,p,_,n=parts[1]
    tau=RHO*G*s.I*a/p if p else 0.; theta=tau/(1650*G*d50/1000)
    qm=np.sqrt(s.I)*a*(a/p)**(2/3)/n if p else 0.
    return {'Cote eau (m)':h,'Hauteur max (m)':h-low,'Vitesse moyenne (m/s)':Q/A,'Section mouillée (m²)':A,'Largeur mouillée (m)':T,'Rayon hydraulique (m)':A/P,'Froude global indicatif':Q/A/np.sqrt(G*A/T),'Contrainte lit mineur (Pa)':tau,'Shields / seuil':theta/tc,'Débit lit majeur (%)':100*max(0,Q-qm)/Q,'Submersion gauche (m)':max(0,h-bl),'Submersion droite (m)':max(0,h-br),'Plein bord gauche (m³/s)':topo_flow(s,bl),'Plein bord droit (m³/s)':topo_flow(s,br)}


def topo_csv_example(after=False):
    x=[-35,-28,-20,-12,-8,-6,-4,-2,0,2,4,6,8,11,16,24,30,35]
    z=[6,3.8,2.9,2.8,2.5,2.4,.7,.15,0,.25,.1,.6,2.1,2.2,2.35,2.9,4,6]
    if after: z=[6,3.8,2.5,1.8,1.4,.9,.4,.15,0,.25,.1,.45,.8,1.35,1.7,2.7,4,6]
    return topo_prepare(x,z,-8 if after else -6,11 if after else 8,.045 if after else .03,.08 if after else .065,.0008 if after else .001,'Synthétique restauré' if after else 'Synthétique initial')


def topo_example(after=False):
    # Profil pédagogique : fond plat, talus droits et banquettes horizontales.
    if after:
        x=[-35,-28,-12,-6,6,12,28,35]
        z=[6,1.5,1.5,0,0,1.5,1.5,6]
        return topo_prepare(x,z,-12,12,.045,.08,.0008,'Synthétique simple restauré (fictif)')
    x=[-35,-28,-7,-4,4,7,28,35]
    z=[6,2.4,2.4,0,0,2.4,2.4,6]
    return topo_prepare(x,z,-7,7,.03,.065,.001,'Synthétique simple initial (fictif)')


def topo_plot(s,h,xrange,yrange):
    fig=go.Figure()
    for i,((x1,x2),(z1,z2)) in enumerate(wet_segments(s.x,s.z,h)):
        fig.add_trace(go.Scatter(x=[x1,x1,x2,x2],y=[h,z1,z2,h],fill='toself',mode='lines',line=dict(width=0),fillcolor='rgba(33,147,206,.38)',showlegend=False,hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=s.x,y=s.z,mode='lines+markers',name='Terrain',line=dict(color='#8a6945')))
    for x in [s.left,s.right]: fig.add_vline(x=x,line_dash='dot',line_color='#777777')
    fig.update_layout(height=390,xaxis=dict(title='Distance transversale (m)',range=xrange),yaxis=dict(title='Cote (m)',range=yrange),margin=dict(t=30,b=55),showlegend=False)
    return fig


def topo_tests():
    s=topo_prepare([-5,-3,-1,0,1,3,5],[5,3,1,0,1,3,5],-3,3,.03,.06,.001)
    a,p,w,n=topo_parts(s,1)[1]; q=np.sqrt(.001)*1*(1/(2*np.sqrt(2)))**(2/3)/.03
    rows=[('Triangle : aire',a,1),('Triangle : périmètre',p,2*np.sqrt(2)),('Triangle : largeur',w,2),('Triangle : débit',topo_flow(s,1),q),('Triangle : inversion',topo_result(s,q,20,.045)['Cote eau (m)'],1)]
    for after in [False,True]:
        s=topo_csv_example(after); h=3.; q=topo_flow(s,h); r=topo_result(s,q,20,.045); rows.append(('Profil irrégulier : inversion '+str(after),r['Cote eau (m)'],h))
        rows.append(('Somme des aires '+str(after),sum(p[0] for p in topo_parts(s,h)),profile_geometry(s.x,s.z,h)[0]))
    for after in [False,True]:
        s=topo_example(after); h=1.; b=12 if after else 8; m=4 if after else 1.25
        a,p,w,n=topo_parts(s,h)[1]
        rows.extend([('Synthétique : aire '+str(after),a,b*h+m*h*h),('Synthétique : périmètre '+str(after),p,b+2*h*np.hypot(1,m)),('Synthétique : inversion '+str(after),topo_result(s,topo_flow(s,h),20,.045)['Cote eau (m)'],h)])
    return pd.DataFrame([{'Test':name,'Calcul':v,'Référence':ref,'Réussi':np.isclose(v,ref)} for name,v,ref in rows])


def topo_daily(d,s,d50,tc):
    # Calcul sur chaque débit distinct ; aucun résultat extrapolé au-delà du levé.
    vals={}
    for q in d.Q.dropna().unique():
        if q==0: vals[q]=(False,False,False); continue
        try:
            r=topo_result(s,q,d50,tc); vals[q]=(r['Submersion gauche (m)']>0,r['Submersion droite (m)']>0,r['Shields / seuil']>=1)
        except ValueError: vals[q]=(np.nan,np.nan,np.nan)
    return pd.DataFrame([vals.get(q,(np.nan,)*3) for q in d.Q],index=d.index,columns=['Débordement gauche','Débordement droit','Mobilité indicative'])


def topo_app(st,mode):
    st.info('Profils synthétiques simples ou topographies importées : calcul de la section mouillée directement sur les segments topographiques, avec trois zones de rugosité. Les lignes verticales délimitent le lit mineur.')
    Q=st.sidebar.number_input('Débit commun (m³/s)',.01,10000.,20.)
    d50=st.sidebar.number_input('D50 (mm)',.1,500.,20.); tc=st.sidebar.number_input('Seuil Shields',.01,.2,.045,step=.005,format='%.3f')
    secs=[]
    for col,after in zip(st.columns(2),[False,True]):
        with col:
            name='Après' if after else 'Avant'; st.subheader(name); s=topo_example(after)
            source_mode = st.selectbox('Source du profil '+name, ['Profil synthétique','Import CSV'], index=int(mode=='Profils importés CSV'), key='source'+mode+name)
            if source_mode=='Import CSV':
                import_guide(st, 'topo', name)
                example=topo_csv_example(after)
                st.download_button('Exemple CSV irrégulier (fictif) '+name,pd.DataFrame({'x':example.x,'z':example.z}).to_csv(index=False),f'profil_{name}.csv',key='sample'+name)
                f=st.file_uploader('Topographie '+name,type=['csv'],key='topo'+name)
                if f is None: continue
                try:
                    df=pd.read_csv(f,sep=None,engine='python'); x=df.x.to_numpy(float); z=df.z.to_numpy(float)
                    if len(x)<3 or not np.isfinite(x).all() or not np.isfinite(z).all() or not (np.diff(x)>0).all(): raise ValueError('Coordonnées invalides.')
                except Exception as e: st.error(str(e)); continue
                left=float(x[0]+.35*(x[-1]-x[0])); right=float(x[0]+.65*(x[-1]-x[0]));
                if np.array_equal(x,np.asarray(example.x)) and np.array_equal(z,np.asarray(example.z)):
                    left,right=example.left,example.right
                source=f.name+' (import utilisateur, origine non vérifiée)'
            else: x,z,left,right,source=s.x,s.z,s.left,s.right,s.source
            import hashlib
            signature=hashlib.sha256(np.asarray([x,z],dtype=float).tobytes()).hexdigest()[:12]
            left=st.number_input('Limite gauche du lit mineur (x, m)',value=float(left),key='left'+name+signature); right=st.number_input('Limite droite du lit mineur (x, m)',value=float(right),key='right'+name+signature)
            n=st.number_input('Manning mineur',.01,.3,s.n,step=.005,format='%.3f',key='n'+name); nf=st.number_input('Manning majeur',.01,.3,s.nf,step=.005,format='%.3f',key='nf'+name); I=st.number_input('Pente (m/m)',.00001,.1,s.I,step=.0001,format='%.5f',key='I'+name)
            try: secs.append(topo_prepare(x,z,left,right,n,nf,I,source))
            except ValueError as e: st.error(str(e))
    if len(secs)!=2: st.warning('Deux profils valides sont nécessaires.'); return
    a,b=secs; tabs=st.tabs(['Comparaison','Plusieurs débits','Sensibilité','Chroniques réelles','Validation et limites'])
    with tabs[0]:
        results=[]
        for col,s,name in zip(st.columns(2),secs,['Avant','Après']):
            with col:
                st.subheader(name); st.caption(s.source)
                try:
                    r=topo_result(s,Q,d50,tc); results.append(r); st.plotly_chart(topo_plot(s,r['Cote eau (m)'],[min(a.x[0],b.x[0]),max(a.x[-1],b.x[-1])],[min(min(a.z),min(b.z)),max(max(a.z),max(b.z))]),width='stretch',key='plot'+name)
                except ValueError as e: st.warning(str(e))
        if len(results)==2:
            df=pd.DataFrame(dict(Avant=results[0],Après=results[1])); st.dataframe(df.round(3),width='stretch'); st.download_button('Exporter la comparaison',df.to_csv(sep=';'),'comparaison_topo.csv')
    with tabs[1]:
        fig=make_subplots(rows=2,cols=2,subplot_titles=['Hauteur maximale','Vitesse moyenne','Contrainte mineure','Part du lit majeur'])
        for s,name,color in zip(secs,['Avant','Après'],['#69798b','#087e89']):
            qs=np.linspace(.01,min(20000,topo_flow(s,topo_levels(s)[1])*.999),120); rows=[]
            for q in qs:
                try: rows.append({'Q':q,**topo_result(s,q,d50,tc)})
                except ValueError: rows.append({'Q':q})
            df=pd.DataFrame(rows)
            for j,m in enumerate(['Hauteur max (m)','Vitesse moyenne (m/s)','Contrainte lit mineur (Pa)','Débit lit majeur (%)']):
                if m in df: fig.add_trace(go.Scatter(x=df.Q,y=df[m],name=name,legendgroup=name,showlegend=j==0,line=dict(color=color)),row=j//2+1,col=j%2+1)
        fig.update_xaxes(title_text='Q (m³/s)'); fig.update_layout(height=620); st.plotly_chart(fig,width='stretch')
    with tabs[2]:
        pct=st.slider('Variation des paramètres (%)',5,50,20)
        rows=[]
        for s,name in zip(secs,['Avant','Après']):
            for k in ['n','nf','I']:
                for sign in [-1,1]:
                    try: rows.append({'Scénario':name,'Paramètre':k,'Variation (%)':sign*pct,**topo_result(replace(s,**{k:getattr(s,k)*(1+sign*pct/100)}),Q,d50,tc)})
                    except ValueError: continue
        st.dataframe(pd.DataFrame(rows).round(3),width='stretch'); st.caption('Variations isolées des rugosités et de la pente ; cas hors domaine exclus.')
    with tabs[3]:
        st.caption('Importer le fichier chronique.csv de la V4, ou récupérer les données Hub’Eau. Les débits hors domaine sont comptés séparément, jamais assimilés à une absence de débordement.')
        from datetime import date
        modeh=st.radio('Source',['CSV V4','Hub’Eau'],horizontal=True,key='topohmode'); d=None
        if modeh=='CSV V4':
            import_guide(st, 'debit', 'topoh')
            f=st.file_uploader('CSV date,Q (m³/s)',type=['csv'],key='topohcsv')
            if f is not None:
                try: d=clean_daily(pd.read_csv(f,sep=None,engine='python'))
                except Exception as e: st.error(str(e))
        else:
            code=st.text_input('Code station','Q931251001',key='topohcode'); start=st.date_input('Début',date(2020,1,1),key='topohstart'); end=st.date_input('Fin',date(2024,12,31),key='topohend')
            if st.button('Récupérer les débits',key='topofetch') and 0<=(end-start).days<=3653:
                try: st.session_state['topodaily']=(code,start,end,fetch_daily(code,start,end)[0])
                except Exception as e: st.error(str(e))
            saved=st.session_state.get('topodaily'); d=saved[3] if saved and saved[:3]==(code,start,end) else None
        if d is not None and len(d):
            out=d.copy(); rows=[]
            for s,name in zip(secs,['Avant','Après']):
                flags=topo_daily(d,s,d50,tc)
                for k in flags: out[name+' '+k]=flags[k]
                for year,g in flags.groupby(d.date.dt.year):
                    n=int(g.iloc[:,0].count()); row={'Année':year,'Scénario':name,'Jours observés':len(g),'Jours modélisés':n,'Hors domaine (j)':len(g)-n}
                    for k in g: row[k+' (j)']=g[k].sum() if n else np.nan; row[k+' (%) des modélisés']=100*g[k].sum()/n if n else np.nan
                    rows.append(row)
            annual=pd.DataFrame(rows); st.dataframe(annual.round(2),width='stretch'); st.caption('Les fréquences sont calculées sur les jours modélisés de chaque scénario : comparer aussi la couverture. Les jours absents du fichier ne sont pas inclus.'); st.download_button('Exporter bilan topographique',annual.to_csv(index=False,sep=';'),'bilan_topo.csv'); st.download_button('Exporter chronique topographique',out.to_csv(index=False,sep=';'),'chronique_topo.csv')
    with tabs[4]:
        st.dataframe(topo_tests(),width='stretch'); st.latex(r'Q=\sqrt{I}\sum_i A_i(A_i/P_i)^{2/3}/n_i')
        st.warning('Modèle uniforme 1D, sans remous ni propagation. Les zones mouillées au même niveau sont supposées hydrauliquement actives : une dépression isolée peut être comptée à tort. Les limites du lit mineur sont choisies par l’utilisateur. Les cotes des deux profils doivent partager le même référentiel pour comparer les niveaux. Aucun calcul au-delà de la plus basse extrémité. Un MNT terrestre ne fournit pas nécessairement le fond immergé. Shields indicatif, pas de transport solide calculé.')
        st.caption('Profils prédéfinis fictifs, non levés sur la Nive. Les données importées ne sont pas automatiquement authentifiées. Les seuils de plein bord correspondent aux cotes aux limites choisies, non à une analyse de connectivité latérale détaillée.')


def application():
    import streamlit as st
    st.title('HydroRestore | Laboratoire de restauration fluviale')
    st.caption('V5.2 • Comparaison de scénarios • Écoulement permanent et uniforme')
    st.markdown('**Outil exploratoire de restauration fluviale** : comparez des géométries, des conditions hydrauliques et des chroniques de débits.')
    with st.expander('À propos et précautions d’utilisation'):
        st.write('Prototype universitaire de Master 2. Les profils prédéfinis sont fictifs. Le modèle repose sur un écoulement permanent et uniforme ; il ne remplace ni une étude hydraulique calibrée, ni une expertise écologique, ni une étude réglementaire. Ne chargez pas de données confidentielles sur cette application publique.')
    mode=st.sidebar.selectbox('Type de topographie',['Profils synthétiques simples','Profils importés CSV','Sections paramétriques V4'])
    if mode!='Sections paramétriques V4':
        topo_app(st,mode); return
    Q=st.sidebar.number_input('Débit commun (m³/s)',min_value=0.01,max_value=10000.,value=15.,step=1.)
    d50=st.sidebar.number_input('D50 du lit mineur (mm)',0.1,500.,20.)
    tc=st.sidebar.number_input('Seuil de Shields choisi',0.01,0.2,0.045,step=0.005,format='%.3f')
    st.sidebar.caption('Même D50 pour les deux scénarios. Seuil indicatif, non calibré.')
    base=Section(); cible=Section(12.,1.5,0.045,0.0008,1.5,15.,0.08)
    def saisir(s,k):
        def v(label,a,b,val,step,fmt,help):
            return st.number_input(label,a,b,val,step=step,format=fmt,key=k+label,help=help)
        return Section(v('Largeur du fond (m)',0.1,1000.,s.b,0.5,'%.2f','Largeur du lit mineur au fond.'),
          v('Talus H/V',0.,10.,s.z,0.25,'%.2f','Distance horizontale par mètre vertical.'),
          v('Manning lit mineur',0.01,0.2,s.n,0.005,'%.3f','Rugosité hydraulique (s/m^(1/3)).'),
          v('Pente (m/m)',0.00001,0.1,s.I,0.0001,'%.5f','Pente énergétique assimilée à la pente du lit.'),
          v('Hauteur de berge (m)',0.1,20.,s.H,0.1,'%.2f','Altitude du lit majeur par rapport au fond.'),
          v('Largeur de chaque lit majeur (m)',0.1,500.,s.L,1.,'%.2f','Deux banquettes symétriques horizontales.'),
          v('Manning lit majeur',0.01,0.3,s.nf,0.005,'%.3f','Rugosité des banquettes.'))
    c1,c2=st.columns(2)
    with c1:
        st.subheader('Avant restauration'); a=saisir(base,'a')
    with c2:
        st.subheader('Après restauration'); b=saisir(cible,'b')
    ra,rb=[calcul(Q,s,d50,tc) for s in (a,b)]
    hmax=max(a.H,b.H,ra['Hauteur (m)'],rb['Hauteur (m)']); xmax=max(s.b/2+s.z*s.H+s.L for s in (a,b))
    tabs=st.tabs(['Comparaison','Plusieurs débits','Effets isolés','Sédiments','Sensibilité','Validation','Profil CSV','Méthodes et limites','Chroniques réelles'])
    with tabs[0]:
        for c,s,r,label in zip(st.columns(2),(a,b),(ra,rb),('Avant','Après')):
            with c:
                st.subheader(label)
                st.plotly_chart(profil(s,r['Hauteur (m)'],[-1.05*xmax,1.05*xmax],[-0.05*hmax,1.2*hmax]),width='stretch',key='prof'+label)
                x,y=st.columns(2); x.metric('Hauteur normale',f"{r['Hauteur (m)']:.2f} m"); y.metric('Vitesse moyenne',f"{r['Vitesse moyenne (m/s)']:.2f} m/s")
                if Q>r['Débit plein bord (m³/s)']: st.warning('Lit majeur sollicité dans le modèle.')
                else: st.success('Écoulement contenu dans le lit mineur (plein bord inclus).')
        df=pd.DataFrame({'Avant':ra,'Après':rb}); df['Variation (%)']=100*(df['Après']-df['Avant'])/df['Avant'].replace(0,np.nan)
        st.dataframe(df.round(3),width='stretch',height=490); st.caption('Variation non définie si la valeur initiale est nulle. Profils sur des axes communs, avec exagération verticale possible.')
        export=pd.concat([pd.DataFrame({'Avant':asdict(a),'Après':asdict(b)}),pd.DataFrame({'Avant':{'Q (m³/s)':Q,'D50 (mm)':d50,'Seuil Shields':tc},'Après':{'Q (m³/s)':Q,'D50 (mm)':d50,'Seuil Shields':tc}}),df])
        st.download_button('Exporter paramètres et résultats',export.to_csv(sep=';').encode('utf-8-sig'),'HydroRestore_V4.csv','text/csv')
    with tabs[1]:
        st.subheader('Réponse hydraulique à différents débits')
        qmax=st.number_input('Débit maximal exploré (m³/s)',0.02,20000.,max(60.,2*Q),step=5.)
        qs=np.unique(np.r_[np.linspace(0.01,qmax,150),np.geomspace(0.01,qmax,60),[v for v in (debit(a.H,a),debit(b.H,b),Q) if v<=qmax]])
        rows=[]
        for label,s in [('Avant',a),('Après',b)]:
            for q in qs: rows.append({'Débit (m³/s)':q,'Scénario':label,**calcul(q,s,d50,tc)})
        sweep=pd.DataFrame(rows)
        metrics=['Hauteur (m)','Vitesse moyenne (m/s)','Contrainte lit mineur (Pa)','Débit lit majeur (%)']
        fig=make_subplots(rows=2,cols=2,subplot_titles=metrics)
        for j,m in enumerate(metrics):
            r,c=j//2+1,j%2+1
            for label,color in [('Avant','#69798b'),('Après','#087e89')]:
                d=sweep[sweep.Scénario==label]
                fig.add_trace(go.Scatter(x=d['Débit (m³/s)'],y=d[m],name=label,legendgroup=label,showlegend=j==0,line=dict(color=color)),row=r,col=c)
            fig.update_xaxes(title_text='Q (m³/s)',row=r,col=c)
            for s,color in [(a,'#69798b'),(b,'#087e89')]:
                qb=debit(s.H,s)
                if qb<=qmax: fig.add_vline(x=qb,line_dash='dot',line_color=color,row=r,col=c)
        fig.update_layout(height=650); st.plotly_chart(fig,width='stretch')
        st.caption('Pointillés : débits de plein bord. Balayage de débits stationnaires, pas un hydrogramme de crue.')
        st.download_button('Exporter les courbes',sweep.to_csv(index=False,sep=';').encode('utf-8-sig'),'HydroRestore_debits.csv','text/csv')
    with tabs[2]:
        st.subheader('Effet de chaque modification à partir de l’état initial')
        scenarios={'Initial':a,'Largeur seule':replace(a,b=b.b),'Talus seuls':replace(a,z=b.z),'Rugosité seule':replace(a,n=b.n),'Pente seule':replace(a,I=b.I),'Hauteur de berge seule':replace(a,H=b.H),'Largeur lit majeur seule':replace(a,L=b.L),'Rugosité lit majeur seule':replace(a,nf=b.nf),'Toutes modifications':b}
        iso=pd.DataFrame({name:calcul(Q,s,d50,tc) for name,s in scenarios.items()}).T
        m=st.selectbox('Indicateur', ['Hauteur (m)','Vitesse moyenne (m/s)','Contrainte lit mineur (Pa)','Débit plein bord (m³/s)'])
        fig=go.Figure(go.Bar(x=iso.index,y=iso[m],marker_color=['#69798b']+['#72aeb8']*(len(iso)-2)+['#087e89']))
        fig.update_layout(yaxis_title=m,height=380); st.plotly_chart(fig,width='stretch')
        st.dataframe(iso[['Hauteur (m)','Vitesse moyenne (m/s)','Contrainte lit mineur (Pa)','Débit plein bord (m³/s)']].round(3),width='stretch')
        st.caption('Analyse un facteur à la fois, autour du scénario initial. Les effets ne sont pas nécessairement additifs. La pente seule est un proxy, pas une simulation de méandres.')
    with tabs[3]:
        st.subheader('Mobilité potentielle des sédiments')
        for c,r,label in zip(st.columns(2),(ra,rb),('Avant','Après')):
            with c:
                st.markdown('**'+label+'**'); st.metric('Shields / seuil',f"{r['Rapport Shields / seuil']:.2f}")
                st.write('Seuil indicatif atteint ou dépassé.' if r['Rapport Shields / seuil']>=1 else 'Sous le seuil indicatif choisi.')
        st.markdown('**Débit indicatif de mise en mouvement du D50**')
        for label,sec in [('Avant',a),('Après',b)]:
            crit=critical_flow(sec,d50,tc)
            st.write(f'{label} : {crit:.3f} m³/s' if crit<=10000 else f'{label} : {crit:.3g} m³/s (hors plage de débit de l’interface)')
        st.caption('Seuil obtenu en inversant la contrainte moyenne du lit mineur ; ne constitue pas une prédiction du transport solide.')
        st.latex(r'\theta=\frac{\tau_{mineur}}{(\rho_s-\rho)gD_{50}}')
        st.warning('Proxy exploratoire : contrainte moyenne du lit mineur, non contrainte de peau locale. Ne prédit ni transport solide ni érosion des berges ; ne convient pas aux sédiments cohésifs. Densité des grains supposée 2650 kg/m³.')
    with tabs[4]:
        st.subheader('Sensibilité locale des résultats')
        st.caption('Variation d’un paramètre à la fois autour du scénario choisi ; le débit reste fixe. Ce ne sont pas des intervalles de confiance.')
        ref=a if st.radio('Scénario de référence',['Avant','Après'],horizontal=True,key='sens')=='Avant' else b
        pct=st.slider('Amplitude de perturbation (%)',5,50,20,5)
        metric=st.selectbox('Indicateur de sensibilité',['Hauteur (m)','Vitesse moyenne (m/s)','Contrainte lit mineur (Pa)','Débit plein bord (m³/s)'],key='sensmetric')
        r0=calcul(Q,ref,d50,tc)[metric]; rows=[]
        for k,label in [('b','Largeur du fond'),('z','Talus'),('n','Manning mineur'),('I','Pente'),('H','Hauteur de berge'),('L','Largeur majeur'),('nf','Manning majeur')]:
            v=getattr(ref,k)
            if v==0: continue
            row={'Paramètre':label}
            for sign in (-1,1):
                val=calcul(Q,replace(ref,**{k:v*(1+sign*pct/100)}),d50,tc)[metric]
                row[f'{sign*pct:+d} %']=100*(val/r0-1)
            rows.append(row)
        sens=pd.DataFrame(rows).set_index('Paramètre')
        fig=go.Figure()
        for col,color in zip(sens.columns,['#69798b','#087e89']):
            fig.add_bar(y=sens.index,x=sens[col],name=col,orientation='h',marker_color=color)
        fig.update_layout(barmode='group',xaxis_title='Variation du résultat (%)',height=420,legend_title='Perturbation du paramètre')
        st.plotly_chart(fig,width='stretch'); st.dataframe(sens.round(2),width='stretch')
        st.caption('Un talus nul est exclu des perturbations relatives. Les interactions entre paramètres ne sont pas testées.')
        st.download_button('Exporter la sensibilité',sens.to_csv(sep=';').encode('utf-8-sig'),'sensibilite.csv','text/csv')
    with tabs[5]:
        st.subheader('Vérification du moteur hydraulique')
        tests=validation()
        st.dataframe(tests,width='stretch',hide_index=True)
        if tests['Réussi'].all(): st.success('Tous les tests numériques de référence sont réussis.')
        else: st.error('Au moins un test a échoué.')
        st.caption('Cas analytiques construits indépendamment du solveur. Cela ne remplace ni une calibration ni une validation sur mesures de terrain.')
        st.download_button('Exporter les tests',tests.to_csv(index=False,sep=';').encode('utf-8-sig'),'validation.csv','text/csv')
    with tabs[6]:
        st.subheader('Importer un profil topographique en travers')
        st.caption('CSV à deux colonnes x,z en mètres ; x strictement croissant, extrémités au-dessus du niveau étudié. Calcul en rugosité uniforme, sans subdivision du lit majeur. Module distinct de la comparaison paramétrique.')
        st.download_button('Exemple CSV fictif', 'x,z\n-12,3\n-6,2\n-4,0\n4,0\n6,2\n12,3\n','profil_exemple.csv','text/csv')
        import_guide(st, 'topo', 'legacy')
        f=st.file_uploader('Profil CSV',type=['csv'])
        nn=st.number_input('Manning du profil',0.01,0.3,0.035,step=0.005,format='%.3f')
        slope=st.number_input('Pente du profil (m/m)',0.00001,0.1,0.001,step=0.0001,format='%.5f')
        if f is not None:
            try:
                d=pd.read_csv(f,sep=None,engine='python'); x=d['x'].to_numpy(float); z=d['z'].to_numpy(float)
                level,area,perim=solve_profile(Q,x,z,nn,slope)
                st.write(f'Niveau : {level:.3f} m ; profondeur maximale : {level-min(z):.3f} m ; vitesse moyenne : {Q/area:.3f} m/s')
                fig=go.Figure(go.Scatter(x=x,y=z,mode='lines+markers',name='Terrain'))
                for i,(xx,zz) in enumerate(wet_segments(x,z,level)):
                    fig.add_trace(go.Scatter(x=[xx[0],xx[0],xx[1],xx[1]],y=[level,zz[0],zz[1],level],fill='toself',mode='lines',line=dict(width=0),fillcolor='rgba(33,147,206,.38)',showlegend=False))
                fig.update_layout(xaxis_title='Distance (m)',yaxis_title='Altitude (m)',height=420)
                st.plotly_chart(fig,width='stretch')
                st.write(f'Section mouillée : {area:.3f} m² ; périmètre : {perim:.3f} m')
            except (ValueError,KeyError,TypeError) as e: st.error(str(e))
    with tabs[7]:
        st.markdown('''### Modèle hydraulique
Sections prismatiques, symétriques, pente constante, écoulement permanent et uniforme. Le lit majeur est représenté par deux banquettes horizontales bornées par des parois verticales fictives. Les débitances des sous-sections sont additionnées ; les interfaces verticales internes ne sont pas des périmètres solides. Pas d’échange de quantité de mouvement entre sous-sections.
''')
        st.latex(r'Q=\sqrt{I}\sum_i\frac{A_i R_i^{2/3}}{n_i},\quad R_i=A_i/P_i')
        st.latex(r'V=Q/A,\quad Fr=V/\sqrt{gA/T},\quad \tau_i=\rho g R_i I')
        st.markdown('**Résolution :** recherche numérique de la hauteur normale par Brent. **Limites :** pas de remous, de propagation de crue, de topographie réelle, de vitesse locale, ni de diagnostic biologique. Le Froude global est indicatif en section composée. Les valeurs initiales et le seuil de Shields sont des hypothèses de démonstration ; aucune calibration terrain. Les hauteurs des deux scénarios sont relatives à leurs fonds respectifs.')
        st.markdown('**Références :** [USACE, HEC-RAS – subdivision des sections](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.6/theoretical-basis-for-one-dimensional-and-two-dimensional-hydrodynamic-calculations/1d-steady-flow-water-surface-profiles/cross-section-subdivision-for-conveyance-calculations) ; [USGS – seuils de mobilité des sédiments](https://pubs.usgs.gov/sir/2008/5093/table7.html). Le seuil de 0,045 demeure un choix de scénario et non une constante universelle.')
        st.markdown('**Contrôle numérique :** écart entre débit demandé et débit recalculé.')
        st.write({label:float(abs(debit(r['Hauteur (m)'],s)-Q)) for label,s,r in [('Avant',a,ra),('Après',b,rb)]})

    with tabs[8]:
        hydrology_tab(st,a,b,d50,tc)



# --- V6 : espace de travail hydromorphologique ---
import io
import json
from datetime import date

VERSION = '15.0'
from functools import lru_cache
import zipfile
COLORS = {'Avant':'#66788a', 'Après':'#087f85'}
LIMITS = ('Diagnostic local : modèle 1D permanent et uniforme, sans remous dans ce module. Pas de propagation de crue, '
          'de transport solide calculé ni de diagnostic biologique. Les profils de démonstration sont fictifs. '
          'Ne pas utiliser seul pour dimensionner des travaux ou évaluer le risque d’inondation.')

@dataclass(frozen=True)
class ReachProfile(Topo):
    nright: float = .065
    connected: bool = True


def make_profile(x,z,left,right,n,nf,nright,I,source,connected=True):
    if len(x)>2000: raise ValueError('2000 points maximum par profil : simplifier le levé.')
    if not all(np.isfinite([left,right,n,nf,nright,I])) or not (.01<=n<=.3 and .01<=nf<=.3 and .01<=nright<=.3 and .00001<=I<=.1):
        raise ValueError('Rugosités entre 0,01 et 0,30 ; pente entre 0,00001 et 0,1 m/m.')
    a=topo_prepare(x,z,left,right,n,nf,I,source)
    x=np.array(a.x); z=np.array(a.z)
    if min(z[(x>=left)&(x<=right)])>min(z)+1e-10:
        raise ValueError('Le point le plus bas doit être dans le lit mineur.')
    return ReachProfile(**asdict(a),nright=float(nright),connected=bool(connected))


def default_profile(after=False,irregular=False):
    t=topo_csv_example(after) if irregular else topo_example(after)
    d=asdict(t); d['source']='Profil irrégulier de démonstration (fictif)' if irregular else t.source
    return make_profile(**{k:d[k] for k in ['x','z','left','right','n','nf','I','source']},nright=t.nf)


def active_segments(s,h):
    x=np.asarray(s.x); z=np.asarray(s.z)
    wet=(np.minimum(z[:-1],z[1:])<h)
    if not s.connected: return wet
    anchor=int(np.argmin(np.where((x>=s.left)&(x<=s.right),z,np.inf)))
    connected=np.zeros(len(x)-1,dtype=bool)
    for i in range(anchor-1,-1,-1):
        if z[i+1]>=h: break
        connected[i]=wet[i]
    for i in range(anchor,len(x)-1):
        if z[i]>=h: break
        connected[i]=wet[i]
    return connected


@lru_cache(maxsize=256)
def panel_indices(s):
    """Split elevated horizontal benches internal to each roughness zone.
    No fictitious vertical interfaces count toward wetted perimeter.
    """
    x=np.asarray(s.x); z=np.asarray(s.z); m=(x[:-1]+x[1:])/2
    zones=[np.flatnonzero(m<s.left),np.flatnonzero((m>=s.left)&(m<=s.right)),np.flatnonzero(m>s.right)]
    out=[]
    for idx,n in zip(zones,(s.nf,s.n,s.nright)):
        if not len(idx):out.append([]);continue
        lo,hi=int(idx[0]),int(idx[-1])+1; cuts={lo,hi}; floor=min(z[lo:hi+1])
        flat=(np.abs(np.diff(z))<=1e-10)&(z[:-1]>floor+1e-9)
        for i in range(lo,hi):
            if flat[i]:
                if i==lo or not flat[i-1]: cuts.add(i)
                if i==hi-1 or not flat[i+1]: cuts.add(i+1)
        c=sorted(cuts);out.append([(i,j,n) for i,j in zip(c,c[1:])])
    return out


def segment_geometry(s,h):
    x=np.asarray(s.x); z=np.asarray(s.z); dx=np.diff(x); dz=np.diff(z)
    d1=h-z[:-1]; d2=h-z[1:]; lo=np.minimum(d1,d2); hi=np.maximum(d1,d2)
    f=np.ones_like(dx); partial=(lo<0)&(hi>0); f[hi<=0]=0; f[partial]=hi[partial]/(hi[partial]-lo[partial]); f[~active_segments(s,h)]=0
    return dx*f*(np.maximum(d1,0)+np.maximum(d2,0))/2,np.hypot(dx,dz)*f,dx*f


def panel_parts(s,h):
    A,P,T=segment_geometry(s,h)
    return [[(float(A[i:j].sum()),float(P[i:j].sum()),float(T[i:j].sum()),n) for i,j,n in group] for group in panel_indices(s)]


def reach_parts(s,h):
    return [(sum(v[0] for v in group),sum(v[1] for v in group),sum(v[2] for v in group),n) for group,n in zip(panel_parts(s,h),(s.nf,s.n,s.nright))]


def reach_zone_flows(s,h):
    return [np.sqrt(s.I)*sum(a*(a/p)**(2/3)/n for a,p,w,n in group if a>0 and p>0) for group in panel_parts(s,h)]


def reach_flow(s,h):
    return sum(reach_zone_flows(s,h))


@lru_cache(maxsize=64)
def stage_brackets(s):
    # Sample each continuous interval independently. Do not bracket across
    # a connectivity jump or a horizontal segment newly wetted.
    low,high,_,_=topo_levels(s)
    levels=np.unique(np.r_[low,np.asarray(s.z)[(np.asarray(s.z)>low)&(np.asarray(s.z)<high)],high])
    exact=[(float(h),reach_flow(s,float(h))) for h in levels]
    segments=[]
    for l,r in zip(levels,levels[1:]):
        if r<=l:continue
        x=np.linspace(np.nextafter(l,r),np.nextafter(r,l),9)
        y=np.array([reach_flow(s,float(h)) for h in x]);segments.extend((float(x1),float(x2),float(q1),float(q2)) for x1,x2,q1,q2 in zip(x,x[1:],y,y[1:]))
    return np.asarray(exact),np.asarray(segments).reshape(-1,4)


def normal_stage(s,Q):
    exact,segments=stage_brackets(s); roots=[]
    close=np.abs(exact[:,1]-Q)<=max(1e-9,1e-10*Q)
    roots.extend(exact[close,0].tolist())
    if len(segments):
        l,r,ql,qr=segments.T
        candidates=np.flatnonzero((np.minimum(ql,qr)<=Q)&(np.maximum(ql,qr)>=Q))
        for i in candidates:
            if l[i]>=r[i]:continue
            try:
                h=brentq(lambda h:reach_flow(s,h)-Q,l[i],r[i],xtol=1e-12)
                if np.isclose(reach_flow(s,h),Q,rtol=1e-7,atol=1e-8):roots.append(h)
            except ValueError:pass
    unique=[]
    for h in sorted(roots):
        if not unique or abs(h-unique[-1])>1e-7:unique.append(h)
    if not unique:raise ValueError('Aucune hauteur normale résolue : vérifier les transitions ou la capacité du profil.')
    if len(unique)>1:raise ValueError('Plusieurs hauteurs normales détectées : régime ambigu, résultat non fourni.')
    return unique[0]


def reach_result(s,Q,d50,tc):
    low,high,bl,br=topo_levels(s); cap=reach_flow(s,high)
    if not 0<Q<cap: raise ValueError(f'Débit hors domaine (limite topographique : {cap:.2f} m³/s).')
    h=normal_stage(s,float(Q))
    qr=reach_flow(s,h)
    if not np.isclose(qr,Q,rtol=1e-6,atol=1e-7): raise ValueError('Transition de connectivité non résolue : aucun résultat fourni.')
    p=reach_parts(s,h); A=sum(t[0] for t in p); P=sum(t[1] for t in p); T=sum(t[2] for t in p)
    if min(A,P,T)<=0: raise ValueError('Section active nulle.')
    a,pm,_,_=p[1]; tau=RHO*G*s.I*a/pm if pm else 0.
    qi=reach_zone_flows(s,h)
    total_area=profile_geometry(s.x,s.z,h)[0]
    return {'Cote eau (m)':h,'Hauteur max (m)':h-low,'Vitesse moyenne (m/s)':Q/A,'Section active (m²)':A,'Largeur active (m)':T,'Rayon hydraulique (m)':A/P,'Froude global indicatif':Q/A/np.sqrt(G*A/T),'Contrainte mineure (Pa)':tau,'Shields / seuil':tau/(1650*G*d50/1000*tc),'Puissance spécifique (W/m²)':RHO*G*Q*s.I/T,'Débit majeur gauche (%)':100*qi[0]/Q,'Débit majeur droit (%)':100*qi[2]/Q,'Débit majeur total (%)':100*(qi[0]+qi[2])/Q,'Surface potentielle isolée (m²)':max(0,total_area-A),'Sollicitation gauche':float(qi[0]>1e-9),'Sollicitation droite':float(qi[2]>1e-9),'Seuil cote berge gauche (m³/s)':reach_flow(s,bl),'Seuil cote berge droite (m³/s)':reach_flow(s,br),'Résidu débit (m³/s)':abs(qr-Q)}


def modify_profile(s,action,amount):
    x=np.asarray(s.x,dtype=float); z=np.asarray(s.z,dtype=float).copy(); l,r=s.left,s.right
    if action=='Élargir le lit (%)':
        factor=1+amount/100; c=(l+r)/2; lx=c+(l-c)*factor; rx=c+(r-c)*factor
        x=np.interp(x,[x[0],l,r,x[-1]],[x[0],lx,rx,x[-1]]) if x[0]<lx<rx<x[-1] else x
        if not x[0]<lx<rx<x[-1]: raise ValueError('Élargissement au-delà du profil levé.')
        l,r=lx,rx
    elif action=='Abaisser les banquettes (m)':
        # Abaissement local de la berge et du lit majeur, décroissant jusqu’aux extrémités.
        w=np.interp(x,[x[0],l,(l+r)/2,r,x[-1]],[0,1,0,1,0]); z-=amount*w
    elif action=='Rehausser le fond (m)':
        w=np.interp(x,[x[0],l,(l+r)/2,r,x[-1]],[0,0,1,0,0]); z+=amount*w
    elif action=='Augmenter la rugosité mineure (%)':
        return make_profile(x,z,l,r,s.n*(1+amount/100),s.nf,s.nright,s.I,'Scénario modifié : '+action,s.connected)
    return make_profile(x,z,l,r,s.n,s.nf,s.nright,s.I,'Scénario modifié : '+action,s.connected)


def compare(s1,s2,Q,d50,tc,aligned=False):
    a,b=reach_result(s1,Q,d50,tc),reach_result(s2,Q,d50,tc)
    d=pd.DataFrame({'Avant':a,'Après':b}); d['Écart']=d['Après']-d['Avant']; d['Variation (%)']=100*d['Écart']/d['Avant'].replace(0,np.nan)
    # Pas de pourcentage de cote altimétrique (dépend du référentiel) ou d'indicateur booléen.
    for k in d.index:
        if k.startswith(('Cote eau','Sollicitation','Résidu','Débit majeur')): d.loc[k,'Variation (%)']=np.nan
    if not aligned and 'Cote eau (m)' in d.index:d.loc['Cote eau (m)','Écart']=np.nan
    return d


def section_frame(s): return pd.DataFrame({'x':s.x,'z':s.z})


def reach_fig(s,h=None,name='Profil'):
    fig=go.Figure(); x=np.asarray(s.x); z=np.asarray(s.z)
    if h is not None:
        mask=active_segments(s,h)
        wx=[];wz=[]
        for i in np.flatnonzero(mask):
            for xx,zz in wet_segments(x[i:i+2],z[i:i+2],h):
                wx.extend([xx[0],xx[0],xx[1],xx[1],xx[0],None]);wz.extend([h,zz[0],zz[1],h,h,None])
        fig.add_trace(go.Scatter(x=wx,y=wz,fill='toself',mode='lines',line=dict(width=0),fillcolor='rgba(30,151,192,.35)',hoverinfo='skip',showlegend=False))
    fig.add_scatter(x=x,y=z,mode='lines+markers',name=name,line=dict(color='#705b42',width=2),marker=dict(size=4))
    for v in [s.left,s.right]: fig.add_vline(x=v,line_dash='dot',line_color='#84949a')
    fig.update_layout(height=345,margin=dict(l=45,r=15,t=15,b=45),xaxis_title='Distance transversale (m)',yaxis_title='Cote (m)',showlegend=False)
    return fig


def overlay_fig(a,b):
    fig=go.Figure()
    for s,name in [(a,'Avant'),(b,'Après')]: fig.add_scatter(x=s.x,y=s.z,mode='lines+markers',name=name,line=dict(color=COLORS[name],width=3,dash='dash' if name=='Avant' else 'solid'),marker=dict(size=4))
    fig.update_layout(height=400,xaxis_title='Distance transversale (m)',yaxis_title='Cote (m)',legend=dict(orientation='h'),margin=dict(t=25,b=45)); return fig


def project_bytes(p):
    return json.dumps({'schema':1,'version':VERSION,'nom':p['nom'],'Q':p['Q'],'d50':p['d50'],'tc':p['tc'],'avant':asdict(p['avant']),'apres':asdict(p['apres'])},ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8')


def read_project(raw):
    if len(raw)>1_000_000: raise ValueError('Fichier projet trop volumineux.')
    p=json.loads(raw); out={k:p[k] for k in ['nom','Q','d50','tc']}
    if p.get('schema')!=1: raise ValueError('Version de fichier projet non prise en charge.')
    out['nom']=str(out['nom'])[:120]
    for k,lo,hi in [('Q',.01,10000),('d50',.1,500),('tc',.01,.2)]:
        out[k]=float(out[k]);
        if not lo<=out[k]<=hi: raise ValueError('Paramètre hors plage : '+k)
    for k in ['avant','apres']:
        d=p[k]; out[k]=make_profile(**{x:d[x] for x in ['x','z','left','right','n','nf','nright','I','source','connected']})
    return out


def profile_from_dict(d):
    return make_profile(**{k:d[k] for k in ('x','z','left','right','n','nf','nright','I','source','connected')})


def current_reach_profile(value):
    """Streamlit reruns redefine dataclasses; restore older session instances safely."""
    from dataclasses import is_dataclass
    if isinstance(value, ReachProfile):
        return value
    if is_dataclass(value) and not isinstance(value, type) and type(value).__name__ == 'ReachProfile':
        try:
            return profile_from_dict(asdict(value))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('Profil conservé en session invalide : '+str(exc)) from exc
    raise ValueError('Deux profils valides par section.')


def restore_session_profiles(state):
    """Rebind profile objects without clearing project data or calculated tables."""
    from dataclasses import is_dataclass
    def visit(value):
        if is_dataclass(value) and not isinstance(value,type) and type(value).__name__=='ReachProfile':
            return current_reach_profile(value)
        if isinstance(value,dict):
            return {k:visit(v) for k,v in value.items()}
        if isinstance(value,list):
            return [visit(v) for v in value]
        if isinstance(value,tuple):
            return tuple(visit(v) for v in value)
        return value
    keys=('project6','troncon11','variants9','editor7','cal9')
    restored={k:visit(state[k]) for k in keys if k in state}
    for k,v in restored.items(): state[k]=v


def variant_base(p):
    return hashlib.sha256(json.dumps(asdict(p['avant']),sort_keys=True).encode()).hexdigest()


def workspace_bytes(p,state):
    raw=state.get('rawhyd10'); ed=state.get('editor7'); variants=state.get('variants9',{}) if state.get('variantsbase9')==variant_base(p) else {}
    archive={'schema':2,'version':VERSION,'project':json.loads(project_bytes(p)),'variantes':{k:asdict(v) for k,v in variants.items()},'metadata':state.get('metadata10',{})}
    if raw is not None:
        d,source,start,end=raw
        archive['hydrologie']={'source':source,'debut':str(start),'fin':str(end),'observations':json.loads(d[['date','Q']].to_json(orient='records',date_format='iso'))}
    if ed and ed.get('signature')==(p['avant'],p['apres']):
        archive['atelier']={'base':asdict(ed['base']),'draft':asdict(ed['draft']),'steps':[[asdict(pr),str(label)] for pr,label in ed['steps']]}
    if state.get('troncon11') is not None: archive['troncon11']=troncon_pack(state['troncon11'])
    cfg=pack14_settings(state)
    if cfg:archive['reglages14']=cfg
    if state.get('gis15') is not None and state.get('troncon11') is not None:
        try:archive['sig15']=gis_validate(state['gis15'],state['troncon11']['sections'])
        except (ValueError,TypeError,KeyError):pass
    return json.dumps(archive,ensure_ascii=False,allow_nan=False).encode('utf-8')


def read_workspace(raw):
    if len(raw)>12_000_000:raise ValueError('Projet trop volumineux (12 Mo max).')
    data=json.loads(raw)
    if data.get('schema')==1:return read_project(raw),{}
    if data.get('schema')!=2:raise ValueError('Schéma de projet non reconnu.')
    p=read_project(json.dumps(data['project']).encode()); state={}; variants=data.get('variantes',{})
    if len(variants)>8:raise ValueError('8 variantes maximum.')
    state['variants9']={str(k)[:60]:profile_from_dict(v) for k,v in variants.items() if k not in ('Avant','Après')};state['variantsbase9']=variant_base(p)
    meta=data.get('metadata',{});state['metadata10']={str(k)[:50]:str(v)[:1000] for k,v in meta.items()}
    if 'hydrologie' in data:
        h=data['hydrologie'];d=clean_daily(pd.DataFrame(h['observations']));start,end=study_bounds(d,h['debut'],h['fin'])
        if len(d)>3653 or not d.date.between(start,end).all():raise ValueError('Chronique hors période ou trop longue.')
        state['rawhyd10']=(d,str(h['source'])[:200],start.date(),end.date())
    if 'atelier' in data:
        ed=data['atelier'];steps=ed['steps']
        if len(steps)>30:raise ValueError('30 interventions maximum.')
        state['editor7']={'signature':(p['avant'],p['apres']),'base':profile_from_dict(ed['base']),'draft':profile_from_dict(ed['draft']),'steps':[(profile_from_dict(pr),str(label)[:500]) for pr,label in steps],'serial':0}
    if 'troncon11' in data:state['troncon11']=troncon_unpack(data['troncon11'])
    unpack14_settings(data.get('reglages14'),state)
    if 'sig15' in data:
        if 'troncon11' not in state:raise ValueError('Cartographie sans tronçon.')
        state['gis15']=gis_validate(data['sig15'],state['troncon11']['sections'])
    return p,state


def common_daily(d,a,b,d50,tc):
    d=clean_daily(d); out=d.copy(); maps={}
    for s,name in [(a,'Avant'),(b,'Après')]:
        vals={}
        for q in d.Q.unique():
            if q==0: vals[q]=(0.,0.,0.,0.); continue
            try:
                r=reach_result(s,q,d50,tc); vals[q]=(r['Sollicitation gauche'],r['Sollicitation droite'],float(r['Shields / seuil']>=1),float(r['Débit majeur total (%)']>1e-7))
            except ValueError: vals[q]=(np.nan,)*4
        flags=pd.DataFrame([vals[q] for q in d.Q],columns=['gauche','droite','mobilité','majeur']); maps[name]=flags
        for k in flags: out[name+' '+k]=flags[k]
    out['Commun']=maps['Avant'].notna().all(axis=1)&maps['Après'].notna().all(axis=1)
    return out


def study_bounds(d,start=None,end=None):
    if not len(d):raise ValueError('Chronique vide.')
    start=pd.Timestamp(start if start is not None else date(int(d.date.min().year),1,1)).normalize()
    end=pd.Timestamp(end if end is not None else date(int(d.date.max().year),12,31)).normalize()
    if not 0<=(end-start).days<=3660:raise ValueError('Période d’étude invalide ou supérieure à dix ans.')
    return start,end


def coverage(out,start=None,end=None):
    start,end=study_bounds(out,start if start is not None else out.attrs.get('start'),end if end is not None else out.attrs.get('end'))
    obs=out.loc[out.date.between(start,end)]; n=len(obs); common=int(obs.Commun.sum()) if 'Commun' in obs else 0; expected=(end-start).days+1
    return {'Jours attendus':expected,'Jours observés':n,'Jours manquants':expected-n,'Jours communs':common,'Couverture observations (%)':100*n/expected,'Couverture commune (%)':100*common/n if n else np.nan,'Couverture totale modèle (%)':100*common/expected}


def period_stats(out,monthly=False):
    start,end=study_bounds(out,out.attrs.get('start'),out.attrs.get('end'));rows=[]; freq='M' if monthly else 'Y'
    for per in pd.period_range(start,end,freq=freq):
        lo=max(start,per.start_time);hi=min(end,per.end_time.normalize());g=out[out.date.between(lo,hi)];common=g[g.Commun];n=len(common)
        row={'Période':str(per),**(coverage(g,lo,hi) if len(g) else {'Jours attendus':(hi-lo).days+1,'Jours observés':0,'Jours manquants':(hi-lo).days+1,'Jours communs':0,'Couverture observations (%)':0.,'Couverture commune (%)':np.nan,'Couverture totale modèle (%)':0.}),'Q moyen observé (m³/s)':g.Q.mean()}
        for name in ['Avant','Après']:
            row[name+' jours modélisés']=int(g[name+' majeur'].count())
            for k in ['majeur','mobilité','gauche','droite']:
                row[name+' '+k+' (j)']=int(common[name+' '+k].sum()) if n else np.nan
                row[name+' '+k+' (%)']=100*common[name+' '+k].mean() if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def episodes(out,indicator='majeur'):
    rows=[]
    for name in ['Avant','Après']:
        dates=out.loc[out.Commun & out[name+' '+indicator].eq(1),'date'].sort_values()
        for _,g in dates.groupby(dates.diff().dt.days.ne(1).cumsum()):
            rows.append({'Scénario':name,'Indicateur':indicator,'Début':g.min(),'Fin':g.max(),'Durée observée (j)':len(g)})
    return pd.DataFrame(rows,columns=['Scénario','Indicateur','Début','Fin','Durée observée (j)'])


def png_profile(a,b):
    from matplotlib.figure import Figure
    f=Figure(figsize=(10,4)); ax=f.subplots()
    for s,name in [(a,'Avant'),(b,'Après')]: ax.plot(s.x,s.z,label=name,color=COLORS[name],lw=2)
    ax.set(xlabel='Distance transversale (m)',ylabel='Cote (m)',title='HydroRestore — comparaison des profils'); ax.legend(); ax.grid(alpha=.2); f.tight_layout(); buf=io.BytesIO(); f.savefig(buf,format='png',dpi=180); return buf.getvalue()


def report_pdf(p,df,hyd=None,source="",aligned=False,science=None,state=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_pdf import PdfPages
    import textwrap
    buf=io.BytesIO()
    with PdfPages(buf) as pdf:
        f=Figure(figsize=(8.27,11.69)); ax=f.add_axes([.09,.08,.82,.84]); ax.axis('off'); f.text(.09,.95,'HydroRestore | Diagnostic exploratoire',fontsize=18,color='#123c43',weight='bold')
        f.text(.09,.92,p['nom'][:90],fontsize=12); f.text(.09,.89,f"Version {VERSION}  •  Q = {p['Q']:.3g} m³/s  •  D50 = {p['d50']:.3g} mm  •  Shields = {p['tc']:.3g}",fontsize=9)
        a,b=p['avant'],p['apres']; y=.83
        for name,s in [('Avant',a),('Après',b)]:
            for line in textwrap.wrap(f'{name} : {s.source} | n gauche={s.nf:.3f}, mineur={s.n:.3f}, droite={s.nright:.3f}, I={s.I:.5f}; connectivité={s.connected}',96): f.text(.09,y,line,fontsize=9); y-=.023
        selected=['Hauteur max (m)','Vitesse moyenne (m/s)','Section active (m²)','Contrainte mineure (Pa)','Débit majeur total (%)','Shields / seuil','Puissance spécifique (W/m²)']
        t=ax.table(cellText=[[k,f'{df.loc[k,"Avant"]:.3f}',f'{df.loc[k,"Après"]:.3f}'] for k in selected],colLabels=['Indicateur','Avant','Après'],colWidths=[.60,.20,.20],cellLoc='left',bbox=[0,.47,1,.29]); t.auto_set_font_size(False);t.set_fontsize(9)
        for (i,j),cell in t.get_celld().items():
            cell.set_edgecolor('#dbe3e5'); cell.set_facecolor('#123c43' if i==0 else ('#f2f7f7' if i%2 else 'white')); cell.get_text().set_color('white' if i==0 else '#17343b')
        ax2=f.add_axes([.14,.28,.74,.18]);
        for s,name in [(a,'Avant'),(b,'Après')]: ax2.plot(s.x,s.z,label=name,color=COLORS[name],lw=2)
        ax2.set(xlabel='Distance (m)',ylabel='Cote (m)'); ax2.legend(fontsize=8); ax2.grid(alpha=.2)
        f.text(.09,.20,'Limites et conditions d’interprétation',fontsize=11,weight='bold',color='#123c43')
        f.text(.09,.18,'\n'.join(textwrap.wrap(LIMITS+' Connectivité latérale locale seulement ; aucune validation terrain indépendante.',100)),fontsize=8,va='top',linespacing=1.5)
        pdf.savefig(f)
        if hyd is not None or aligned: report_extra_pages(pdf,p,hyd,source,aligned)
        if science: report_science10(pdf,science)
        if state is not None:report_long14(pdf,p,state)
    return buf.getvalue()


def v6_tests():
    rows=[]
    def check(name,v): rows.append({'Test':name,'Réussi':bool(v)})
    a=default_profile(); b=default_profile(True)
    for s in [a,b]:
        q=20.; old=topo_result(s,q,20,.045); new=reach_result(s,q,20,.045)
        check('Profil simple : cote identique à V5.2 '+s.source,np.isclose(old['Cote eau (m)'],new['Cote eau (m)']))
        check('Conservation Q '+s.source,new['Résidu débit (m³/s)']<1e-6)
    pocket=make_profile([-10,-8,-6,-4,-2,0,2,4,8,10],[6,0.5,3,2,1,0,1,2,3,6],-4,4,.03,.065,.09,.001,'Test')
    check('Dépression déconnectée exclue',reach_parts(pocket,1.5)[0][0]==0 and profile_geometry(pocket.x,pocket.z,1.5)[0]>sum(v[0] for v in reach_parts(pocket,1.5)))
    check('Dépression reconnectée au-dessus du seuil',reach_parts(pocket,3.5)[0][0]>0)
    check('Rugosités indépendantes',reach_flow(replace(a,nright=.12),3)<reach_flow(a,3))
    p={'nom':'Test','Q':20.,'d50':20.,'tc':.045,'avant':a,'apres':b}; check('Sauvegarde / ouverture du projet',read_project(project_bytes(p))==p)
    w=modify_profile(a,'Élargir le lit (%)',20); check('Éditeur : largeur accrue',np.isclose(w.right-w.left,1.2*(a.right-a.left)))
    d=pd.DataFrame({'date':pd.date_range('2024-01-01',periods=4),'Q':[0,10,20,1e8]}); out=common_daily(d,a,b,20,.045); stats=period_stats(out)
    check('Domaine commun : exclusion débit extrême',int(stats['Jours communs'].iloc[0])==3)
    check('Débit nul conservé',bool(out.Commun.iloc[0]) and out['Avant majeur'].iloc[0]==0)
    return pd.DataFrame(rows)


def excel_export(p,df):
    buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine='openpyxl') as w:
        df.to_excel(w,sheet_name='Diagnostic')
        for k in ['avant','apres']:section_frame(p[k]).to_excel(w,sheet_name=k.capitalize(),index=False)
        pd.DataFrame({'Paramètre':['Projet','Q (m³/s)','D50 (mm)','Shields','Version','Limites'],'Valeur':[p['nom'],p['Q'],p['d50'],p['tc'],VERSION,LIMITS]}).to_excel(w,sheet_name='Contexte',index=False)
        from openpyxl.styles import Font, PatternFill, Alignment
        for ws in w.book.worksheets:
            ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='123C43');cell.font=Font(color='FFFFFF',bold=True)
            for col in ws.columns:
                width=min(65,max(14,max(len(str(c.value or '')) for c in col)+2));ws.column_dimensions[col[0].column_letter].width=width
            for row in ws.iter_rows(min_row=2):
                for c in row:
                    if c.data_type=='f':c.data_type='s'
                    if isinstance(c.value,float):c.number_format='0.000'
                    if isinstance(c.value,str) and len(c.value)>60:c.alignment=Alignment(wrap_text=True);ws.row_dimensions[c.row].height=90
    return buf.getvalue()


def dashboard_fig(a,b,h=None):
    """Overlay of the current terrain profiles and the calculated active water area (after)."""
    fig=go.Figure()
    floor=min(min(a.z),min(b.z))-.25
    xx=list(b.x); zz=list(b.z)
    fig.add_trace(go.Scatter(x=xx+[xx[-1],xx[0],xx[0]],y=zz+[floor,floor,zz[0]],
        fill='toself',fillcolor='rgba(151,124,88,.19)',mode='lines',line=dict(width=0),
        hoverinfo='skip',showlegend=False))
    if h is not None:
        x=np.asarray(b.x); z=np.asarray(b.z)
        wx=[]; wz=[]; sx=[]; sy=[]
        for i in np.flatnonzero(active_segments(b,h)):
            for (x1,x2),(z1,z2) in wet_segments(x[i:i+2],z[i:i+2],h):
                wx.extend([x1,x1,x2,x2,x1,None]);wz.extend([h,z1,z2,h,h,None])
                sx.extend([x1,x2,None]);sy.extend([h,h,None])
        if wx:
            fig.add_trace(go.Scatter(x=wx,y=wz,fill='toself',mode='lines',line=dict(width=0),
                fillcolor='rgba(58,157,196,.46)',name='Eau active — après',hoverinfo='skip'))
            fig.add_trace(go.Scatter(x=sx,y=sy,mode='lines',line=dict(color='#247fa6',width=2),showlegend=False,hoverinfo='skip'))
    fig.add_scatter(x=a.x,y=a.z,name='Avant',mode='lines',line=dict(color='#778692',width=2.5,dash='dash'),hovertemplate='x : %{x:.2f} m<br>Cote : %{y:.2f} m<extra>Avant</extra>')
    fig.add_scatter(x=b.x,y=b.z,name='Après',mode='lines',line=dict(color='#8b744f',width=3),hovertemplate='x : %{x:.2f} m<br>Cote : %{y:.2f} m<extra>Après</extra>')
    fig.update_layout(height=310,margin=dict(l=50,r=18,t=10,b=60),
        paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(title='Distance transversale (m)',gridcolor='rgba(130,150,155,.15)',zeroline=False),
        yaxis=dict(title='Cote (m)',range=[floor,max(max(a.z),max(b.z),h if h is not None else floor)+.25],gridcolor='rgba(130,150,155,.15)',zeroline=False),
        legend=dict(orientation='h',x=0,y=1.03,yanchor='bottom',font=dict(size=11)),hovermode='closest')
    return fig


# --- V7 : atelier de restauration et terrassement ---

def rebuild_profile(s,x,z,left=None,right=None,source='Scénario édité V7',**params):
    return make_profile(x,z,s.left if left is None else left,s.right if right is None else right,
        params.get('n',s.n),params.get('nf',s.nf),params.get('nright',s.nright),params.get('I',s.I),source,s.connected)


def local_reprofile(s,x1,x2):
    """Replace a portion of the section by a straight slope between its two existing ends."""
    if not s.x[0]<=x1<x2<=s.x[-1]: raise ValueError('Intervalle de reprofilage hors du levé ou nul.')
    x=np.unique(np.r_[s.x,x1,x2]); z=np.interp(x,s.x,s.z)
    mask=(x>=x1)&(x<=x2); z[mask]=np.interp(x[mask],[x1,x2],np.interp([x1,x2],s.x,s.z))
    return rebuild_profile(s,x,z,source='Scénario V7 – reprofilage')


def local_bench(s,x1,x2,x3,x4,level):
    """Flat bench between x2 and x3, linear connections at the outer anchors."""
    if not s.x[0]<=x1<x2<x3<x4<=s.x[-1] or not np.isfinite(level): raise ValueError('Quatre abscisses strictement croissantes dans le levé et une cote finie sont nécessaires.')
    x=np.unique(np.r_[s.x,x1,x2,x3,x4]); z=np.interp(x,s.x,s.z); mask=(x>=x1)&(x<=x4)
    z[mask]=np.interp(x[mask],[x1,x2,x3,x4],[np.interp(x1,s.x,s.z),level,level,np.interp(x4,s.x,s.z)])
    return rebuild_profile(s,x,z,source='Scénario V7 – banquette')


def local_cap(s,x1,x2,level):
    """Lower ground above a target within a bounded interval; insert exact intersections."""
    if not s.x[0]<=x1<x2<=s.x[-1] or not np.isfinite(level): raise ValueError('Intervalle ou cote d’arasement invalide.')
    if max(np.interp([x1,x2],s.x,s.z))>level+1e-9: raise ValueError('Les deux extrémités doivent être à la cote cible ou en dessous pour éviter une rupture verticale.')
    x=np.unique(np.r_[s.x,x1,x2]); z=np.interp(x,s.x,s.z); cross=[]
    for i in range(len(x)-1):
        if x1<=x[i] and x[i+1]<=x2 and (z[i]-level)*(z[i+1]-level)<0:
            cross.append(x[i]+(x[i+1]-x[i])*(level-z[i])/(z[i+1]-z[i]))
    x=np.unique(np.r_[x,cross]); z=np.interp(x,s.x,s.z); mask=(x>=x1)&(x<=x2); z[mask]=np.minimum(z[mask],level)
    return rebuild_profile(s,x,z,source='Scénario V7 – arasement')


def local_bed(s,amount):
    """Raise/lower the bed using a piecewise linear envelope zero at the channel boundaries."""
    mid=(s.left+s.right)/2; x=np.unique(np.r_[s.x,s.left,mid,s.right]); z=np.interp(x,s.x,s.z)
    z+=amount*np.interp(x,[s.x[0],s.left,mid,s.right,s.x[-1]],[0,0,1,0,0])
    return rebuild_profile(s,x,z,source='Scénario V7 – modification du fond')


def earthwork(a,b):
    """Exact piecewise-linear cut/fill areas on the common x-domain; no extrapolation."""
    lo=max(a.x[0],b.x[0]); hi=min(a.x[-1],b.x[-1])
    if hi<=lo: raise ValueError('Les profils ne partagent aucune emprise transversale.')
    x=np.unique(np.r_[lo,hi,[v for v in a.x if lo<v<hi],[v for v in b.x if lo<v<hi]])
    delta=np.interp(x,b.x,b.z)-np.interp(x,a.x,a.z); cross=[]
    for i in range(len(x)-1):
        if delta[i]*delta[i+1]<0: cross.append(x[i]-delta[i]*(x[i+1]-x[i])/(delta[i+1]-delta[i]))
    x=np.unique(np.r_[x,cross]); za=np.interp(x,a.x,a.z); zb=np.interp(x,b.x,b.z); delta=zb-za
    dx=np.diff(x); fill=float(np.sum(dx*(np.maximum(delta[:-1],0)+np.maximum(delta[1:],0))/2)); cut=float(np.sum(dx*(np.maximum(-delta[:-1],0)+np.maximum(-delta[1:],0))/2))
    return dict(x=x,za=za,zb=zb,cut=cut,fill=fill,net=fill-cut,width=float(hi-lo),same_extent=bool(np.allclose([a.x[0],a.x[-1]],[b.x[0],b.x[-1]],rtol=0,atol=1e-8)))


def earthwork_fig(a,b):
    e=earthwork(a,b); x=e['x']; za=e['za']; zb=e['zb']; fig=go.Figure()
    for sign,label,color in [(-1,'Déblai','rgba(196,115,53,.42)'),(1,'Remblai','rgba(36,151,126,.38)')]:
        xs=[];zs=[]
        for i in range(len(x)-1):
            if sign*((zb[i]-za[i])+(zb[i+1]-za[i+1]))>1e-10:
                xs.extend([x[i],x[i+1],x[i+1],x[i],x[i],None]);zs.extend([za[i],za[i+1],zb[i+1],zb[i],za[i],None])
        if xs:fig.add_scatter(x=xs,y=zs,mode='lines',line=dict(width=0),fill='toself',fillcolor=color,name=label,hoverinfo='skip')
    fig.add_scatter(x=a.x,y=a.z,name='État initial',mode='lines',line=dict(color=COLORS['Avant'],dash='dash',width=2))
    fig.add_scatter(x=b.x,y=b.z,name='Proposition',mode='lines+markers',line=dict(color=COLORS['Après'],width=2.5),marker=dict(size=4))
    fig.update_layout(height=380,xaxis_title='Distance transversale (m)',yaxis_title='Cote (m)',legend=dict(orientation='h',y=1.04),margin=dict(t=35,b=45)); return fig


def earthwork_panel(st,a,b,key):
    st.caption('Calcul uniquement sur l’emprise commune, avec les mêmes origines horizontale et verticale. Surfaces géométriques, hors foisonnement et tassement.')
    aligned=st.checkbox('Je confirme que les deux profils utilisent le même repère x et z',key='aligned7'+key)
    if not aligned:return
    try:e=earthwork(a,b)
    except ValueError as exc:st.warning(str(exc));return
    if not e['same_extent']:st.warning('Emprises différentes : bilan partiel, limité à leur intersection.')
    cols=st.columns(3)
    for col,name,k in zip(cols,['Déblai','Remblai','Solde remblai − déblai'],['cut','fill','net']):col.metric(name,f'{e[k]:.2f} m²')
    st.caption(f"Emprise commune : {e['width']:.2f} m. Surface en m² = volume théorique par mètre longitudinal (m³/m).")
    st.plotly_chart(earthwork_fig(a,b),width='stretch',key='earthfig7'+key)
    frame=pd.DataFrame({'x (m)':e['x'],'z avant (m)':e['za'],'z après (m)':e['zb'],'écart après-avant (m)':e['zb']-e['za']})
    cols=st.columns(2)
    cols[0].download_button('Exporter les écarts topographiques CSV',frame.to_csv(index=False,sep=';'),'terrassement_profil.csv','text/csv',key='earthcsv7'+key)
    summary=pd.DataFrame([{'Emprise commune (m)':e['width'],'Déblai (m²)':e['cut'],'Remblai (m²)':e['fill'],'Solde (m²)':e['net'],'Emprise intégrale':e['same_extent']}])
    cols[1].download_button('Exporter le bilan de terrassement CSV',summary.to_csv(index=False,sep=';'),'bilan_terrassement.csv','text/csv',key='earthsum7'+key)
    if e['same_extent'] and st.checkbox('Estimer un volume pour une section supposée constante',key='vol7'+key):
        length=st.number_input('Longueur hypothétique du tronçon (m)',1.,100000.,100.,key='length7'+key)
        cols=st.columns(2);cols[0].metric('Déblai estimé',f"{e['cut']*length:,.1f} m³");cols[1].metric('Remblai estimé',f"{e['fill']*length:,.1f} m³")
        st.warning('Extrapolation d’un seul profil en travers : ni cubature réelle ni estimation de chantier. Des sections successives sont nécessaires pour une estimation fiable.')


def editor7(st,p,rev):
    st.header('Atelier de restauration hydromorphologique')
    st.caption('Construisez un brouillon par interventions successives. Le scénario Après du projet ne change qu’à la validation finale.')
    a,b=p['avant'],p['apres']; Q,d50,tc=p['Q'],p['d50'],p['tc']
    signature=(a,b)
    state=st.session_state.get('editor7')
    if state is None or state['signature']!=signature:
        state={'signature':signature,'base':a,'draft':a,'steps':[],'serial':0};st.session_state.editor7=state
    c1,c2,c3=st.columns(3)
    if c1.button('Repartir de l’état initial',width='stretch',key='reset7a'):
        state.update(base=a,draft=a,steps=[],serial=state['serial']+1);st.rerun()
    if c2.button('Repartir du scénario Après',width='stretch',key='reset7b'):
        state.update(base=b,draft=b,steps=[],serial=state['serial']+1);st.rerun()
    if c3.button('Annuler la dernière action',width='stretch',disabled=not state['steps'],key='undo7'):
        state['draft']=state['steps'].pop()[0];state['serial']+=1;st.rerun()
    s=state['draft']; key=str(rev)+'_'+str(state['serial']); st.caption(f"{len(state['steps'])} intervention(s) dans le brouillon. Départ : {state['base'].source}")
    actions=['Élargir le lit','Reprofiler une berge','Créer une banquette','Araser un relief ou une digue','Rehausser ou abaisser le fond','Modifier les rugosités et la pente','Modifier les points manuellement']
    action=st.selectbox('Intervention',actions,key='action7')
    side='Gauche'; candidate=None
    try:
        if action=='Élargir le lit':
            value=st.slider('Augmentation de la largeur entre berges (%)',0.,100.,20.,5.,key='wide7'+key);candidate=modify_profile(s,'Élargir le lit (%)',value);detail=f'Élargissement +{value:g} %'
        elif action=='Rehausser ou abaisser le fond':
            value=st.slider('Variation maximale au centre du lit (m)',-2.,2.,.3,.05,key='bed7'+key);candidate=local_bed(s,value);detail=f'Fond {value:+g} m'
        elif action in ['Reprofiler une berge','Créer une banquette','Araser un relief ou une digue']:
            side=st.radio('Rive de départ',['Gauche','Droite'],horizontal=True,key='side7'); span=s.right-s.left
            if side=='Gauche':
                start=max(s.x[0],s.left-span*.4); end=s.left+span*.25
            else:
                start=s.right-span*.25; end=min(s.x[-1],s.right+span*.4)
            if action=='Créer une banquette':
                vals=np.linspace(start,end,4);cols=st.columns(4); labels=['Ancrage x1','Début plat x2','Fin plat x3','Ancrage x4']; positions=[col.number_input(l+' (m)',value=float(v),key='bench7'+side+key+str(i)) for i,(col,l,v) in enumerate(zip(cols,labels,vals))]
                level=st.number_input('Cote de la banquette (m)',value=float(np.interp(s.left if side=='Gauche' else s.right,s.x,s.z)-.2),key='benchlevel7'+side+key)
                candidate=local_bench(s,*positions,level);detail=f'Banquette {side.lower()}, cote {level:g} m, x={positions[1]:g} à {positions[2]:g} m'
            else:
                if action=='Araser un relief ou une digue':
                    # Defaults remain bounded; user sets the actual crest interval.
                    start,end=(s.x[0],s.left) if side=='Gauche' else (s.right,s.x[-1])
                cols=st.columns(2);x1=cols[0].number_input('Début x (m)',value=float(start),key='x1'+action+side+key);x2=cols[1].number_input('Fin x (m)',value=float(end),key='x2'+action+side+key)
                if action=='Reprofiler une berge':
                    candidate=local_reprofile(s,x1,x2);detail=f'Reprofilage {side.lower()}, x={x1:g} à {x2:g} m'; st.caption('La portion est remplacée par une pente rectiligne entre les deux points d’ancrage.')
                else:
                    level=st.number_input('Cote maximale conservée (m)',value=float(max(np.interp([start,end],s.x,s.z))),key='cap7'+side+key);candidate=local_cap(s,x1,x2,level);detail=f'Arasement x={x1:g} à {x2:g} m, cote {level:g} m'
        elif action=='Modifier les rugosités et la pente':
            cols=st.columns(4); n,nf,nr=[col.number_input(label,.01,.3,float(val),step=.005,format='%.3f',key='rug7'+key+str(i)) for i,(col,label,val) in enumerate(zip(cols,['Manning mineur','Manning gauche','Manning droite'],[s.n,s.nf,s.nright]))];I=cols[3].number_input('Pente (m/m)',.00001,.1,float(s.I),step=.0001,format='%.5f',key='slope7'+key)
            candidate=rebuild_profile(s,s.x,s.z,n=n,nf=nf,nright=nr,I=I,source='Scénario V7 – rugosités et pente');detail=f'Rugosités {n:g}/{nf:g}/{nr:g}, pente {I:g}'
        else:
            f=st.data_editor(section_frame(s),num_rows='dynamic',key='points7'+key,hide_index=True,width='stretch');cols=st.columns(2);l=cols[0].number_input('Limite gauche (m)',value=s.left,key='left7'+key);r=cols[1].number_input('Limite droite (m)',value=s.right,key='right7'+key)
            candidate=rebuild_profile(s,f.x,f.z,l,r,source='Scénario V7 – points édités');detail='Modification manuelle des points et limites'
        if candidate is not None:
            # Keep source provenance on the baseline, rather than advertising a field survey for an edited profile.
            st.subheader('Aperçu de l’intervention')
            st.plotly_chart(overlay_fig(s,candidate),width='stretch',key='preview7');st.caption('Avant : brouillon actuel. Après : proposition non encore appliquée.')
            try:
                immediate=compare(s,candidate,Q,d50,tc);cols=st.columns(3)
                for col,k,unit in zip(cols,['Hauteur max (m)','Vitesse moyenne (m/s)','Contrainte mineure (Pa)'],['m','m/s','Pa']):
                    col.metric(k,f'{immediate.loc[k,"Après"]:.2f} {unit}',f'{immediate.loc[k,"Écart"]:+.2f} {unit}',delta_color='off')
            except ValueError as exc:st.warning('Aperçu hydraulique indisponible : '+str(exc))
            if st.button('Ajouter cette intervention au brouillon',type='primary',disabled=len(state['steps'])>=30,key='add7'):
                state['steps'].append((s,detail));state['draft']=candidate;state['serial']+=1;st.rerun()
    except (ValueError,TypeError,KeyError) as exc:st.warning(str(exc))
    st.divider();st.subheader('Bilan cumulé du brouillon')
    st.plotly_chart(overlay_fig(a,s),width='stretch',key='cumulative7');st.caption('Avant : état initial du projet. Après : brouillon cumulé.')
    if state['steps']:
        hist=pd.DataFrame({'Étape':range(1,len(state['steps'])+1),'Intervention':[item[1] for item in state['steps']]});st.dataframe(hist,hide_index=True,width='stretch');st.download_button('Exporter le journal des interventions',hist.to_csv(index=False,sep=';'),'journal_restauration.csv','text/csv',key='hist7')
    try:
        d=compare(a,s,Q,d50,tc);cols=st.columns(3)
        for col,k in zip(cols,['Hauteur max (m)','Vitesse moyenne (m/s)','Contrainte mineure (Pa)']):col.metric(k,f'{d.loc[k,"Après"]:.2f}',f'{d.loc[k,"Écart"]:+.2f}',delta_color='off')
        st.caption(f'Comparaison à Q = {Q:g} m³/s. Deltas absolus (après − avant) ; aucune indication automatique de bénéfice écologique.')
    except ValueError as exc:st.warning('Comparaison hydraulique indisponible : '+str(exc))
    with st.expander('Terrassements : déblai et remblai',expanded=False):earthwork_panel(st,a,s,'draft')
    st.download_button('Télécharger le brouillon CSV',section_frame(s).to_csv(index=False),'profil_restaure.csv','text/csv',key='draftcsv7')
    if st.button('Valider le brouillon comme scénario Après',type='primary',key='apply7'):
        p['apres']=s;st.session_state.rev6+=1;state['signature']=(a,s);st.success('Scénario Après actualisé. Tous les modules utilisent désormais ce profil.');st.rerun()


def v7_tests():
    rows=[]
    def check(name,value):rows.append({'Test':name,'Réussi':bool(value)})
    a=default_profile(); b=default_profile(True)
    e=earthwork(a,a);check('Terrassement nul sur profils identiques',e['cut']==0 and e['fill']==0)
    # Analytical crossing of two straight lines over [0,2]: 0.5 m² each side.
    from types import SimpleNamespace
    s=SimpleNamespace(x=(0.,2.),z=(0.,0.));t=SimpleNamespace(x=(0.,2.),z=(-1.,1.));e=earthwork(s,t)
    check('Intégration exacte au changement de signe',np.isclose(e['cut'],.5) and np.isclose(e['fill'],.5))
    t=SimpleNamespace(x=(1.,3.),z=(2.,2.));e=earthwork(s,t);check('Intersection sans extrapolation',np.isclose(e['fill'],2.) and e['width']==1 and not e['same_extent'])
    try:earthwork(s,SimpleNamespace(x=(3.,4.),z=(0.,0.)));check('Emprise disjointe refusée',False)
    except ValueError:check('Emprise disjointe refusée',True)
    e=earthwork(a,b);f=earthwork(b,a);check('Symétrie déblai/remblai',np.isclose(e['cut'],f['fill']) and np.isclose(e['fill'],f['cut']))
    r=local_reprofile(a,-8,-3);check('Reprofilage conserve les ancrages',np.allclose(np.interp([-8,-3],r.x,r.z),np.interp([-8,-3],a.x,a.z)))
    check('Reprofilage rectiligne',np.allclose(np.interp(np.linspace(-8,-3,15),r.x,r.z),np.linspace(np.interp(-8,a.x,a.z),np.interp(-3,a.x,a.z),15)))
    r=local_bench(a,-18,-13,-10,-6,1.8);check('Banquette horizontale et ancrages conservés',np.allclose(np.interp([-13,-12,-10],r.x,r.z),1.8) and np.allclose(np.interp([-18,-6],r.x,r.z),np.interp([-18,-6],a.x,a.z)))
    pocket=make_profile([-10,-8,-6,-4,-2,0,2,4,8,10],[6,2,4,2,1,0,1,2,3,6],-4,4,.03,.065,.09,.001,'Test')
    r=local_cap(pocket,-8,-4,3.);check('Arasement : intersections exactes',np.allclose(np.interp([-7,-6,-5],r.x,r.z),3) and np.isclose(earthwork(pocket,r)['cut'],1))
    try:local_cap(pocket,-8,-4,1.);check('Arasement discontinu refusé',False)
    except ValueError:check('Arasement discontinu refusé',True)
    r=local_bed(a,.2);check('Fond : variation au centre et berges fixes',np.isclose(np.interp(0,r.x,r.z),.2) and np.allclose(np.interp([a.left,a.right],r.x,r.z),np.interp([a.left,a.right],a.x,a.z)))
    r=local_bench(modify_profile(a,'Élargir le lit (%)',20),-18,-13,-10,-6,1.8);res=reach_result(r,20.,20.,.045);check('Interventions cumulées : conservation du débit',res['Résidu débit (m³/s)']<1e-6)
    return pd.DataFrame(rows)


# --- V8 : paramètres globaux du projet ---
def set_project_parameter(project, field, value):
    """Point unique de mise à jour des paramètres globaux, sans modifier les profils."""
    if field == 'nom':
        value = str(value).strip()[:120] or 'Projet sans titre'
    else:
        limits = {'Q': (.01, 10000.), 'd50': (.1, 500.), 'tc': (.01, .2)}
        if field not in limits:
            raise ValueError('Paramètre inconnu.')
        value = float(value)
        lo, hi = limits[field]
        if not np.isfinite(value) or not lo <= value <= hi:
            raise ValueError('Paramètre hors plage : ' + field)
    project[field] = value


def global_sidebar(st):
    # Le projet est la source de vérité. Les widgets reflètent aussi un JSON rechargé.
    project = st.session_state.project6
    keys = {field: 'hr8_global_' + field for field in ('nom', 'Q', 'd50', 'tc')}
    for field, key in keys.items():
        st.session_state[key] = project[field]

    def changed(field):
        set_project_parameter(st.session_state.project6, field, st.session_state[keys[field]])

    st.sidebar.markdown('<div class="hrnavtitle hrnavdivider">Paramètres du projet</div>', unsafe_allow_html=True)
    with st.sidebar.expander('Réglages globaux', expanded=True):
        st.text_input('Nom du projet', key=keys['nom'], max_chars=120,
                      on_change=changed, args=('nom',))
        st.number_input('Débit commun Q (m³/s)', min_value=.01, max_value=10000., step=1.,
                        format='%.2f', key=keys['Q'], on_change=changed, args=('Q',),
                        help='Débit instantané du scénario. Ne modifie pas les débits journaliers observés.')
        st.number_input('D50 (mm)', min_value=.1, max_value=500., step=1., format='%.2f',
                        key=keys['d50'], on_change=changed, args=('d50',))
        st.number_input('Seuil de Shields', min_value=.01, max_value=.2, step=.005, format='%.3f',
                        key=keys['tc'], on_change=changed, args=('tc',))
        st.caption('Modification appliquée automatiquement après validation du champ. Les chroniques observées restent inchangées.')
    st.sidebar.caption('Prototype scientifique exploratoire · Validation terrain nécessaire')


def v8_tests():
    rows = []
    def check(name, value): rows.append({'Test': name, 'Réussi': bool(value)})
    p = {'nom': 'Démo', 'Q': 20., 'd50': 20., 'tc': .045,
         'avant': default_profile(), 'apres': default_profile(True)}
    a,b = p['avant'],p['apres']
    r0 = compare(a,b,p['Q'],p['d50'],p['tc'])
    set_project_parameter(p,'nom','La Nive – scénario A')
    set_project_parameter(p,'Q',30.)
    r1 = compare(a,b,p['Q'],p['d50'],p['tc'])
    check('Réglage global Q : diagnostic recalculé', r1.loc['Cote eau (m)','Avant'] > r0.loc['Cote eau (m)','Avant'])
    set_project_parameter(p,'d50',40.)
    r2 = compare(a,b,p['Q'],p['d50'],p['tc'])
    check('Réglage global D50 : rapport Shields divisé par deux', np.allclose(r2.loc['Shields / seuil',['Avant','Après']], r1.loc['Shields / seuil',['Avant','Après']]/2))
    check('D50 indépendant de la géométrie hydraulique', np.isclose(r2.loc['Cote eau (m)','Avant'],r1.loc['Cote eau (m)','Avant']))
    set_project_parameter(p,'tc',.06)
    check('Sauvegarde des paramètres modifiés', read_project(project_bytes(p)) == p)
    check('Géométries conservées après modification globale', p['avant']==a and p['apres']==b)
    try:
        set_project_parameter(p,'Q',-1.)
        valid=False
    except ValueError:
        valid=p['Q']==30.
    check('Refus du débit invalide sans modification du projet',valid)
    return pd.DataFrame(rows)


# --- V9 : consolidation scientifique ---
import hashlib

V9_METRICS = ['Hauteur max (m)','Vitesse moyenne (m/s)','Contrainte mineure (Pa)',
              'Débit majeur total (%)','Shields / seuil','Puissance spécifique (W/m²)',
              'Profondeur hydraulique (m)','Rapport largeur / profondeur']

def morphology_metrics(r):
    r=dict(r);depth=r['Section active (m²)']/r['Largeur active (m)'];r['Profondeur hydraulique (m)']=depth;r['Rapport largeur / profondeur']=r['Largeur active (m)']/depth;return r

def scientific_signature(p):
    return hashlib.sha256(project_bytes(p)).hexdigest()

def hydro_signature(p):
    return hashlib.sha256(json.dumps({k:asdict(p[k]) if k in ('avant','apres') else p[k] for k in ('avant','apres','d50','tc')},sort_keys=True).encode()).hexdigest()

def rough_bounds(s):
    return max(.01/v for v in (s.n,s.nf,s.nright)), min(.3/v for v in (s.n,s.nf,s.nright))

def scaled_roughness(s,factor):
    if not np.isfinite(factor) or factor<=0: raise ValueError('Multiplicateur invalide.')
    return make_profile(s.x,s.z,s.left,s.right,s.n*factor,s.nf*factor,s.nright*factor,s.I,s.source,s.connected)

def measured_data(d):
    d=d[['Q','cote']].apply(pd.to_numeric,errors='raise').copy()
    if not 6<=len(d)<=100 or not np.isfinite(d.to_numpy()).all() or (d.Q<=0).any() or d.Q.nunique()<4:
        raise ValueError('6 à 100 observations finies, Q positif, au moins 4 débits distincts.')
    if d.duplicated().any(): raise ValueError('Supprimer les doublons exacts.')
    return d.sort_values('Q').reset_index(drop=True)

def stage_predictions(s,qs):
    result=[]
    for q in qs:
        try: result.append(reach_result(s,float(q),20,.045)['Cote eau (m)'])
        except ValueError: result.append(np.nan)
    return np.array(result)

def error_metrics(obs,pred):
    obs=np.asarray(obs);pred=np.asarray(pred); ok=np.isfinite(obs)&np.isfinite(pred); e=pred[ok]-obs[ok]
    return {'Effectif':int(ok.sum()),'Total':len(obs),'Biais (m)':float(e.mean()) if len(e) else np.nan,'RMSE (m)':float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,'MAE (m)':float(np.mean(abs(e))) if len(e) else np.nan}

def calibrate_roughness(s,d,lo=.6,hi=1.5):
    d=measured_data(d); lo0,hi0=rough_bounds(s);lo=max(lo,lo0);hi=min(hi,hi0)
    if not lo<hi: raise ValueError('Plage de calage incompatible avec les rugosités autorisées.')
    # Split par débits distincts : aucun débit identique ne traverse les deux jeux.
    validation_q=d.Q.unique()[2::3]; val=d.Q.isin(validation_q).to_numpy(); train=~val
    if val.sum()<1 or train.sum()<3: raise ValueError('Répartition calage / contrôle insuffisante.')
    obs=d.cote.to_numpy();qs=d.Q.to_numpy();before=stage_predictions(s,qs)
    # Q(h,n*f) = Q(h,n)/f. On réutilise le profil initial pour éviter de reconstruire les sections.
    def evaluate(f):
        pred=stage_predictions(s,qs[train]*f)
        return float(np.mean((pred-obs[train])**2)) if np.isfinite(pred).all() else np.inf
    grid=np.linspace(lo,hi,31); scores=np.array([evaluate(f) for f in grid]);
    if not np.isfinite(scores).any(): raise ValueError('Aucun facteur ne reproduit toutes les observations de calage dans le domaine topographique.')
    i=int(np.argmin(scores));fine=np.linspace(grid[max(0,i-1)],grid[min(len(grid)-1,i+1)],21);fs=np.array([evaluate(f) for f in fine]);j=int(np.argmin(fs));factor=float(fine[j]);new=scaled_roughness(s,factor);after=stage_predictions(new,qs)
    frame=d.assign(Jeu=np.where(val,'Contrôle','Calage'),Initial=before,Ajusté=after)
    rows=[]
    for name,mask in [('Calage',train),('Contrôle',val)]:
        # Même sous-ensemble pour comparer les erreurs avant et après.
        common=mask&np.isfinite(before)&np.isfinite(after)
        for label,pred in [('Initial',before),('Ajusté',after)]:
            row=error_metrics(obs[common],pred[common]);row['Total']=int(mask.sum());rows.append({'Jeu':name,'Modèle':label,**row})
    return factor,new,frame,pd.DataFrame(rows),bool(np.isclose(factor,lo) or np.isclose(factor,hi))

def monte_carlo(p,n=200,rough=.2,slope=.1,grain=.2,seed=42):
    if not 1<=n<=1000 or not all(0<=v<=.5 for v in (rough,slope,grain)):raise ValueError('Plages Monte-Carlo invalides.')
    rng=np.random.default_rng(seed); factors=rng.uniform(-1,1,(n,5));rows=[]
    for i,fr in enumerate(factors):
        mult=1+fr[:3]*rough; I=1+fr[3]*slope; D=p['d50']*(1+fr[4]*grain)
        row={'Tirage':i+1,'Facteur n gauche':mult[0],'Facteur n mineur':mult[1],'Facteur n droit':mult[2],'Facteur pente':I,'D50 (mm)':D}
        valid=True
        for name,k in [('Avant','avant'),('Après','apres')]:
            s=p[k];pars=[s.nf*mult[0],s.n*mult[1],s.nright*mult[2],s.I*I]
            try:
                if not all(.01<=v<=.3 for v in pars[:3]) or not .00001<=pars[3]<=.1 or not .1<=D<=500:raise ValueError('Hors plage.')
                r=morphology_metrics(reach_result(replace(s,nf=pars[0],n=pars[1],nright=pars[2],I=pars[3]),p['Q'],D,p['tc']))
                for m in V9_METRICS:row[name+' | '+m]=r[m]
            except ValueError:
                valid=False
                for m in V9_METRICS:row[name+' | '+m]=np.nan
        row['Commun']=valid;rows.append(row)
    return pd.DataFrame(rows)

def mc_summary(out):
    c=out[out.Commun]; rows=[]
    for m in V9_METRICS:
        for label,x in [('Avant',c['Avant | '+m]),('Après',c['Après | '+m]),('Écart après − avant',c['Après | '+m]-c['Avant | '+m])]:
            vals=x.quantile([.05,.5,.95]); rows.append({'Indicateur':m,'Scénario':label,'P05':vals.loc[.05],'Médiane':vals.loc[.5],'P95':vals.loc[.95],'Tirages communs':len(c)})
    return pd.DataFrame(rows)

def scenario_table(p,alternatives):
    rows=[]
    for name,s in [('Avant',p['avant']),('Après',p['apres'])]+list(alternatives.items()):
        try:r=morphology_metrics(reach_result(s,p['Q'],p['d50'],p['tc']));rows.append({'Scénario':name,'Statut':'Calculé',**r})
        except ValueError as e:rows.append({'Scénario':name,'Statut':str(e)})
    return pd.DataFrame(rows)

def stations_frame(payload):
    rows=[]
    for s in payload:
        try:
            lat=float(s.get('latitude_station',s.get('latitude')));lon=float(s.get('longitude_station',s.get('longitude')))
            if not np.isfinite([lat,lon]).all() or not (-90<=lat<=90 and -180<=lon<=180):continue
            code=str(s['code_station']); rows.append({'Code':code,'Station':str(s.get('libelle_station') or s.get('libelle_site') or code),'lat':lat,'lon':lon})
        except (ValueError,TypeError,KeyError):continue
    return pd.DataFrame(rows,columns=['Code','Station','lat','lon']).drop_duplicates('Code').reset_index(drop=True)

def fetch_stations(dept):
    import requests,re
    if not re.fullmatch(r'(?:\d{2,3}|2A|2B)',dept):raise ValueError('Code département : 64, 66, 2A, 971…')
    url='https://hubeau.eaufrance.fr/api/v2/hydrometrie/referentiel/stations'; rows=[]
    for page in range(1,11):
        r=requests.get(url,params={'code_departement':dept,'size':200,'page':page,'format':'json'},timeout=20);r.raise_for_status(); j=r.json(); rows.extend(j['data'])
        if not j.get('next'):break
    else: raise ValueError('Trop de stations : recherche non exhaustive.')
    return stations_frame(rows)

def station_picker(st):
    with st.expander('Carte des stations Hub’Eau'):
        dept=st.text_input('Département',value='64',key='dept9').strip().upper()
        if st.button('Rechercher les stations',key='findstation9'):
            try:
                with st.spinner('Chargement du référentiel…'):st.session_state.stations9=(dept,fetch_stations(dept))
            except Exception as e:st.error(str(e))
        saved=st.session_state.get('stations9')
        if saved and saved[0]==dept:
            frame=saved[1]
            if frame.empty:st.info('Aucune station géolocalisée retournée.')
            else:
                st.map(frame,latitude='lat',longitude='lon',size=80)
                code=st.selectbox('Sélectionner la station',frame.Code.tolist(),format_func=lambda x:frame.loc[frame.Code==x,'Station'].iloc[0]+' — '+x,key='stationselect9'+dept)
                if st.button('Utiliser cette station',key='usestation9'):st.session_state.stationcode9=code
                st.caption('Carte de localisation ; sélection via la liste. Une station peut ne pas avoir de chronique exploitable pour la période choisie.')

def science9(st,p):
    st.header('Analyse scientifique avancée')
    st.caption('Calage exploratoire, incertitudes conditionnelles et comparaison de variantes. Les résultats restent dépendants du modèle uniforme.')
    mode=st.radio('Analyse',['Calibration de Manning','Monte-Carlo','Comparaison de variantes'],horizontal=True,key='science9')
    sig=scientific_signature(p)
    if mode=='Calibration de Manning':
        st.write('Ajustement d’un facteur commun aux trois rugosités. Leurs rapports et la pente restent fixes. Minimisation de l’erreur quadratique sur les cotes, par grille puis raffinement.')
        st.caption('Mesures au même profil et dans le même référentiel vertical, en conditions proches d’un régime uniforme. Contrôle sur des débits distincts mis de côté, non validation indépendante de terrain.')
        sel=st.radio('Profil',['Avant','Après'],horizontal=True,key='calprofile9');k='avant' if sel=='Avant' else 'apres';s=p[k]
        st.code('Q,cote\n5,0.82\n10,1.15\n15,1.44\n20,1.70\n25,1.95\n30,2.18',language='text')
        f=st.file_uploader('Mesures Q,cote (m³/s, m)',type='csv',key='calfile9'); demo=st.checkbox('Utiliser des mesures synthétiques de démonstration',key='caldemo9'); dat=None
        if f:
            try:dat=measured_data(pd.read_csv(f,sep=None,engine='python'))
            except Exception as e:st.error(str(e))
        elif demo:
            true=scaled_roughness(s,1.15) if rough_bounds(s)[1]>=1.15 else s;cap=reach_flow(true,topo_levels(true)[1]);qs=np.linspace(.05*cap,.4*cap,12);dat=pd.DataFrame({'Q':qs,'cote':stage_predictions(true,qs)}).dropna();st.warning('Données fictives générées par le modèle, jamais des mesures réelles.')
        lo,hi=st.slider('Plage du facteur de Manning',.25,2.5,(.6,1.5),step=.05,key='calrange9')
        if dat is not None:
            key=hashlib.sha256((sig+k+str((lo,hi,demo))).encode()+dat.to_csv(index=False).encode()).hexdigest()
            if st.button('Lancer le calage',type='primary'):
                try:
                    with st.spinner('Calage numérique…'):st.session_state.cal9=(key,calibrate_roughness(s,dat,lo,hi))
                except ValueError as e:st.error(str(e))
            saved=st.session_state.get('cal9')
            if saved and saved[0]==key:
                factor,new,frame,stats,bound=saved[1];st.session_state.calreport10=(sig,sel,bool(demo and not f),factor,stats.copy(),frame.copy(),bound);st.metric('Facteur de rugosité ajusté',f'{factor:.3f}');st.write(f'Manning : gauche {new.nf:.4f} · mineur {new.n:.4f} · droite {new.nright:.4f}');st.dataframe(stats.round(4),hide_index=True,width='stretch')
                if bound:st.warning('Optimum en bordure de plage : vérifier les hypothèses.')
                fig=go.Figure()
                for m in ['cote','Initial','Ajusté']:fig.add_scatter(x=frame.Q,y=frame[m],name=m,mode='markers' if m=='cote' else 'lines+markers')
                fig.update_layout(xaxis_title='Q (m³/s)',yaxis_title='Cote (m)',height=380);st.plotly_chart(fig,width='stretch')
                st.download_button('Exporter les prédictions CSV',frame.to_csv(index=False,sep=';'),'calage_predictions.csv');st.download_button('Exporter les erreurs CSV',stats.to_csv(index=False,sep=';'),'calage_erreurs.csv')
                if st.button('Appliquer les rugosités au profil',disabled=bool(demo and not f)):
                    p[k]=new;st.session_state.rev6+=1;st.rerun()
                if demo and not f:st.caption('Application au projet désactivée pour les mesures fictives.')
    elif mode=='Monte-Carlo':
        st.write('Tirages uniformes indépendants entre paramètres, multiplicateurs identiques entre scénarios pour une comparaison appariée. Q et seuil de Shields restent fixes.')
        c=st.columns(3);rough=c[0].slider('Rugosités ± (%)',0,50,20);slope=c[1].slider('Pente ± (%)',0,50,10);grain=c[2].slider('D50 ± (%)',0,50,20)
        n=st.select_slider('Nombre de simulations',options=[100,200,500,1000],value=200);seed=int(st.number_input('Graine aléatoire',0,999999,42));key=(sig,rough,slope,grain,n,seed)
        if st.button('Lancer les simulations',type='primary'):
            with st.spinner('Calcul des tirages…'):st.session_state.mc9=(key,monte_carlo(p,n,rough/100,slope/100,grain/100,seed))
        saved=st.session_state.get('mc9')
        if saved and saved[0]==key:
            out=saved[1];c=out[out.Commun];st.session_state.mcreport10=(sig,key[1:],out.copy());st.metric('Tirages communs valides',f'{len(c)}/{n}')
            if len(c):
                metric=st.selectbox('Indicateur',V9_METRICS,key='mcmetric9');fig=go.Figure()
                for label in ['Avant','Après']:fig.add_box(y=c[label+' | '+metric],name=label,boxpoints=False,marker_color=COLORS[label])
                fig.update_layout(yaxis_title=metric,height=350);st.plotly_chart(fig,width='stretch');summary=mc_summary(out);st.dataframe(summary[summary.Indicateur==metric].round(3),hide_index=True,width='stretch');st.download_button('Exporter les quantiles CSV',summary.to_csv(index=False,sep=';'),'monte_carlo_quantiles.csv')
            else:st.warning('Aucun tirage commun valide.')
            st.download_button('Exporter tous les tirages CSV',out.to_csv(index=False,sep=';'),'monte_carlo_tirages.csv');st.caption('P05–P95 : intervalle de dispersion sous les hypothèses choisies, non intervalle de confiance ni probabilité de crue. Les tirages hors domaine sont exclus des quantiles et comptabilisés.')
    else:
        st.write('Enregistrer le profil « Après » actuel, puis le modifier dans l’éditeur et enregistrer une autre variante. Comparaison au même Q, D50 et seuil de Shields.')
        keybase=hashlib.sha256(json.dumps(asdict(p['avant']),sort_keys=True).encode()).hexdigest()
        if st.session_state.get('variantsbase9')!=keybase:st.session_state.variantsbase9=keybase;st.session_state.variants9={}
        variants=st.session_state.variants9;name=st.text_input('Nom de la variante',max_chars=60,key='variantname9').strip()
        if st.button('Mémoriser le profil Après',disabled=not name or name in ('Avant','Après') or (len(variants)>=8 and name not in variants)):
            variants[name]=p['apres']
        if variants:
            remove=st.selectbox('Variante à retirer',list(variants),key='removevar9');
            if st.button('Retirer cette variante'):del variants[remove];st.rerun()
        tab=scenario_table(p,variants);st.dataframe(tab[['Scénario','Statut']+[m for m in V9_METRICS if m in tab]].round(3),hide_index=True,width='stretch')
        fig=go.Figure()
        for name,s in [('Avant',p['avant']),('Après',p['apres'])]+list(variants.items()):fig.add_scatter(x=s.x,y=s.z,name=name,mode='lines')
        fig.update_layout(xaxis_title='Distance (m)',yaxis_title='Cote (m)',height=420);st.plotly_chart(fig,width='stretch');st.download_button('Exporter la comparaison CSV',tab.to_csv(index=False,sep=';'),'variantes.csv')
        if variants:
            name=st.selectbox('Variante à sauvegarder en projet JSON',list(variants));st.download_button('Sauvegarder cette variante',project_bytes({**p,'apres':variants[name]}),'variante_hydrorestore.json','application/json')
        st.caption('Profondeur hydraulique = section active / largeur active ; le rapport largeur/profondeur est un indicateur géométrique dépendant du débit, non un indice de qualité écologique.')
        st.caption('8 variantes maximum ; elles sont incluses dans la sauvegarde complète du projet. Changer le profil Avant réinitialise les variantes.')

def v9_tests():
    rows=[]
    def check(name,v):rows.append({'Test':name,'Réussi':bool(v)})
    p={'nom':'Test','Q':20.,'d50':20.,'tc':.045,'avant':default_profile(),'apres':default_profile(True)};s=p['avant'];true=scaled_roughness(s,1.2);qs=np.linspace(2,18,9);d=pd.DataFrame({'Q':qs,'cote':stage_predictions(true,qs)})
    f,new,frame,stats,b=calibrate_roughness(s,d,.8,1.4)
    check('Calage : récupération facteur connu',abs(f-1.2)<.003);check('Calage : contrôle séparé',not set(frame[frame.Jeu=='Calage'].Q)&set(frame[frame.Jeu=='Contrôle'].Q));check('Calage : RMSE contrôle < 1 mm',stats.loc[(stats.Jeu=='Contrôle')&(stats.Modèle=='Ajusté'),'RMSE (m)'].iloc[0]<.001)
    check('Calage : géométrie conservée',new.x==s.x and new.z==s.z and new.I==s.I)
    out=monte_carlo(p,10,0,0,0);base=reach_result(s,20,20,.045);check('MC : dispersion nulle sans perturbation',np.allclose(out['Avant | Vitesse moyenne (m/s)'],base['Vitesse moyenne (m/s)']));check('MC : reproductibilité',monte_carlo(p,10).equals(monte_carlo(p,10)));check('MC : tirages appariés',out.Commun.all());check('MC : quantiles cohérents',np.all(mc_summary(out).P05<=mc_summary(out).P95))
    bad=monte_carlo({**p,'Q':10000.},5,0,0,0);check('MC : hors domaine exclus',not bad.Commun.any() and mc_summary(bad).P05.isna().all())
    check('Morphologie : profondeur hydraulique A/T',np.isclose(morphology_metrics(base)['Profondeur hydraulique (m)'],base['Section active (m²)']/base['Largeur active (m)']));check('Morphologie : rapport largeur/profondeur',np.isclose(morphology_metrics(base)['Rapport largeur / profondeur'],base['Largeur active (m)']**2/base['Section active (m²)']));check('Variantes : trois scénarios distincts',len(scenario_table(p,{'Variante':s}))==3);check('Stations : coordonnées invalides exclues',len(stations_frame([{'code_station':'A','latitude_station':43,'longitude_station':-1},{'code_station':'B','latitude_station':999,'longitude_station':0}]))==1)
    check('Hydrologie : signature indépendante de Q instantané',hydro_signature(p)==hydro_signature({**p,'Q':30.}));check('Hydrologie : signature dépend du D50',hydro_signature(p)!=hydro_signature({**p,'d50':30.}))
    return pd.DataFrame(rows)



def report_extra_pages(pdf,p,hyd=None,source='',aligned=False):
    from matplotlib.figure import Figure
    import textwrap
    if aligned:
        try: e=earthwork(p['avant'],p['apres'])
        except ValueError: e=None
        if e is not None:
            f=Figure(figsize=(8.27,11.69));f.text(.09,.94,'02 | Terrassements',fontsize=20,weight='bold',color='#123c43');ax=f.add_axes([.12,.52,.78,.32]);x=e['x'];za=e['za'];zb=e['zb'];ax.plot(x,za,'--',color=COLORS['Avant'],label='Avant');ax.plot(x,zb,color=COLORS['Après'],label='Après');ax.fill_between(x,za,zb,where=zb<za,color='#c47d39',alpha=.4,label='Déblai');ax.fill_between(x,za,zb,where=zb>za,color='#26977e',alpha=.4,label='Remblai');ax.set(xlabel='Distance (m)',ylabel='Cote (m)');ax.legend(fontsize=8);ax.grid(alpha=.2)
            f.text(.09,.45,f"Déblai : {e['cut']:.2f} m²   |   Remblai : {e['fill']:.2f} m²   |   Solde : {e['net']:.2f} m²",fontsize=11)
            f.text(.09,.40,f"Emprise commune : {e['width']:.2f} m. "+('Emprise intégrale.' if e['same_extent'] else 'Bilan partiel.'),fontsize=10)
            f.text(.09,.35,'\n'.join(textwrap.wrap('Repères x et z communs confirmés par l’utilisateur. Surfaces géométriques intégrées sur l’emprise commune, sans extrapolation. Il ne s’agit pas d’une cubature de chantier.',95)),fontsize=10,va='top',linespacing=1.5);pdf.savefig(f)
    if hyd is not None and len(hyd):
        stats=period_stats(hyd);f=Figure(figsize=(8.27,11.69));f.text(.09,.94,'Hydrologie | Domaine commun',fontsize=19,weight='bold',color='#123c43')
        f.text(.09,.90,'\n'.join(textwrap.wrap(str(source)[:150],95)),fontsize=9,va='top');cv=coverage(hyd);lo,hi=study_bounds(hyd,hyd.attrs.get('start'),hyd.attrs.get('end'));f.text(.09,.85,f"{lo:%d/%m/%Y} – {hi:%d/%m/%Y} | Observés : {cv['Jours observés']}/{cv['Jours attendus']} ({cv['Couverture observations (%)']:.1f} %)",fontsize=10);f.text(.09,.82,f"Communs : {cv['Jours communs']}/{cv['Jours observés']} ({cv['Couverture commune (%)']:.1f} % des observés)",fontsize=10)
        ax=f.add_axes([.13,.53,.76,.25]);xx=np.arange(len(stats));ax.bar(xx-.19,stats['Avant majeur (%)'],.38,label='Avant',color=COLORS['Avant']);ax.bar(xx+.19,stats['Après majeur (%)'],.38,label='Après',color=COLORS['Après']);ax.set_xticks(xx,stats.Période,rotation=35 if len(stats)>7 else 0);ax.set_ylabel('Sollicitation du lit majeur (%)');ax.set_ylim(0,100);ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
        ax2=f.add_axes([.09,.20,.82,.22]);ax2.axis('off');keys=['Période','Jours observés','Jours communs','Avant majeur (%)','Après majeur (%)','Avant mobilité (%)','Après mobilité (%)'];data=stats[keys].copy();t=ax2.table(cellText=[[str(v) if i==0 else (f'{v:.0f}' if i<3 else f'{v:.1f}') for i,v in enumerate(row)] for row in data.itertuples(index=False,name=None)],colLabels=['Année','Obs. (j)','Comm. (j)','Maj. av. %','Maj. ap. %','Mob. av. %','Mob. ap. %'],cellLoc='center',bbox=[0,0,1,1]);t.auto_set_font_size(False);t.set_fontsize(7.5)
        for (i,j),cell in t.get_celld().items():cell.set_edgecolor('#dbe3e5');cell.set_facecolor('#dce9e9' if i==0 else '#f5f8f8' if i%2 else 'white')
        f.text(.09,.14,'\n'.join(textwrap.wrap('Fréquences conditionnées aux jours communs modélisables. Les moyennes journalières masquent les pointes. Les seuils de mobilité et de sollicitation sont théoriques, sans validation terrain.',105)),fontsize=9,va='top',linespacing=1.4);pdf.savefig(f)


def current_science(p,state):
    sig=scientific_signature(p); out={}
    for key,label in [('calreport10','cal'),('mcreport10','mc')]:
        saved=state.get(key)
        if saved and saved[0]==sig:out[label]=saved[1:]
    return out


def report_science10(pdf,science):
    from matplotlib.figure import Figure
    if 'cal' in science:
        sel,demo,factor,stats,frame,bound=science['cal'];f=Figure(figsize=(8.27,11.69));f.text(.09,.94,'Calage et contrôle hydraulique',fontsize=18,weight='bold',color='#123c43');f.text(.09,.89,f'Profil : {sel} | Facteur : {factor:.3f} | '+('Démonstration fictive' if demo else 'Mesures importées, origine non vérifiée'),fontsize=10);f.text(.09,.86,'Optimum en bordure de plage.' if bound else 'Contrôle sur débits distincts, non validation terrain indépendante.',fontsize=9)
        ax=f.add_axes([.13,.48,.76,.32]);ax.scatter(frame.Q,frame.cote,label='Observé',s=13);ax.plot(frame.Q,frame.Initial,label='Initial');ax.plot(frame.Q,frame.Ajusté,label='Ajusté');ax.set(xlabel='Débit (m³/s)',ylabel='Cote (m)');ax.legend();ax.grid(alpha=.2)
        ax=f.add_axes([.09,.22,.82,.16]);ax.axis('off');keys=['Jeu','Modèle','Effectif','Total','Biais (m)','RMSE (m)','MAE (m)'];tbl=ax.table(cellText=[[str(v) if i<2 else f'{v:.3g}' for i,v in enumerate(row)] for row in stats[keys].itertuples(index=False,name=None)],colLabels=keys,loc='center',cellLoc='center');tbl.auto_set_font_size(False);tbl.set_fontsize(8);tbl.scale(1,1.5);pdf.savefig(f)
    if 'mc' in science:
        settings,out=science['mc'];rough,slope,grain,n,seed=settings;summary=mc_summary(out);f=Figure(figsize=(8.27,11.69));f.text(.09,.94,'Incertitudes conditionnelles',fontsize=18,weight='bold',color='#123c43');f.text(.09,.89,f'{int(out.Commun.sum())}/{n} tirages communs | Graine {seed}',fontsize=10);f.text(.09,.86,f'Rugosités ±{rough} % · pente ±{slope} % · D50 ±{grain} %',fontsize=10)
        ax=f.add_axes([.16,.49,.70,.28]);metric='Vitesse moyenne (m/s)';c=out[out.Commun]
        if len(c):ax.boxplot([c['Avant | '+metric],c['Après | '+metric]],labels=['Avant','Après']);ax.set_ylabel(metric);ax.grid(axis='y',alpha=.2)
        else:ax.text(.5,.5,'Aucun tirage commun valide',ha='center',transform=ax.transAxes)
        ax=f.add_axes([.09,.20,.82,.19]);ax.axis('off');sub=summary[(summary.Indicateur.isin([metric,'Hauteur max (m)','Shields / seuil'])) & (summary.Scénario=='Écart après − avant')];t=ax.table(cellText=[[row.Indicateur,f'{row.P05:.3f}',f'{row.Médiane:.3f}',f'{row.P95:.3f}'] for row in sub.itertuples()],colLabels=['Écart après − avant','P05','Médiane','P95'],cellLoc='center',colWidths=[.49,.17,.17,.17],loc='center');t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.6);f.text(.09,.14,'Dispersion sous hypothèses uniformes appariées, non intervalle de confiance.',fontsize=9);pdf.savefig(f)


def export_zip10(p,state,df,hyd=None,source='',aligned=False):
    science=current_science(p,state);buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('projet.json',workspace_bytes(p,state));z.writestr('diagnostic.csv',df.to_csv(sep=';'));z.writestr('diagnostic.xlsx',excel_export(p,df));z.writestr('profils.png',png_profile(p['avant'],p['apres']));z.writestr('rapport.pdf',report_pdf(p,df,hyd,source,aligned,science,state));z.writestr('controle_qualite.csv',quality14(p,state).to_csv(index=False,sep=';'))
        if hyd is not None:z.writestr('hydrologie/chronique.csv',hyd.to_csv(index=False,sep=';'));z.writestr('hydrologie/bilan_annuel.csv',period_stats(hyd).to_csv(index=False,sep=';'));z.writestr('hydrologie/bilan_mensuel.csv',period_stats(hyd,True).to_csv(index=False,sep=';'));z.writestr('hydrologie/episodes.csv',episodes(hyd).to_csv(index=False,sep=';'))
        if 'mc' in science:z.writestr('incertitudes/tirages.csv',science['mc'][1].to_csv(index=False,sep=';'));z.writestr('incertitudes/quantiles.csv',mc_summary(science['mc'][1]).to_csv(index=False,sep=';'))
        if 'cal' in science:z.writestr('calage/erreurs.csv',science['cal'][3].to_csv(index=False,sep=';'));z.writestr('calage/predictions.csv',science['cal'][4].to_csv(index=False,sep=';'))
        if state.get('troncon11') is not None:
            tr=state['troncon11'];z.writestr('troncon/profils.csv',troncon_frame(tr['sections']).to_csv(index=False));saved=state.get('tr11result')
            if saved and saved[0]==troncon_signature(tr,p):z.writestr('troncon/diagnostic.xlsx',troncon_export(tr,p,saved[1]))
        gv=state.get('gvf12result'); tr=state.get('troncon11')
        if gv and tr and gv[0]==gvf_signature(tr,p,gv[1]):
            z.writestr('troncon/lignes_eau.xlsx',gvf_export(tr,p,gv[1],gv[2]));z.writestr('troncon/lignes_eau.csv',gv[2][0].to_csv(index=False,sep=';'))
        hm=hm_current(tr,p,state)
        if hm:
            hr,hp=hm[4];z.writestr('hydromorphologie/sections.csv',hr.to_csv(index=False,sep=';'));z.writestr('hydromorphologie/panneaux.csv',hp.to_csv(index=False,sep=';'));z.writestr('hydromorphologie/diagnostic.xlsx',hm_excel(hr,hp,hm[1],hm[2]))
        
        if state.get('gis15') is not None and tr is not None:
            try:
                payload=gis_geojson(state['gis15'],tr['sections']);table=gis_table(state['gis15'],tr['sections']);z.writestr('sig/cartographie.geojson',payload);z.writestr('sig/positions.csv',table.to_csv(index=False));z.writestr('sig/LIRE.txt',GIS_LIMITS)
                results,count=gis_results(state['gis15'],p,state)
                if count:z.writestr('sig/resultats.geojson',results)
            except (ValueError,TypeError,KeyError):pass
        z.writestr('LIRE.txt','HydroRestore V15 — résultats exploratoires. Les profils fictifs et mesures synthétiques ne sont pas des données terrain. Le JSON conserve les données brutes et les variantes ; recalculer les analyses après ouverture. '+LIMITS+' '+GVF_LIMITS)
    return buf.getvalue()


def v10_tests():
    rows=[]
    def check(name,v):rows.append({'Test':name,'Réussi':bool(v)})
    # Elevated flat internal to the minor bed, not a global bed minimum.
    s=make_profile([-8,-5,-4,-2,-1,1,2,4,5,8],[5,3,1,1,0,0,1,1,3,5],-5,5,.03,.06,.06,.001,'Banquettes test')
    q1=reach_flow(s,1-1e-6);q2=reach_flow(s,1+1e-6)
    check('V10 banquettes : continuité locale',abs(q2-q1)<1e-4)
    check('V10 banquettes : inversion au-dessus',np.isclose(reach_result(s,reach_flow(s,1.2),20,.045)['Cote eau (m)'],1.2))
    check('V10 sous-sections : conservation aire',np.isclose(sum(v[0] for v in reach_parts(s,1.2)),profile_geometry(s.x,s.z,1.2)[0]))
    check('V10 sous-sections : conservation débit',np.isclose(sum(reach_zone_flows(s,1.2)),reach_flow(s,1.2)))
    pocket=make_profile([-10,-8,-6,-4,-2,0,2,4,8,10],[6,.5,3,2,1,0,1,2,3,6],-4,4,.03,.065,.09,.001,'Saut test')
    try:normal_stage(pocket,26.);refused=False
    except ValueError:refused=True
    check('V10 saut de connectivité : débit dans le saut refusé',refused)
    multi=make_profile([-100,-90,-50,-10,-5,0,5,10,20],[6,4,.99,1,.5,0,.5,3,6],-90,10,.03,.06,.06,.001,'Racines test')
    try:normal_stage(multi,4.);refused=False
    except ValueError as e:refused='Plusieurs hauteurs' in str(e)
    check('V10 plusieurs racines : ambiguïté détectée',refused)
    a,b=default_profile(),default_profile(True);p={'nom':'Test','Q':20.,'d50':20.,'tc':.045,'avant':a,'apres':b}
    d=pd.DataFrame({'date':pd.to_datetime(['2024-01-01','2024-01-03']),'Q':[20.,20.]});o=common_daily(d,a,b,20,.045);c=period_stats(o).iloc[0]
    check('V10 année bissextile : jours attendus',c['Jours attendus']==366)
    check('V10 couverture observations : 2/366',np.isclose(c['Couverture observations (%)'],200/366))
    check('V10 couverture modèle : 100 % des observés',c['Couverture commune (%)']==100)
    o.attrs.update(start='2024-01-01',end='2024-02-29');m=period_stats(o,True)
    check('V10 mois absent représenté',len(m)==2 and m.iloc[1]['Jours observés']==0 and np.isnan(m.iloc[1]['Après majeur (%)']))
    check('V10 épisodes : interruption par jour manquant',len(episodes(o).query('Scénario == "Après"'))==2)
    state={'variants9':{'A':b},'variantsbase9':variant_base(p),'rawhyd10':(d,'Test',date(2024,1,1),date(2024,12,31)),'metadata10':{'Cours d’eau':'Test'},'editor7':{'signature':(a,b),'base':a,'draft':b,'steps':[(a,'test')],'serial':1}}
    loaded,restored=read_workspace(workspace_bytes(p,state));check('V10 JSON : projet intact',loaded==p);check('V10 JSON : variantes et brouillon',restored['variants9']==state['variants9'] and restored['editor7']['draft']==b and len(restored['editor7']['steps'])==1);check('V10 JSON : chronique et métadonnées',restored['rawhyd10'][0].equals(d) and restored['metadata10']==state['metadata10']);check('V10 JSON : rétrocompatibilité',read_workspace(project_bytes(p))[0]==p)
    return pd.DataFrame(rows)


# --- V11 : diagnostic longitudinal à sections indépendantes ---
TR_COLS = ['section','pk_m','scenario','x','z','lim_g','lim_d','n_mineur','n_gauche','n_droite','pente','connecte']
TR_LIMIT = 30


def validate_troncon(sections):
    if not 2 <= len(sections) <= TR_LIMIT:
        raise ValueError('Le tronçon doit contenir 2 à 30 sections appariées.')
    names=set(); pks=set(); out=[]; points=0
    for item in sections:
        name=str(item['section']).strip(); pk=float(item['pk_m'])
        if not name or name[0] in '=+-@' or len(name)>60 or name in names or not np.isfinite(pk) or pk<0 or pk>1e7 or pk in pks:
            raise ValueError('Identifiants uniques (commençant par une lettre ou un chiffre de préférence) et chaînages distincts, finis, positifs ou nuls (m).')
        a,b=item['avant'],item['apres']
        a,b=current_reach_profile(a),current_reach_profile(b)
        points+=len(a.x)+len(b.x)
        if max(len(a.x),len(b.x))>500:raise ValueError('500 points maximum par profil dans ce module.')
        names.add(name);pks.add(pk);out.append(dict(section=name,pk_m=pk,avant=a,apres=b))
    if points>12000:raise ValueError('12 000 points maximum pour le tronçon complet.')
    return sorted(out,key=lambda item:item['pk_m'])


def demo_troncon():
    sections=[]
    for i,(pk,scale) in enumerate(zip([0.,65.,150.,260.,400.],[1.,.85,1.12,.93,1.05])):
        pair={}
        for k,after in [('avant',False),('apres',True)]:
            s=default_profile(after); sx=np.asarray(s.x)*scale
            # Same vertical datum and extents before/after; fictitious downstream fall.
            sz=np.asarray(s.z)+100.-.001*pk
            pair[k]=make_profile(sx,sz,s.left*scale,s.right*scale,s.n,s.nf,s.nright,.001*(.8+.1*i),'Démonstration V11 (fictive)',s.connected)
        sections.append(dict(section=f'P{i+1:02d}',pk_m=pk,**pair))
    return validate_troncon(sections)


def troncon_frame(sections):
    rows=[]
    for item in validate_troncon(sections):
        for k in ('avant','apres'):
            s=item[k]
            for x,z in zip(s.x,s.z):rows.append([item['section'],item['pk_m'],k,x,z,s.left,s.right,s.n,s.nf,s.nright,s.I,int(s.connected)])
    return pd.DataFrame(rows,columns=TR_COLS)


def read_troncon_csv(raw):
    if len(raw)>3_000_000:raise ValueError('CSV limité à 3 Mo.')
    d=pd.read_csv(io.BytesIO(raw),sep=None,engine='python',encoding='utf-8-sig',dtype={'section':str,'scenario':str})
    missing=set(TR_COLS)-set(d.columns)
    if missing:raise ValueError('Colonnes manquantes : '+', '.join(sorted(missing)))
    d=d[TR_COLS].copy()
    if d.empty or len(d)>12000 or d.isna().any().any():raise ValueError('CSV vide, incomplet ou trop volumineux.')
    d['section']=d.section.str.strip();d['scenario']=d.scenario.str.strip().str.lower()
    if not d.scenario.isin(['avant','apres']).all():raise ValueError('scenario doit être avant ou apres (sans accent).')
    for k in TR_COLS[1:]:
        if k!='scenario':d[k]=pd.to_numeric(d[k],errors='raise')
    if not np.isfinite(d.select_dtypes(include='number').to_numpy()).all():raise ValueError('Valeurs numériques finies requises.')
    if not d.connecte.isin([0,1]).all():raise ValueError('connecte : 0 ou 1.')
    items=[]
    for name,g in d.groupby('section',sort=False):
        if g.pk_m.nunique()!=1 or set(g.scenario)!= {'avant','apres'}:raise ValueError(f'{name} : un chaînage et deux scénarios requis.')
        item={'section':name,'pk_m':float(g.pk_m.iloc[0])}
        for k,h in g.groupby('scenario'):
            for col in TR_COLS[5:]:
                if h[col].nunique()!=1:raise ValueError(f'{name}/{k} : {col} doit être constant sur le profil.')
            # Preserve file order; never silently repair repeated or reversed x.
            if not (np.diff(h.x)>0).all():raise ValueError(f'{name}/{k} : x doit être strictement croissant.')
            r=h.iloc[0];item[k]=make_profile(h.x.to_numpy(),h.z.to_numpy(),r.lim_g,r.lim_d,r.n_mineur,r.n_gauche,r.n_droite,r.pente,'CSV tronçon (origine non vérifiée)',bool(r.connecte))
        items.append(item)
    return validate_troncon(items)


def troncon_pack(data):
    return {'sections':[dict(section=i['section'],pk_m=i['pk_m'],avant=asdict(i['avant']),apres=asdict(i['apres'])) for i in validate_troncon(data['sections'])],
            'reference':str(data.get('reference',''))[:200],'source':str(data.get('source',''))[:200],'aligned':bool(data.get('aligned',False))}


def troncon_unpack(data):
    items=[dict(section=i['section'],pk_m=i['pk_m'],avant=profile_from_dict(i['avant']),apres=profile_from_dict(i['apres'])) for i in data['sections']]
    reference=str(data.get('reference',''))[:200]
    return dict(sections=validate_troncon(items),reference=reference,source=str(data.get('source',''))[:200],aligned=data.get('aligned') is True and bool(reference.strip()))


def troncon_signature(data,p):
    return hashlib.sha256(json.dumps([troncon_pack(data),p['Q'],p['d50'],p['tc']],sort_keys=True,allow_nan=False).encode()).hexdigest()


def troncon_diagnostic(sections,Q,d50,tc,aligned=False):
    sections=validate_troncon(sections);rows=[];area_rows=[];intervals=[]
    metrics=['Cote eau (m)','Hauteur max (m)','Vitesse moyenne (m/s)','Section active (m²)','Largeur active (m)','Contrainte mineure (Pa)','Shields / seuil','Puissance spécifique (W/m²)','Débit majeur total (%)','Froude global indicatif']
    for item in sections:
        name,pk=item['section'],item['pk_m']
        for k,label in [('avant','Avant'),('apres','Après')]:
            s=item[k];row={'Section':name,'PK (m)':pk,'Scénario':label,'Fond min. (m)':min(s.z),'Pente locale (m/m)':s.I,'État':'OK',**{m:np.nan for m in metrics}}
            try:
                r=reach_result(s,Q,d50,tc);row.update({m:r[m] for m in metrics})
            except ValueError as exc:row['État']=str(exc)
            rows.append(row)
        ar={'Section':name,'PK (m)':pk,'Déblai (m²)':np.nan,'Remblai (m²)':np.nan,'État':'Repères non confirmés'}
        if aligned:
            try:
                e=earthwork(item['avant'],item['apres'])
                if e['same_extent']:ar.update({'Déblai (m²)':e['cut'],'Remblai (m²)':e['fill'],'État':'OK'})
                else:ar['État']='Emprises avant/après différentes : volume non estimé'
            except ValueError as exc:ar['État']=str(exc)
        area_rows.append(ar)
    for a,b in zip(area_rows,area_rows[1:]):
        length=b['PK (m)']-a['PK (m)']; valid=a['État']==b['État']=='OK'
        cut=(a['Déblai (m²)']+b['Déblai (m²)'])*length/2 if valid else np.nan
        fill=(a['Remblai (m²)']+b['Remblai (m²)'])*length/2 if valid else np.nan
        intervals.append({'Intervalle':a['Section']+' – '+b['Section'],'PK début (m)':a['PK (m)'],'PK fin (m)':b['PK (m)'],'Longueur (m)':length,'Déblai (m³)':cut,'Remblai (m³)':fill,'Bilan remblai − déblai (m³)':fill-cut,'État':'OK' if valid else 'Non estimé'})
    return pd.DataFrame(rows),pd.DataFrame(area_rows),pd.DataFrame(intervals)


def troncon_long_fig(rows,aligned):
    fig=go.Figure()
    for name,color in COLORS.items():
        d=rows[rows['Scénario']==name].sort_values('PK (m)')
        if aligned:
            fig.add_scatter(x=d['PK (m)'],y=d['Fond min. (m)'],name='Fond '+name,mode='lines+markers',line=dict(color=color,dash='dot'),connectgaps=False)
            fig.add_scatter(x=d['PK (m)'],y=d['Cote eau (m)'],name='Cote locale '+name,mode='markers',marker=dict(color=color,size=10,symbol='diamond'),connectgaps=False)
        else:
            fig.add_scatter(x=d['PK (m)'],y=d['Hauteur max (m)'],name='Profondeur '+name,mode='markers',marker=dict(color=color,size=10))
    fig.update_layout(xaxis_title='Chaînage amont → aval (m)',yaxis_title='Cote (m)' if aligned else 'Profondeur maximale (m)',height=380,legend=dict(orientation='h'))
    return fig


def troncon_metrics_fig(rows):
    fields=['Vitesse moyenne (m/s)','Contrainte mineure (Pa)','Largeur active (m)','Débit majeur total (%)']
    fig=make_subplots(rows=2,cols=2,subplot_titles=fields)
    for name,color in COLORS.items():
        d=rows[rows['Scénario']==name].sort_values('PK (m)')
        for j,k in enumerate(fields):fig.add_scatter(x=d['PK (m)'],y=d[k],name=name,legendgroup=name,showlegend=j==0,mode='markers+lines',connectgaps=False,line=dict(color=color),row=j//2+1,col=j%2+1)
    fig.update_xaxes(title_text='PK (m)');fig.update_layout(height=520,legend=dict(orientation='h'))
    return fig


def troncon_3d(sections,which):
    fig=go.Figure(); color=COLORS['Avant' if which=='avant' else 'Après']
    for item in validate_troncon(sections):
        s=item[which];fig.add_trace(go.Scatter3d(x=s.x,y=[item['pk_m']]*len(s.x),z=s.z,mode='lines',name=item['section'],line=dict(color=color,width=5)))
    fig.update_layout(height=500,scene=dict(xaxis_title='x transversal (m)',yaxis_title='PK (m)',zaxis_title='Cote (m)',aspectmode='manual',aspectratio=dict(x=1,y=2,z=.6)))
    return fig


def troncon_export(data,p,results):
    rows,areas,intervals=results;buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine='openpyxl') as w:
        for name,df in [('Profils',troncon_frame(data['sections'])),('Hydraulique locale',rows),('Surfaces',areas),('Volumes',intervals)]:df.to_excel(w,sheet_name=name,index=False)
        pd.DataFrame({'Paramètre':['Source','Référentiel','Repères confirmés','Q (m³/s)','D50 (mm)','Shields','Méthode','Limites'], 'Valeur':[data['source'],data['reference'],str(data['aligned']),p['Q'],p['d50'],p['tc'],'Sections indépendantes ; moyenne des aires aux extrémités','Pas de ligne d’eau, pas de propagation ni de cubature 3D.']}).to_excel(w,sheet_name='Hypothèses',index=False)
        for sheet in w.book.worksheets:
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.data_type=='f':cell.data_type='s'
    return buf.getvalue()


# --- V12.1 : configuration directe du tronçon ---
TR_EDIT_COLS = ['Section','PK (m)','Fond avant (m)','Fond après (m)','Pente avant (m/m)','Pente après (m/m)']


def troncon_edit_frame(sections):
    return pd.DataFrame([[i['section'],i['pk_m'],min(i['avant'].z),min(i['apres'].z),i['avant'].I,i['apres'].I] for i in validate_troncon(sections)],columns=TR_EDIT_COLS)


def translate_section(s, bottom, slope):
    bottom,slope=float(bottom),float(slope)
    if not np.isfinite(bottom) or not np.isfinite(slope):raise ValueError('Cote de fond et pente finies requises.')
    shift=bottom-min(s.z)
    if shift==0 and slope==s.I:return s
    return make_profile(s.x,np.asarray(s.z)+shift,s.left,s.right,s.n,s.nf,s.nright,slope,'Profil modifié : '+s.source[:140],s.connected)


def edit_troncon_table(sections,frame):
    sections=validate_troncon(sections)
    if len(frame)!=len(sections) or not set(TR_EDIT_COLS)<=set(frame.columns) or frame[TR_EDIT_COLS].isna().any().any():
        raise ValueError('Le tableau doit contenir une ligne complète par section.')
    out=[]
    for item,row in zip(sections,frame[TR_EDIT_COLS].itertuples(index=False,name=None)):
        name,pk,za,zb,ia,ib=row
        out.append(dict(section=str(name),pk_m=float(pk),avant=translate_section(item['avant'],za,ia),apres=translate_section(item['apres'],zb,ib)))
    return validate_troncon(out)


def generate_troncon(a,b,count,pk0,length,za,zb,ia,ib):
    count=int(count);pk0,length,za,zb,ia,ib=map(float,(pk0,length,za,zb,ia,ib))
    if not 2<=count<=TR_LIMIT or not np.isfinite([pk0,length,za,zb,ia,ib]).all() or pk0<0 or length<=0 or pk0+length>1e7:
        raise ValueError('2 à 30 sections, longueur positive et PK entre 0 et 10 000 000 m.')
    return validate_troncon([dict(section=f'P{i+1:02d}',pk_m=float(pk0+d),avant=translate_section(a,za-ia*d,ia),apres=translate_section(b,zb-ib*d,ib)) for i,d in enumerate(np.linspace(0,length,count))])


def commit_troncon_edit(state,sections):
    # Valider avant toute mutation. Le projet transversal courant n’est pas écrasé.
    checked=validate_troncon(sections)
    data=state['troncon11']
    if checked==validate_troncon(data['sections']):return False
    state['troncon11']=dict(data,sections=checked,aligned=False,source='Tronçon personnalisé · '+str(data.get('source',''))[:150].removeprefix('Tronçon personnalisé · '))
    for key in ('tr11result','gvf12result'):state.pop(key,None)
    state['rev6']+=1
    return True


def direct_troncon_profile(st,item,which,rev):
    s=item[which]; key='tr122prof'+which+str(rev)+item['section']
    st.caption('x en mètres de la rive gauche vers la rive droite (vue vers l’aval) ; z dans le référentiel vertical du projet. Les points doivent être classés par x croissant.')
    st.caption('Les coordonnées sont modifiables directement, y compris par ajout ou suppression de lignes. Les limites du lit mineur doivent rester dans le profil.')
    with st.form(key):
        points=st.data_editor(section_frame(s),num_rows='dynamic',hide_index=True,width='stretch',key=key+'points',column_config={'x':st.column_config.NumberColumn('x (m)',required=True,format='%.4f'),'z':st.column_config.NumberColumn('z (m)',required=True,format='%.4f')})
        c=st.columns(2);left=c[0].number_input('Limite gauche du lit mineur (m)',value=float(s.left),format='%.4f');right=c[1].number_input('Limite droite du lit mineur (m)',value=float(s.right),format='%.4f')
        c=st.columns(3);n=c[0].number_input('Manning lit mineur',.01,.30,float(s.n),step=.005,format='%.3f');nl=c[1].number_input('Manning rive gauche',.01,.30,float(s.nf),step=.005,format='%.3f');nr=c[2].number_input('Manning rive droite',.01,.30,float(s.nright),step=.005,format='%.3f')
        slope=st.number_input('Pente locale (m/m)',.00001,.1,float(s.I),step=.0001,format='%.5f')
        connected=st.checkbox('Exclure les dépressions isolées',value=s.connected)
        source=st.text_input('Origine / référence du profil',value=s.source,max_chars=200)
        submitted=st.form_submit_button('Enregistrer ce profil',type='primary')
    if submitted:
        try:
            if not 3<=len(points)<=500 or points[['x','z']].isna().any().any():raise ValueError('Entre 3 et 500 points complets par profil.')
            edited=make_profile(points.x.to_numpy(float),points.z.to_numpy(float),left,right,n,nl,nr,slope,source,connected)
            if edited==s:st.info('Aucune modification.');return
            if (edited.x,edited.z)!=(s.x,s.z) and edited.source==s.source:
                edited=replace(edited,source='Profil modifié : '+s.source[:140])
            seq=[dict(i,**{which:edited}) if i['section']==item['section'] else i for i in st.session_state.troncon11['sections']]
            if commit_troncon_edit(st.session_state,seq):st.rerun()
        except (ValueError,TypeError) as e:st.error(str(e))


def troncon_configure(st,p,data,sections,rev):
    state=st.session_state
    st.subheader('Configuration du tronçon')
    st.caption('Les modifications sont enregistrées dans le projet et utilisées dans Tronçon fluvial et Lignes d’eau. Les calculs précédents sont invalidés ; reconfirmer les repères après modification.')
    with st.expander('Créer un nouveau tronçon à partir des profils du projet',expanded=False):
        st.write('Génère des sections régulièrement espacées à partir des deux profils du projet courant. Les fonds sont translatés selon les pentes choisies. Géométrie synthétique dérivée, à adapter aux levés de terrain.')
        with st.form('tr122generate'+str(rev)):
            c=st.columns(3);count=c[0].number_input('Nombre de sections',2,TR_LIMIT,len(sections));pk0=c[1].number_input('PK amont (m)',0.,1e7,float(sections[0]['pk_m']));length=c[2].number_input('Longueur (m)',.01,1e7,float(sections[-1]['pk_m']-sections[0]['pk_m']))
            c=st.columns(2);za=c[0].number_input('Cote de fond amont avant (m)',value=float(min(sections[0]['avant'].z)),format='%.3f');zb=c[1].number_input('Cote de fond amont après (m)',value=float(min(sections[0]['apres'].z)),format='%.3f')
            c=st.columns(2);ia=c[0].number_input('Pente avant (m/m)',.00001,.1,float(p['avant'].I),format='%.5f');ib=c[1].number_input('Pente après (m/m)',.00001,.1,float(p['apres'].I),format='%.5f')
            confirm=st.checkbox('Je confirme le remplacement des sections du tronçon actuel')
            if st.form_submit_button('Générer le tronçon'):
                try:
                    if not confirm:raise ValueError('Confirmer le remplacement avant de générer.')
                    seq=generate_troncon(p['avant'],p['apres'],count,pk0,length,za,zb,ia,ib)
                    if commit_troncon_edit(state,seq):
                        state.troncon11['source']='Tronçon généré à partir du projet courant (géométrie dérivée)';state.pop('gis15',None);st.rerun()
                except ValueError as e:st.error(str(e))
    st.markdown('**Tableau longitudinal modifiable**')
    st.caption('Modifier directement les cellules. Une nouvelle cote de fond translate verticalement tout le profil, sans changer sa forme. La pente locale est indépendante du chaînage et des altitudes : vérifier leur cohérence.')
    with st.form('tr122table'+str(rev)):
        frame=st.data_editor(troncon_edit_frame(sections),hide_index=True,width='stretch',key='tr122grid'+str(rev),column_config={'Section':st.column_config.TextColumn(required=True,max_chars=60),'PK (m)':st.column_config.NumberColumn(required=True,min_value=0.,max_value=1e7,format='%.3f'),**{k:st.column_config.NumberColumn(required=True,format='%.4f') for k in TR_EDIT_COLS[2:4]},**{k:st.column_config.NumberColumn(required=True,min_value=.00001,max_value=.1,format='%.5f') for k in TR_EDIT_COLS[4:]}})
        if st.form_submit_button('Enregistrer les modifications du tableau',type='primary'):
            try:
                if commit_troncon_edit(state,edit_troncon_table(sections,frame)):st.rerun()
                else:st.info('Aucune modification.')
            except (ValueError,TypeError) as e:st.error(str(e))
    selected=st.selectbox('Section à examiner / modifier',[i['section'] for i in sections],key='tr11select'+str(rev));item=next(i for i in sections if i['section']==selected)
    st.plotly_chart(overlay_fig(item['avant'],item['apres']),width='stretch',key='tr11section')
    with st.expander('Modifier directement la géométrie et les paramètres de la section',expanded=False):
        which=st.radio('Scénario à modifier',['avant','apres'],format_func=lambda x:'Avant restauration' if x=='avant' else 'Après restauration',horizontal=True,key='tr122which'+str(rev)+selected)
        direct_troncon_profile(st,item,which,rev)
    with st.expander('Ajouter ou dupliquer une section',expanded=False):
        with st.form('tr122add'+str(rev)+selected):
            defaultname=next((f'P{i:02d}' for i in range(1,100) if f'P{i:02d}' not in {s['section'] for s in sections}),'Nouvelle')
            name=st.text_input('Identifiant de la nouvelle section',value=defaultname,max_chars=60)
            pk=st.number_input('Nouveau PK (m)',0.,1e7,min(1e7,float(sections[-1]['pk_m'])+50.),format='%.3f')
            mode=st.radio('Géométrie de départ',['Dupliquer la section sélectionnée','Utiliser les profils du projet courant'])
            c=st.columns(2);za=c[0].number_input('Cote du fond avant (m)',value=float(min(item['avant'].z)),format='%.3f');zb=c[1].number_input('Cote du fond après (m)',value=float(min(item['apres'].z)),format='%.3f')
            if st.form_submit_button('Ajouter la section',disabled=len(sections)>=TR_LIMIT):
                try:
                    a,b=(item['avant'],item['apres']) if mode.startswith('Dupliquer') else (p['avant'],p['apres'])
                    seq=list(sections)+[dict(section=name,pk_m=pk,avant=translate_section(a,za,a.I),apres=translate_section(b,zb,b.I))]
                    if commit_troncon_edit(state,seq):st.rerun()
                except ValueError as e:st.error(str(e))
        if len(sections)>=TR_LIMIT:st.info('Limite : 30 sections.')
    return selected,item


def v122_tests():
    rows=[]
    def check(name,v):rows.append({'Test':'V12.1 '+name,'Réussi':bool(v)})
    sec=demo_troncon();frame=troncon_edit_frame(sec);check('table inchangée',edit_troncon_table(sec,frame)==sec)
    frame.loc[0,['Section','PK (m)','Fond avant (m)','Pente après (m/m)']]=['Amont',10.,103.,.002]
    new=edit_troncon_table(sec,frame);check('nom et PK modifiables',new[0]['section']=='Amont' and new[0]['pk_m']==10.);check('translation intégrale du fond',np.allclose(np.array(new[0]['avant'].z)-np.array(sec[0]['avant'].z),3.));check('pente indépendante avant/après',new[0]['apres'].I==.002 and new[0]['avant'].I==sec[0]['avant'].I)
    bad=frame.copy();bad.loc[1,'PK (m)']=10.
    try:edit_troncon_table(sec,bad);ok=False
    except ValueError:ok=True
    check('PK dupliqué refusé',ok)
    gen=generate_troncon(sec[0]['avant'],sec[0]['apres'],4,100,300,50,51,.002,.003)
    check('génération chaînage',len(gen)==4 and [i['pk_m'] for i in gen]==[100.,200.,300.,400.]);check('fonds indépendants',np.isclose(min(gen[-1]['avant'].z),49.4) and np.isclose(min(gen[-1]['apres'].z),50.1));check('pentes appliquées',all(i['avant'].I==.002 and i['apres'].I==.003 for i in gen))
    state=dict(troncon11=dict(sections=sec,source='Test',reference='Commun',aligned=True),rev6=1,tr11result='ancien',gvf12result='ancien');check('édition invalide les résultats',commit_troncon_edit(state,new) and 'tr11result' not in state and 'gvf12result' not in state and state['rev6']==2 and not state['troncon11']['aligned']);check('référentiel conservé à reconfirmer',state['troncon11']['reference']=='Commun')
    check('édition identique sans invalidation',not commit_troncon_edit(state,new) and state['rev6']==2)
    p=dict(nom='Test',Q=20.,d50=20.,tc=.045,avant=sec[0]['avant'],apres=sec[0]['apres']);p2,s2=read_workspace(workspace_bytes(p,state));check('JSON sauvegarde sections modifiées',p2==p and s2['troncon11']==state['troncon11'])
    return pd.DataFrame(rows)


def troncon_page(st,p,rev):
    st.header('Tronçon fluvial · plusieurs sections')
    st.info('V11 — Diagnostic local de sections successives à débit commun. Les points d’eau sont calculés indépendamment. Pour les remous et les cotes couplées par l’équation d’énergie, ouvrir le module Lignes d’eau (V12).')
    state=st.session_state
    if 'troncon11' not in state:state.troncon11=dict(sections=demo_troncon(),source='Tronçon fictif de démonstration',reference='Repère fictif commun (m)',aligned=True)
    data=state.troncon11;sections=data['sections']
    with st.expander('Importer ou préparer un tronçon CSV',expanded=False):
        st.markdown('Un fichier unique contient toutes les sections. **Une ligne = un point topographique**, `avant` et `apres` par section. Le PK croît de l’amont vers l’aval ; x croît de la rive gauche vers la rive droite (vue vers l’aval). Les altitudes z doivent intégrer le fond immergé et être dans le même référentiel. Les profils avant/après doivent partager le même repère transversal, sans décalage.')
        st.dataframe(pd.DataFrame({'Colonne':TR_COLS,'Unité / définition':['Identifiant unique par PK','Distance longitudinale (m)','avant ou apres','Distance transversale (m)','Altitude (m)','Limite gauche (m)','Limite droite (m)','Manning chenal','Manning gauche','Manning droite','m/m','1 : exclure les dépressions isolées ; 0 : inclure']}),hide_index=True,width='stretch')
        st.download_button('Télécharger le modèle CSV fictif complet',troncon_frame(demo_troncon()).to_csv(index=False),'modele_troncon.csv','text/csv')
        file=st.file_uploader('Importer le CSV du tronçon',type='csv',key='tr11file'+str(rev))
        c1,c2=st.columns(2)
        if c1.button('Charger le CSV',disabled=file is None,key='tr11load'):
            try:
                state.troncon11=dict(sections=read_troncon_csv(file.getvalue()),source=file.name[:200],reference='',aligned=False);state.pop('gis15',None);state.pop('tr11result',None);state.pop('gvf12result',None);state.rev6+=1;st.rerun()
            except Exception as e:st.error('Import refusé : '+str(e))
        if c2.button('Recharger la démonstration',key='tr11demo'):
            state.troncon11=dict(sections=demo_troncon(),source='Tronçon fictif de démonstration',reference='Repère fictif commun (m)',aligned=True);state.pop('gis15',None);state.pop('tr11result',None);state.pop('gvf12result',None);state.rev6+=1;st.rerun()
    st.caption('Source : '+data['source'])
    with st.form('tr11ref'+str(rev)):
        ref=st.text_input('Référentiel vertical / repères des profils',value=data['reference'],max_chars=200)
        aligned=st.checkbox('Je confirme les repères x et z communs avant/après et les cotes z communes à toutes les sections',value=data['aligned'])
        if st.form_submit_button('Enregistrer les repères'):
            if aligned and not ref.strip():st.error('Renseigner le référentiel avant de confirmer.')
            else:data['reference']=ref;data['aligned']=aligned;st.rerun()
    cols=st.columns(3);cols[0].metric('Sections',len(sections));cols[1].metric('Longueur étudiée',f'{sections[-1]["pk_m"]-sections[0]["pk_m"]:g} m');cols[2].metric('Débit commun',f'{p["Q"]:g} m³/s')
    selected,item=troncon_configure(st,p,data,sections,rev)
    with st.expander('Modifier les sections avec l’atelier existant'):
        st.caption('Copier une section vers le projet courant pour utiliser l’éditeur de restauration. Puis réinjecter les profils modifiés dans le tronçon. Les paramètres globaux Q, D50 et Shields ne changent pas.')
        st.warning('Cette opération remplace les deux profils du projet courant et peut invalider ses variantes ou son brouillon. Sauvegarder le projet si nécessaire.')
        if st.button('Ouvrir cette section dans le projet courant',key='tr11open'):
            p['avant']=item['avant'];p['apres']=item['apres'];state.rev6+=1;state.hr_page='Éditeur de restauration';st.rerun()
        with st.form('tr11edit'+str(rev)+selected):
            newname=st.text_input('Identifiant de section',value=item['section'],max_chars=60)
            pk=st.number_input('Chaînage (m)',min_value=0.,max_value=1e7,value=float(item['pk_m']))
            action=st.radio('Opération',['Mettre à jour identifiant / PK','Remplacer par les deux profils du projet courant','Ajouter les deux profils du projet courant'],key='tr11action')
            if st.form_submit_button('Appliquer au tronçon'):
                try:
                    new=dict(section=newname,pk_m=pk,avant=item['avant'],apres=item['apres']) if action.startswith('Mettre') else dict(section=newname,pk_m=pk,avant=p['avant'],apres=p['apres'])
                    seq=[i for i in sections if i['section']!=selected] if not action.startswith('Ajouter') else list(sections)
                    if commit_troncon_edit(state,seq+[new]):st.rerun()
                except ValueError as e:st.error(str(e))
        if st.button('Retirer cette section',disabled=len(sections)<=2,key='tr11remove'):
            if commit_troncon_edit(state,[i for i in sections if i['section']!=selected]):st.rerun()
    if data['aligned'] and st.checkbox('Afficher les sections en 3D (vue schématique)',key='tr113d'):
        which=st.radio('Scénario 3D',['Avant','Après'],horizontal=True,key='tr113dwhich');st.plotly_chart(troncon_3d(sections,'avant' if which=='Avant' else 'apres'),width='stretch');st.caption('Axe de rivière redressé, échelles visuelles déformées ; ce n’est ni une carte ni un MNT interpolé.')
    sig=troncon_signature(data,p)
    if st.button('Calculer le diagnostic du tronçon',type='primary',key='tr11calc'):
        with st.spinner('Calcul indépendant des sections…'):state.tr11result=(sig,troncon_diagnostic(sections,p['Q'],p['d50'],p['tc'],data['aligned']))
    saved=state.get('tr11result')
    if saved and saved[0]==sig:
        rows,areas,intervals=saved[1];st.subheader('Profil longitudinal et indicateurs locaux')
        st.metric('Sections modélisables avant et après',f'{int(rows.groupby("Section")["État"].apply(lambda s:(s=="OK").all()).sum())}/{len(sections)}')
        st.plotly_chart(troncon_long_fig(rows,data['aligned']),width='stretch',key='tr11long');st.caption('Les cotes d’eau sont des points indépendants. Les segments du fond relient les minima des sections, sans levé entre les sections.')
        st.plotly_chart(troncon_metrics_fig(rows),width='stretch',key='tr11metrics');st.caption('Les lignes relient les indicateurs locaux à titre visuel. Les échecs de calcul restent manquants.')
        with st.expander('Détail hydraulique par section'):st.dataframe(rows.round(3),hide_index=True,width='stretch')
        st.subheader('Terrassements entre sections')
        valid=intervals['État']=='OK'; length=intervals.loc[valid,'Longueur (m)'].sum(); total=intervals['Longueur (m)'].sum()
        if valid.any():
            c=st.columns(3);c[0].metric('Déblai estimé',f'{intervals.loc[valid,"Déblai (m³)"].sum():,.1f} m³');c[1].metric('Remblai estimé',f'{intervals.loc[valid,"Remblai (m³)"].sum():,.1f} m³');c[2].metric('Longueur couverte',f'{length/total*100:.1f} %')
            fig=go.Figure();fig.add_bar(x=intervals.Intervalle,y=intervals['Déblai (m³)'],name='Déblai',marker_color='#c47d39');fig.add_bar(x=intervals.Intervalle,y=intervals['Remblai (m³)'],name='Remblai',marker_color='#087f85');fig.update_layout(barmode='group',yaxis_title='Volume (m³)',height=320);st.plotly_chart(fig,width='stretch',key='tr11vol')
        if not valid.all():st.warning('Bilan incomplet : aucune extrapolation des intervalles non estimables. Confirmer les repères et fournir les mêmes emprises avant/après.')
        st.latex(r'V_{i,i+1}=\frac{A_i+A_{i+1}}{2}\,(PK_{i+1}-PK_i)');st.caption('Méthode des aires moyennes, séparément pour déblai et remblai. Approximation entre levés, sans foisonnement ni correction des courbes. [Référence FHWA](https://highways.fhwa.dot.gov/federal-lands/pddm/dpg/earthwork-design).')
        st.dataframe(areas.round(3),hide_index=True,width='stretch');st.dataframe(intervals.round(3),hide_index=True,width='stretch')
        st.download_button('Exporter le diagnostic longitudinal Excel',troncon_export(data,p,saved[1]),'diagnostic_troncon.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='tr11xlsx')
        st.download_button('Exporter les volumes CSV',intervals.to_csv(index=False,sep=';'),'volumes_troncon.csv',key='tr11volcsv')
    elif saved:st.warning('Les paramètres ou profils ont changé. Relancer le diagnostic avant toute restitution.')
    st.download_button('Exporter les profils du tronçon CSV',troncon_frame(sections).to_csv(index=False),'profils_troncon.csv','text/csv',key='tr11csv')
    st.caption('Le tronçon est enregistré avec le projet JSON. Les analyses doivent être recalculées après ouverture. Les exports de la page actuelle ne sont pas un dossier d’exécution de chantier.')


def v11_tests():
    rows=[]
    def check(name,v):rows.append({'Test':'V11 '+name,'Réussi':bool(v)})
    sec=demo_troncon();d=troncon_frame(sec);r=read_troncon_csv(d.to_csv(index=False).encode());check('CSV : sections et chaînages',len(r)==5 and [i['pk_m'] for i in r]==[i['pk_m'] for i in sec]);check('CSV : coordonnées et rugosités',all(np.allclose(i[k].z,j[k].z) and np.allclose(i[k].x,j[k].x) and np.isclose(i[k].n,j[k].n) for i,j in zip(sec,r) for k in ('avant','apres')))
    check('ordre longitudinal',validate_troncon(sec[::-1])==sec)
    for name,bad in [('PK répété',[sec[0],dict(sec[1],pk_m=0.)]),('identifiant répété',[sec[0],dict(sec[1],section=sec[0]['section'])])]:
        try:validate_troncon(bad);ok=False
        except ValueError:ok=True
        check(name+' refusé',ok)
    try:read_troncon_csv(d[d.scenario=='avant'].to_csv(index=False).encode());ok=False
    except ValueError:ok=True
    check('scénario absent refusé',ok)
    a=sec[0]['avant']; b=replace(a,z=tuple(np.array(a.z)+.5));pair=[dict(section='A',pk_m=0.,avant=a,apres=b),dict(section='B',pk_m=100.,avant=a,apres=b)]
    h,ar,v=troncon_diagnostic(pair,20,20,.045,True);check('volume remblai constant',np.isclose(v.iloc[0]['Remblai (m³)'],.5*(a.x[-1]-a.x[0])*100));check('déblai nul',v.iloc[0]['Déblai (m³)']==0);check('invariance hydraulique à translation z',np.allclose(h['Vitesse moyenne (m/s)'],h.iloc[0]['Vitesse moyenne (m/s)']))
    pair2=[pair[0],dict(pair[1],apres=replace(a,z=tuple(np.array(a.z)+1.5)))];_,_,v2=troncon_diagnostic(pair2,20,20,.045,True);check('moyenne des aires variables',np.isclose(v2.iloc[0]['Remblai (m³)'],(a.x[-1]-a.x[0])*100))
    _,_,v3=troncon_diagnostic(pair,20,20,.045,False);check('volume sans repères refusé',v3['Remblai (m³)'].isna().all())
    _,_,v4=troncon_diagnostic([pair[0],dict(pair[1],apres=replace(b,x=tuple(np.array(b.x)*1.01)))],20,20,.045,True);check('emprise différente refusée',v4['Remblai (m³)'].isna().all())
    h5,_,_=troncon_diagnostic(pair,10000,20,.045,True);check('hors domaine non imputé à zéro',h5['Vitesse moyenne (m/s)'].isna().all() and (h5['État']!='OK').all())
    p={'nom':'Test','Q':20.,'d50':20.,'tc':.045,'avant':a,'apres':b};data=dict(sections=sec,source='Test',reference='Commun',aligned=True);p2,s2=read_workspace(workspace_bytes(p,{'troncon11':data}));check('JSON complet : tronçon restitué',p2==p and s2['troncon11']==data)
    check('signature invalidée par Q',troncon_signature(data,p)!=troncon_signature(data,dict(p,Q=21.)))
    return pd.DataFrame(rows)


# --- V12 : écoulement permanent progressivement varié, pas standards ---
# Alpha = 1, pente de frottement moyenne arithmétique, Q constant.
GVF_LIMITS = ('Pas standards 1D permanents en régime fluvial uniquement ; alpha = 1, débit constant, '
              'distances représentées par le chaînage. Pas de ressaut, ouvrage, apport latéral, propagation de crue '
              'ni échange transversal résolu. Hypothèses non calibrées ; sections et conditions aux limites à vérifier.')
GVF_REF = 'https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.2/theoretical-basis-for-one-dimensional-and-two-dimensional-hydrodynamic-calculations/1d-steady-flow-water-surface-profiles/equations-for-basic-profile-calculations'


def gvf_state(s,h,Q):
    """Hydraulic state at imposed absolute stage, not a normal-depth calculation."""
    low,high,_,_=topo_levels(s)
    if not np.isfinite(h) or not np.isfinite(Q) or not Q>0 or not low<h<high:
        raise ValueError('Cote hors domaine du levé ou débit non positif.')
    groups=panel_parts(s,h)
    A=sum(a for group in groups for a,_,_,_ in group)
    T=sum(w for group in groups for _,_,w,_ in group)
    K=sum(a*(a/per)**(2/3)/n for group in groups for a,per,_,n in group if a>0 and per>0)
    if min(A,T,K)<=1e-14:raise ValueError('Section active ou débitance insuffisante.')
    V=Q/A; vh=V*V/(2*G); sf=(Q/K)**2; fr=V/np.sqrt(G*A/T)
    if not np.isfinite([V,vh,sf,fr]).all():raise ValueError('État hydraulique non fini.')
    return dict(h=float(h),depth=float(h-low),A=A,T=T,K=K,V=V,vh=vh,sf=sf,fr=fr,E=float(h+vh))


def gvf_losses(up,down,L,cc,ce):
    hf=L*(up['sf']+down['sf'])/2
    dv=down['vh']-up['vh']
    ht=(cc if dv>=0 else ce)*abs(dv)
    return hf,ht


def gvf_residual(up,down,L,cc,ce):
    hf,ht=gvf_losses(up,down,L,cc,ce)
    # Subtract stage and velocity head separately to reduce datum cancellation.
    return (up['h']-down['h'])+(up['vh']-down['vh'])-hf-ht


def gvf_subcritical(r):
    # With alpha=1 this global Froude is consistent with the adopted energy head.
    # Near-critical solutions are not robust enough for this exploratory solver.
    return r['fr']<0.98


def gvf_step(s,down,Q,L,cc=.1,ce=.3):
    if not np.isfinite([Q,L,cc,ce]).all() or Q<=0 or L<=0 or not (0<=cc<=1 and 0<=ce<=1):
        raise ValueError('Débit, distance ou coefficients de pertes invalides.')
    if not gvf_subcritical(down):raise ValueError('État aval critique, proche du critique ou torrentiel.')
    low,high,_,_=topo_levels(s)
    levels=np.unique(np.r_[low,np.asarray(s.z)[(np.asarray(s.z)>low)&(np.asarray(s.z)<high)],high])
    roots=[]
    def f(h):return gvf_residual(gvf_state(s,float(h),Q),down,L,cc,ce)
    def add(h):
        try:
            r=gvf_state(s,float(h),Q)
            if gvf_subcritical(r) and abs(gvf_residual(r,down,L,cc,ce))<=1e-6:
                roots.append(float(h))
        except (ValueError,OverflowError,ZeroDivisionError):pass
    # Geometry and connectivity events form separate intervals. Never bracket a jump.
    for h in levels[1:-1]:add(h)
    for a,b in zip(levels,levels[1:]):
        if b<=a:continue
        # Open interval endpoints; logarithmic near-end samples improve detection
        # for small depths and near abrupt transitions, without crossing events.
        lo=np.nextafter(a,b);hi=np.nextafter(b,a)
        if hi<=lo:continue
        xs=np.unique(np.r_[np.linspace(lo,hi,13),a+(b-a)*np.array([.00001,.001,.01,.99,.999,.99999])])
        ys=[]
        for h in xs:
            try:ys.append(f(h))
            except (ValueError,OverflowError,ZeroDivisionError):ys.append(np.nan)
        for x,y in zip(xs,ys):
            if np.isfinite(y) and abs(y)<1e-8:add(x)
        for l,r,fl,fr in zip(xs,xs[1:],ys,ys[1:]):
            if not np.isfinite([fl,fr]).all() or fl==0 or fr==0 or np.sign(fl)==np.sign(fr):continue
            try:add(brentq(f,l,r,xtol=1e-11,maxiter=100))
            except (ValueError,RuntimeError,OverflowError,ZeroDivisionError):pass
    unique=[]
    for h in sorted(roots):
        if not unique or abs(h-unique[-1])>1e-6:unique.append(h)
    if not unique:raise ValueError('Aucune solution fluviale résolue (Fr < 0,98) : capacité, régime, discontinuité ou espacement des sections à vérifier.')
    if len(unique)>1:raise ValueError('Plusieurs solutions fluviales détectées : aucun choix arbitraire.')
    up=gvf_state(s,unique[0],Q);hf,ht=gvf_losses(up,down,L,cc,ce)
    return up,hf,ht,gvf_residual(up,down,L,cc,ce)


GVF_FIELDS=['Cote eau (m)','Profondeur max (m)','Charge totale (m)','Vitesse (m/s)','Section active (m²)','Largeur active (m)','Froude global','Pente de frottement (m/m)','Perte frottement vers aval (m)','Perte transition vers aval (m)','Résidu énergie (m)']


def gvf_profile(sections,which,Q,boundary='normal',stage=None,cc=.1,ce=.3):
    sections=validate_troncon(sections)
    if which not in ('avant','apres') or boundary not in ('normal','cote') or not np.isfinite([Q,cc,ce]).all() or not (Q>0 and 0<=cc<=1 and 0<=ce<=1):raise ValueError('Paramètres des pas standards invalides.')
    rows=[];down=None;pkdown=None
    for i,item in enumerate(reversed(sections)):
        s=item[which];pk=item['pk_m']; row={'Section':item['section'],'PK (m)':pk,'Scénario':'Avant' if which=='avant' else 'Après','Fond min. (m)':min(s.z),'État':'OK',**{k:np.nan for k in GVF_FIELDS}}
        try:
            if i==0:
                h=normal_stage(s,Q) if boundary=='normal' else float(stage)
                r=gvf_state(s,h,Q)
                if not gvf_subcritical(r):raise ValueError('Condition aval critique, proche du critique ou torrentielle (Fr ≥ 0,98).')
                hf=ht=res=np.nan
            elif down is None:raise ValueError('Non calculé : échec à une section aval.')
            else:r,hf,ht,res=gvf_step(s,down,Q,pkdown-pk,cc,ce)
            row.update(dict(zip(GVF_FIELDS,[r['h'],r['depth'],r['E'],r['V'],r['A'],r['T'],r['fr'],r['sf'],hf,ht,res])))
            down=r;pkdown=pk
        except (ValueError,TypeError) as e:row['État']=str(e);down=None
        rows.append(row)
    return pd.DataFrame(rows[::-1])


def gvf_compare(data,p,settings):
    if not data.get('aligned') or not str(data.get('reference','')).strip():raise ValueError('Confirmer le référentiel commun dans Tronçon fluvial avant le calcul.')
    mode,stage_a,stage_b,cc,ce=settings
    rows=pd.concat([gvf_profile(data['sections'],which,p['Q'],mode,h,cc,ce) for which,h in [('avant',stage_a),('apres',stage_b)]],ignore_index=True)
    a=rows[rows['Scénario']=='Avant'].set_index('Section');b=rows[rows['Scénario']=='Après'].set_index('Section');delta=pd.DataFrame({'PK (m)':a['PK (m)'],'Cote avant (m)':a['Cote eau (m)'],'Cote après (m)':b['Cote eau (m)'],'Écart de cote (m)':b['Cote eau (m)']-a['Cote eau (m)'],'Écart vitesse (m/s)':b['Vitesse (m/s)']-a['Vitesse (m/s)']}).reset_index()
    return rows,delta


def gvf_signature(data,p,settings):
    return hashlib.sha256(json.dumps([troncon_signature(data,p),list(settings)],allow_nan=False).encode()).hexdigest()


def gvf_figure(rows,energy=True):
    fig=go.Figure()
    for name,color in COLORS.items():
        d=rows[rows['Scénario']==name].sort_values('PK (m)')
        fig.add_scatter(x=d['PK (m)'],y=d['Fond min. (m)'],name='Fond '+name,mode='lines+markers',line=dict(color=color,dash='dot'),connectgaps=False)
        fig.add_scatter(x=d['PK (m)'],y=d['Cote eau (m)'],name='Eau '+name,mode='lines+markers',line=dict(color=color,width=3),connectgaps=False)
        if energy:fig.add_scatter(x=d['PK (m)'],y=d['Charge totale (m)'],name='Charge '+name,mode='lines+markers',line=dict(color=color,dash='dash'),connectgaps=False)
    fig.update_layout(height=470,xaxis_title='Chaînage amont → aval (m)',yaxis_title='Cote / charge (m)',legend=dict(orientation='h',y=-.22),margin=dict(b=100))
    return fig


def gvf_metrics(rows):
    fields=['Vitesse (m/s)','Froude global','Pente de frottement (m/m)','Perte frottement vers aval (m)']
    fig=make_subplots(rows=2,cols=2,subplot_titles=fields)
    for name,color in COLORS.items():
        d=rows[rows['Scénario']==name].sort_values('PK (m)')
        for j,k in enumerate(fields):fig.add_scatter(x=d['PK (m)'],y=d[k],name=name,legendgroup=name,showlegend=j==0,mode='lines+markers',connectgaps=False,line=dict(color=color),row=j//2+1,col=j%2+1)
    fig.add_hline(y=.98,line_dash='dot',line_color='#b36b20',row=1,col=2)
    fig.update_xaxes(title_text='PK (m)');fig.update_layout(height=520,legend=dict(orientation='h'));return fig


def gvf_export(data,p,settings,result):
    rows,delta=result;mode,ha,hb,cc,ce=settings;buf=io.BytesIO()
    meta=pd.DataFrame({'Paramètre':['Source','Référentiel','Q (m³/s)','Condition aval','Cote aval avant (m), si imposée','Cote aval après (m), si imposée','Coefficient contraction','Coefficient expansion','Alpha','Pente de frottement','Limites'], 'Valeur':[data['source'],data['reference'],p['Q'],mode,ha,hb,cc,ce,1,'Moyenne arithmétique des pentes aux sections',GVF_LIMITS]})
    with pd.ExcelWriter(buf,engine='openpyxl') as w:
        for name,d in [('Sections',rows),('Comparaison',delta),('Topographie',troncon_frame(data['sections'])),('Hypothèses',meta)]:d.to_excel(w,sheet_name=name,index=False)
        for sheet in w.book.worksheets:
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.data_type=='f':cell.data_type='s'
    return buf.getvalue()


def gvf_page(st,p,rev):
    st.header('Lignes d’eau · écoulement progressivement varié')
    st.caption('V12 — calcul permanent par pas standards, de l’aval vers l’amont, en régime fluvial. Q commun à toutes les sections.')
    state=st.session_state
    if 'troncon11' not in state:state.troncon11=dict(sections=demo_troncon(),source='Tronçon fictif de démonstration',reference='Repère fictif commun (m)',aligned=True)
    data=state.troncon11
    try:
        sections=validate_troncon(data['sections']);data['sections']=sections
    except (ValueError, KeyError, TypeError) as exc:
        st.error('Tronçon invalide : '+str(exc))
        if st.button('Configurer ou réimporter le tronçon',key='gvf_recover'):
            state.hr_page='Tronçon V11';st.rerun()
        return
    st.caption('Source : '+data['source']+' · Référentiel : '+(data['reference'] or 'non renseigné'))
    if st.button('Configurer les profils et les repères du tronçon',key='gvf_open'):
        state.hr_page='Tronçon V11';st.rerun()
    if not data.get('aligned') or not str(data.get('reference','')).strip():st.warning('Confirmer le référentiel vertical commun dans Tronçon fluvial.');return
    c=st.columns(3);c[0].metric('Sections',len(sections));c[1].metric('Longueur',f'{sections[-1]["pk_m"]-sections[0]["pk_m"]:g} m');c[2].metric('Débit',f'{p["Q"]:g} m³/s')
    downstream=sections[-1];a,b=downstream['avant'],downstream['apres'];lo=max(min(a.z),min(b.z));hi=min(a.z[0],a.z[-1],b.z[0],b.z[-1]);suggest=(lo+hi)/2
    if data['source']=='Tronçon fictif de démonstration' and lo<101.7<hi and abs(p['Q']-20.)<1e-8:suggest=101.7
    gid=reach_geometry_id(data); cfg=state.get('gvf14config'); cfg=cfg[1] if cfg and cfg[0]==gid else ('cote',suggest,suggest,.1,.3)
    glabels=['Cote d’eau commune imposée','Cotes aval distinctes','Hauteur normale aval (par scénario)'];gindex=2 if cfg[0]=='normal' else (0 if cfg[1]==cfg[2] else 1);widgetrev=str(rev)+gid[:12]
    mode_label=st.radio('Condition à la limite aval',glabels,index=gindex,key='gvf_mode'+widgetrev)
    st.caption('La cote commune est recommandée pour isoler l’effet de la restauration sous une même condition aval. La hauteur normale dépend de la pente locale aval renseignée ; ce choix ne représente pas un niveau mesuré.')
    cc=st.number_input('Coefficient de contraction',0.,1.,cfg[3],step=.05,key='gvf_cc'+widgetrev);ce=st.number_input('Coefficient d’expansion',0.,1.,cfg[4],step=.05,key='gvf_ce'+widgetrev)
    st.caption('Valeurs initiales indicatives, à adapter aux transitions. La pente de frottement résulte de Manning ; la pente locale du fond n’est utilisée que pour la condition normale aval.')
    sig=widgetrev
    if mode_label=='Hauteur normale aval (par scénario)':settings=('normal',None,None,float(cc),float(ce))
    elif mode_label=='Cote d’eau commune imposée':
        if lo>=hi:st.warning('Aucune plage altimétrique aval commune : choisir des cotes distinctes ou vérifier les profils.');return
        h=st.number_input('Cote aval commune (m)',value=float(cfg[1] if cfg[1] is not None and cfg[1]==cfg[2] else suggest),format='%.3f',key='gvf_h'+sig);settings=('cote',float(h),float(h),float(cc),float(ce));st.caption(f'Domaine topographique commun ouvert : {lo:.3f} à {hi:.3f} m (hors contraintes de régime).')
    else:
        c1,c2=st.columns(2);h1=c1.number_input('Cote aval avant (m)',value=float(cfg[1] if cfg[1] is not None else (min(a.z)+min(a.z[0],a.z[-1]))/2),format='%.3f',key='gvf_ha'+sig);h2=c2.number_input('Cote aval après (m)',value=float(cfg[2] if cfg[2] is not None else (min(b.z)+min(b.z[0],b.z[-1]))/2),format='%.3f',key='gvf_hb'+sig);settings=('cote',float(h1),float(h2),float(cc),float(ce));st.warning('Les différences de cote incluent l’effet des conditions aval distinctes.')
    state['gvf14config']=(gid,gvf14_settings(settings))
    signature=gvf_signature(data,p,settings)
    if state.get('gvf12result') and state['gvf12result'][0]!=signature:state.pop('gvf12result',None)
    if st.button('Calculer les lignes d’eau',type='primary',key='gvf_run'):
        state.pop('gvf12result',None)
        try:
            with st.spinner('Résolution des équations d’énergie…'):state.gvf12result=(signature,settings,gvf_compare(data,p,settings))
        except ValueError as e:st.error(str(e))
    saved=state.get('gvf12result')
    if not saved or saved[0]!=signature:st.info('Lancer le calcul pour les paramètres actuels.');return
    rows,delta=saved[2];valid=rows['État']=='OK';n=int(valid.sum());res=rows['Résidu énergie (m)'].abs().dropna();maxres=res.max() if len(res) else np.nan
    c=st.columns(3);c[0].metric('Sections-scénarios résolues',f'{n}/{len(rows)}');c[1].metric('Fr global maximal',f'{rows["Froude global"].max():.3f}' if n else '—');c[2].metric('Résidu énergie maximal',f'{maxres:.2e} m' if np.isfinite(maxres) else '—')
    if n<len(rows):st.warning('Calcul partiel : aucune interpolation au travers des sections non résolues ; l’échec aval bloque la remontée en amont.')
    if n and rows['Froude global'].max()>.8:st.warning('Certaines sections sont proches du régime critique. Densifier et contrôler les profils et les conditions aux limites.')
    st.plotly_chart(gvf_figure(rows,st.checkbox('Afficher les lignes de charge',True,key='gvf_energy')),width='stretch',key='gvf_fig')
    st.caption('Les segments entre sections illustrent les résultats discrets ; aucune topographie intermédiaire ni solution continue n’est calculée.')
    fig=go.Figure();fig.add_scatter(x=delta['PK (m)'],y=delta['Écart de cote (m)'],mode='lines+markers',connectgaps=False,line=dict(color='#087f85'));fig.add_hline(y=0,line_dash='dot');fig.update_layout(height=290,xaxis_title='PK (m)',yaxis_title='Après − avant (m)');st.plotly_chart(fig,width='stretch',key='gvf_delta')
    st.plotly_chart(gvf_metrics(rows),width='stretch',key='gvf_metrics')
    with st.expander('Résultats et contrôles par section',expanded=n<len(rows)):
        st.dataframe(rows.round(6),hide_index=True,width='stretch');st.dataframe(delta.round(4),hide_index=True,width='stretch')
    c1,c2=st.columns(2);c1.download_button('Exporter les lignes d’eau CSV',rows.to_csv(index=False,sep=';'),'lignes_eau.csv','text/csv');c2.download_button('Exporter le diagnostic longitudinal Excel',gvf_export(data,p,settings,saved[2]),'lignes_eau.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    st.warning(GVF_LIMITS)
    with st.expander('Équations et précautions'):
        st.latex(r'H_u=H_d+L\frac{S_{f,u}+S_{f,d}}2+C\left|\frac{V_d^2-V_u^2}{2g}\right|,\quad H=z_{eau}+\frac{V^2}{2g}')
        st.latex(r'S_f=(Q/K)^2,\quad K=\sum_i A_iR_i^{2/3}/n_i')
        st.write('Résolution par intervalles de cote sans franchir les sauts de connectivité ; seules les racines vérifiées avec Fr global < 0,98 sont retenues. Un balayage discret ne garantit pas de retrouver toutes les racines. Un Froude global ne garantit pas le régime de chaque sous-section.')
        st.markdown('[Référence méthodologique USACE – équation d’énergie]('+GVF_REF+')')


def v12_tests():
    rows=[]
    def check(name,v):rows.append({'Test':'V12 '+name,'Réussi':bool(v)})
    s=default_profile();Q=20.;h=normal_stage(s,Q);L=100.;down_s=replace(s,z=tuple(np.array(s.z)-s.I*L));down=gvf_state(down_s,h-s.I*L,Q)
    r=gvf_state(s,h,Q);check('Manning : Sf = pente en uniforme',np.isclose(r['sf'],s.I,rtol=1e-8));check('charge totale',np.isclose(r['E'],h+(Q/r['A'])**2/(2*G)))
    up,hf,ht,res=gvf_step(s,down,Q,L);check('uniforme : hauteur analytique constante',abs(up['h']-h)<1e-7);check('uniforme : perte = pente × L',abs(hf-s.I*L)<1e-8);check('uniforme : transition nulle',ht<1e-8);check('résidu énergie',abs(res)<1e-8)
    check('frottement positif',hf>0)
    up2,*_=gvf_step(s,gvf_state(down_s,h-s.I*L+.4,Q),Q,L);check('remous : cote amont relevée',up2['h']>h)
    check('remous : atténuation amont',up2['h']<h+.4)
    for name,invalid in [('cote au fond',min(s.z)),('cote limite',min(s.z[0],s.z[-1]))]:
        try:gvf_state(s,invalid,Q);ok=False
        except ValueError:ok=True
        check(name+' refusée',ok)
    try:gvf_step(s,dict(down,fr=1.1),Q,L);ok=False
    except ValueError:ok=True
    check('régime torrentiel refusé',ok)
    check('coefficient contraction',np.isclose(gvf_losses(dict(r,vh=.1),dict(r,vh=.3),L,.1,.3)[1],.02));check('coefficient expansion',np.isclose(gvf_losses(dict(r,vh=.3),dict(r,vh=.1),L,.1,.3)[1],.06))
    sec=demo_troncon();data=dict(sections=sec,reference='Commun',source='Fictif',aligned=True);p={'Q':Q,'d50':20.,'tc':.045};settings=('cote',101.7,101.7,.1,.3);df,delta=gvf_compare(data,p,settings)
    check('démo : dix sections résolues',len(df)==10 and df['État'].eq('OK').all());check('démo : condition aval imposée',np.allclose(df.groupby('Scénario').tail(1)['Cote eau (m)'],101.7));check('démo : résidus énergie',df['Résidu énergie (m)'].abs().max()<1e-6);check('charge décroissante vers aval',all((np.diff(d['Charge totale (m)'])<=1e-7).all() for _,d in df.groupby('Scénario')))
    fail=gvf_profile(sec,'avant',Q,'cote',99.6);check('échec aval : amont non imputé',fail['Cote eau (m)'].isna().all())
    try:gvf_compare(dict(data,aligned=False),p,settings);ok=False
    except ValueError:ok=True
    check('référentiel non confirmé refusé',ok)
    check('signature change avec cote aval',gvf_signature(data,p,settings)!=gvf_signature(data,p,('cote',101.8,101.8,.1,.3)));check('signature change avec Q',gvf_signature(data,p,settings)!=gvf_signature(data,dict(p,Q=21.),settings))
    check('export Excel lisible',len(pd.ExcelFile(io.BytesIO(gvf_export(data,p,settings,(df,delta)))).sheet_names)==4)
    return pd.DataFrame(rows)


def v121_tests():
    from dataclasses import make_dataclass, fields
    rows=[]
    def check(name,v):rows.append({'Test':'V12.0.1 '+name,'Réussi':bool(v)})
    OldProfile=make_dataclass('ReachProfile',[(f.name,f.type) for f in fields(ReachProfile)],frozen=True)
    a,b=default_profile(),default_profile(True)
    old=lambda s:OldProfile(**asdict(s))
    olda,oldb=old(a),old(b)
    check('ancien type distinct',not isinstance(olda,ReachProfile))
    check('conversion sans perte',current_reach_profile(olda)==a)
    sec=demo_troncon();data=dict(sections=[dict(i,avant=old(i['avant']),apres=old(i['apres'])) for i in sec],source='Fictif',reference='Commun',aligned=True)
    p=dict(nom='Test',Q=20.,d50=20.,tc=.045,avant=olda,apres=oldb)
    state=dict(project6=p,troncon11=data,variants9={'Variante':oldb},editor7=dict(signature=(olda,oldb),base=olda,draft=oldb,steps=[(olda,'Intervention')],serial=1),cal9=('key',(1.,oldb)))
    check('validation directe de sections anciennes',validate_troncon(data['sections'])==sec)
    restore_session_profiles(state)
    check('projet et variantes préservés',state['project6']['avant']==a and state['variants9']['Variante']==b)
    check('brouillon et historique préservés',state['editor7']['signature']==(a,b) and state['editor7']['steps']==[(a,'Intervention')])
    check('calage conservé',state['cal9'][1][1]==b)
    check('tronçon préservé',state['troncon11']['sections']==sec)
    restore_session_profiles(state)
    check('conversion répétable',state['troncon11']['sections']==sec)
    try:current_reach_profile({'x':[0,1]});ok=False
    except ValueError:ok=True
    check('type invalide refusé',ok)
    df,_=gvf_compare(state['troncon11'],state['project6'],('cote',101.7,101.7,.1,.3))
    check('lignes d’eau après restauration de session',len(df)==10 and df['État'].eq('OK').all())
    return pd.DataFrame(rows)


# --- V13 : diagnostic hydromorphologique longitudinal, géométrie fixe ---
HM_LIMITS = ('Indicateurs hydrauliques exploratoires à fond fixe. Shields utilise la contrainte moyenne du lit mineur, '
             'incluant la résistance de forme : ni débit solide, ni érosion, ni dépôt prédit. Les vitesses par panneau '
             'sont des moyennes issues de la répartition de débitance de Manning, non des vitesses locales mesurées. '
             'Les plages profondeur/vitesse sont choisies par l’utilisateur, sans courbe de préférence biologique. '
             'Les résultats ne constituent pas une évaluation de l’état écologique.')
HM_GRAINS=['D16 (mm)','D50 (mm)','D84 (mm)']
HM_METRICS=['Contrainte mineure (Pa)','Puissance totale (W/m)','Puissance spécifique (W/m²)',
            'Diamètre critique indicatif (mm)','Shields D50 / seuil','Largeur / profondeur moyenne',
            'CV vitesse panneaux','Surface dans les plages (%)','Débit majeur (%)']


def hm_grains(sections,d50):
    return pd.DataFrame([{'Section':i['section'],'Scénario':name, 'D16 (mm)':max(.01,d50/4),
                          'D50 (mm)':d50,'D84 (mm)':min(2000.,d50*2.5)}
                         for i in sections for name in COLORS])


def hm_validate_grains(sections,frame):
    cols=['Section','Scénario']+HM_GRAINS
    if not set(cols)<=set(frame.columns):raise ValueError('Colonnes granulométriques manquantes.')
    d=frame[cols].copy();d[HM_GRAINS]=d[HM_GRAINS].apply(pd.to_numeric,errors='raise')
    expected={(i['section'],name) for i in sections for name in COLORS}
    if len(d)!=len(expected) or set(map(tuple,d[['Section','Scénario']].to_numpy()))!=expected:
        raise ValueError('Une granulométrie est nécessaire pour chaque section et scénario.')
    a=d[HM_GRAINS].to_numpy(float)
    if not np.isfinite(a).all() or (a<.01).any() or (a>2000).any() or (np.diff(a,axis=1)<0).any():
        raise ValueError('Respecter 0,01 ≤ D16 ≤ D50 ≤ D84 ≤ 2000 mm.')
    return d.sort_values(['Section','Scénario']).reset_index(drop=True)


def hm_settings(settings):
    rho_s,tc,dmin,dmax,vmin,vmax=map(float,settings)
    if not np.isfinite([rho_s,tc,dmin,dmax,vmin,vmax]).all() or not (RHO<rho_s<=5000 and .001<=tc<=.5 and 0<=dmin<dmax<=100 and 0<=vmin<vmax<=100):
        raise ValueError('Densité, seuil ou plages hydrauliques invalides.')
    return rho_s,tc,dmin,dmax,vmin,vmax


def hm_depth_area(s,h,indices,dmin,dmax):
    """Area of water-column strips whose *total local depth* lies in [dmin,dmax]."""
    x=np.asarray(s.x); z=np.asarray(s.z); total=0.; active=active_segments(s,h)
    for i in indices:
        if not active[i]:continue
        a,b=h-z[i],h-z[i+1];dx=x[i+1]-x[i]
        if abs(b-a)<1e-14:
            if a>0 and dmin<=a<=dmax:total+=dx*a
        else:
            low=max(min(a,b),dmin,0.); high=min(max(a,b),dmax)
            if high>low:total+=dx*(high**2-low**2)/(2*abs(b-a))
    return float(total)


def hm_section(s,h,Q,grains,settings):
    rho_s,tc,dmin,dmax,vmin,vmax=hm_settings(settings)
    grains=np.asarray(grains,float)
    if grains.shape!=(3,) or not np.isfinite(grains).all() or (grains<.01).any() or (grains>2000).any() or (np.diff(grains)<0).any():raise ValueError('Granulométrie invalide.')
    r=gvf_state(s,h,Q); groups=panel_parts(s,h); idx=panel_indices(s)
    am=sum(a for a,_,_,_ in groups[1]);pm=sum(per for _,per,_,_ in groups[1]);tm=sum(w for _,_,w,_ in groups[1]);
    if min(am,pm,tm)<=0:raise ValueError('Lit mineur actif insuffisant.')
    tau=RHO*G*(am/pm)*r['sf']; omega=RHO*G*Q*r['sf']; critical=tau/((rho_s-RHO)*G*tc)*1000
    rows=[]; suitability=0.; major=0.; variance=0.; vmean=r['V']
    for zone,group,indices in zip(('Rive gauche','Lit mineur','Rive droite'),groups,idx):
        for (a,per,w,n),(i,j,_) in zip(group,indices):
            if min(a,per,w)<=0:continue
            k=a*(a/per)**(2/3)/n;q=Q*k/r['K'];v=q/a
            eligible=hm_depth_area(s,h,range(i,j),dmin,dmax) if vmin<=v<=vmax else 0.
            suitability+=eligible;variance+=a*(v-vmean)**2
            if zone!='Lit mineur':major+=q
            rows.append({'Zone':zone,'x début (m)':s.x[i],'x fin (m)':s.x[j],'Manning n':n,'Section active (m²)':a,'Largeur active (m)':w,'Profondeur moyenne (m)':a/w,'Débit (m³/s)':q,'Vitesse moyenne (m/s)':v,'Surface dans les plages (m²)':eligible})
    m={'Cote eau (m)':h,'Pente de frottement (m/m)':r['sf'],'Contrainte mineure (Pa)':tau,'Puissance totale (W/m)':omega,'Puissance spécifique (W/m²)':omega/r['T'],'Diamètre critique indicatif (mm)':critical,'Largeur / profondeur moyenne':r['T']**2/r['A'],'CV vitesse panneaux':np.sqrt(variance/r['A'])/vmean,'Surface dans les plages (%)':100*min(suitability,r['A'])/r['A'],'Débit majeur (%)':100*major/Q,'Section active (m²)':r['A'],'Largeur active (m)':r['T'],'Vitesse moyenne (m/s)':vmean,'Profondeur moyenne (m)':r['A']/r['T'],'Seuil Shields':tc,'Densité grains (kg/m³)':rho_s}
    for label,d in zip(('D16','D50','D84'),grains):
        m[label+' (mm)']=float(d);m['Shields '+label+' / seuil']=critical/d
    return m,rows


def hm_diagnostic(data,p,grains,settings,gvrows=None):
    sections=validate_troncon(data['sections']);grains=hm_validate_grains(sections,grains);settings=hm_settings(settings)
    g=grains.set_index(['Section','Scénario']); stages=None if gvrows is None else gvrows.set_index(['Section','Scénario']);rows=[];panels=[]
    for item in sections:
        for k,name in [('avant','Avant'),('apres','Après')]:
            s=item[k];ident=(item['section'],name); base={'Section':ident[0],'PK (m)':item['pk_m'],'Scénario':name,'Origine hydraulique':'Normale locale' if stages is None else 'Pas standards V12'}
            row={**base,'État':'OK',**{m:np.nan for m in HM_METRICS+['Shields D16 / seuil','Shields D84 / seuil']}}
            try:
                if stages is None:h=reach_result(s,p['Q'],p['d50'],p['tc'])['Cote eau (m)']
                else:
                    rr=stages.loc[ident]
                    if rr['État']!='OK':raise ValueError('Ligne d’eau non résolue : '+str(rr['État']))
                    h=float(rr['Cote eau (m)'])
                m,parts=hm_section(s,h,p['Q'],g.loc[ident,HM_GRAINS].to_numpy(float),settings);row.update(m);panels.extend({**base,**v} for v in parts)
            except (ValueError,KeyError) as exc:row['État']=str(exc)
            rows.append(row)
    return pd.DataFrame(rows),pd.DataFrame(panels)


def hm_paired(rows):
    a=rows[rows['Scénario']=='Avant'].set_index('Section');b=rows[rows['Scénario']=='Après'].set_index('Section');ok=(a['État']=='OK')&(b['État']=='OK');out=pd.DataFrame({'PK (m)':a['PK (m)'],'Comparables':ok})
    for m in HM_METRICS:out[m+' · après − avant']=(b[m]-a[m]).where(ok)
    return out.reset_index()


def hm_signature(data,p,grains,settings,gv=None):
    frame=hm_validate_grains(validate_troncon(data['sections']),grains)
    return hashlib.sha256(json.dumps([troncon_signature(data,p),frame.to_dict('records'),list(hm_settings(settings)),gv],sort_keys=True,allow_nan=False).encode()).hexdigest()


def hm_current(data,p,state):
    saved=state.get('hm13result')
    if not saved or not data:return None
    try:
        signature,grains,settings,gv,result=saved
        if gv is not None:
            v=state.get('gvf12result')
            if not v or v[0]!=gv or gvf_signature(data,p,v[1])!=gv:return None
        return saved if signature==hm_signature(data,p,grains,settings,gv) else None
    except (ValueError,KeyError,TypeError):return None


def hm_excel(rows,panels,grains,settings):
    buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine='openpyxl') as w:
        rows.to_excel(w,sheet_name='Sections',index=False);panels.to_excel(w,sheet_name='Panneaux',index=False);hm_paired(rows).to_excel(w,sheet_name='Ecarts apparies',index=False);grains.to_excel(w,sheet_name='Granulometrie',index=False)
        pd.DataFrame({'Paramètre':['Densité grains kg/m³','Seuil Shields','Profondeur min m','Profondeur max m','Vitesse min m/s','Vitesse max m/s','Limites'],'Valeur':[*settings,HM_LIMITS]}).to_excel(w,sheet_name='Hypotheses',index=False)
    return buf.getvalue()


def hm_figure(rows,metrics):
    fig=make_subplots(rows=len(metrics),cols=1,shared_xaxes=True,subplot_titles=metrics,vertical_spacing=.10 if len(metrics)>1 else .05)
    for j,m in enumerate(metrics):
        for name,color in COLORS.items():
            d=rows[rows['Scénario']==name].sort_values('PK (m)');fig.add_scatter(x=d['PK (m)'],y=d[m],mode='lines+markers',name=name,legendgroup=name,showlegend=j==0,line=dict(color=color),connectgaps=False,row=j+1,col=1)
        if m.startswith('Shields '):fig.add_hline(y=1,line_dash='dot',row=j+1,col=1)
    fig.update_xaxes(title_text='PK (m)',row=len(metrics),col=1);fig.update_layout(height=250*len(metrics)+80,margin=dict(t=55,b=45),legend=dict(orientation='h',y=1.09));return fig


def hm_page(st,p,rev):
    st.header('Hydromorphologie · diagnostic longitudinal')
    st.caption('V13 — Mobilité potentielle des sédiments, puissance hydraulique et diversité des conditions d’écoulement.')
    state=st.session_state
    if 'troncon11' not in state:state.troncon11=dict(sections=demo_troncon(),source='Tronçon fictif de démonstration',reference='Repère fictif commun (m)',aligned=True)
    data=state.troncon11
    try:sections=validate_troncon(data['sections'])
    except (ValueError,KeyError,TypeError) as exc:st.error(str(exc));return
    st.caption('Source : '+data.get('source','Non renseignée')+f' · Q = {p["Q"]:g} m³/s · {len(sections)} sections')
    if st.button('Configurer les sections du tronçon',key='hm13open'):state.hr_page='Tronçon V11';st.rerun()
    saved_gv=state.get('gvf12result');gv_ok=bool(saved_gv and saved_gv[0]==gvf_signature(data,p,saved_gv[1]))
    gid=reach_geometry_id(data);cfg=state.get('hm14config');cfg=cfg if cfg and cfg[0]==gid else None
    hs=cfg[2] if cfg else (2650.,float(p['tc']),.2,1.5,.2,1.);widgetrev=str(rev)+gid[:12]
    mode=st.radio('Origine hydraulique',['Hauteurs normales locales','Lignes d’eau V12 calculées'],index=int(bool(cfg and cfg[3]=='gvf')),horizontal=True,key='hm13mode'+widgetrev)
    gv=mode=='Lignes d’eau V12 calculées'
    if gv and not gv_ok:
        st.info('Calculer d’abord les lignes d’eau pour le tronçon et le débit actuels.')
        if st.button('Ouvrir Lignes d’eau',key='hm13gv'):state.hr_page='Lignes eau V12';st.rerun()
        state.pop('hm13result',None)
    gvid=saved_gv[0] if gv and gv_ok else None
    if gv and gv_ok:st.caption('Pente de frottement issue des lignes d’eau enregistrées ; condition aval : '+str(saved_gv[1]))
    elif not gv:st.caption('Écoulement uniforme par section ; pente de frottement égale à la pente locale renseignée.')
    with st.expander('Granulométrie par section et scénario',expanded=True):
        st.caption('Valeurs de départ hypothétiques : D16 = D50/4, D84 = 2,5 × D50 (bornées). Remplacer par des mesures. Une ligne par section et scénario.')
        gkey=hashlib.sha256(json.dumps([[i['section'] for i in sections],p['d50']],allow_nan=False).encode()).hexdigest()[:12]
        initial=hm_grains(sections,p['d50'])
        # A previous validated edit can be reused after navigation, but not for a different list of sections or D50.
        previous=state.get('hm13grainsettings')
        if previous and previous[0]==gkey:initial=previous[1]
        if cfg is not None:initial=cfg[1]
        # Base stable pendant les reruns du data_editor, y compris si une cellule change.
        basetoken='hm14base'+widgetrev+gkey
        if basetoken not in state:state[basetoken]=initial.copy()
        initial=state[basetoken]
        grains=st.data_editor(initial,disabled=['Section','Scénario'],hide_index=True,num_rows='fixed',width='stretch',key='hm13grains'+gkey+widgetrev,column_config={m:st.column_config.NumberColumn(m,min_value=.01,max_value=2000.,format='%.2f') for m in HM_GRAINS})
    with st.expander('Hypothèses sédimentaires et plages hydrauliques',expanded=True):
        c1,c2=st.columns(2);rho=c1.number_input('Masse volumique des grains (kg/m³)',1000.0001,5000.,hs[0],step=50.,key='hm13rho'+widgetrev);tc=c2.number_input('Seuil de Shields du module',.001,.5,hs[1],step=.005,format='%.3f',key='hm13tc'+widgetrev)
        c1,c2=st.columns(2);dmin=c1.number_input('Profondeur minimale (m)',0.,100.,hs[2],step=.1,key='hm13dmin'+widgetrev);dmax=c2.number_input('Profondeur maximale (m)',0.000001,100.,hs[3],step=.1,key='hm13dmax'+widgetrev);vmin=c1.number_input('Vitesse minimale (m/s)',0.,100.,hs[4],step=.1,key='hm13vmin'+widgetrev);vmax=c2.number_input('Vitesse maximale (m/s)',0.000001,100.,hs[5],step=.1,key='hm13vmax'+widgetrev)
        st.caption('Plages purement illustratives, à adapter à la question étudiée. La fraction est une aire de section hydraulique, pas une surface d’habitat sur le tronçon.')
    settings=(rho,tc,dmin,dmax,vmin,vmax)
    try:grains=hm_validate_grains(sections,grains);signature=hm_signature(data,p,grains,settings,gvid)
    except ValueError as exc:state.pop('hm13result',None);st.warning(str(exc));return
    state['hm14config']=(gid,grains,hm_settings(settings),'gvf' if gv else 'normal')
    if state.get('hm13result') and state['hm13result'][0]!=signature:state.pop('hm13result',None)
    if gv and not gv_ok:return
    if st.button('Calculer le diagnostic hydromorphologique',type='primary',key='hm13run'):
        state.pop('hm13result',None)
        try:
            with st.spinner('Calcul des indicateurs par section et panneau…'):
                result=hm_diagnostic(data,p,grains,settings,saved_gv[2][0] if gv else None);state.hm13result=(signature,grains,settings,gvid,result);state.hm13grainsettings=(gkey,grains)
        except ValueError as exc:st.error(str(exc))
    saved=hm_current(data,p,state)
    if not saved or saved[0]!=signature:st.info('Lancer le calcul pour les paramètres actuels.');return
    rows,panels=saved[4];paired=hm_paired(rows);ok=rows['État'].eq('OK');c1,c2,c3=st.columns(3);c1.metric('Sections-scénarios résolues',f'{ok.sum()}/{len(rows)}');c2.metric('Sections appariées',f'{paired.Comparables.sum()}/{len(paired)}');c3.metric('Débit commun',f'{p["Q"]:g} m³/s')
    if not ok.all():st.warning('Calcul partiel : aucune interpolation à travers les sections non résolues.')
    t1,t2,t3=st.tabs(['Sédiments et puissance','Diversité hydraulique','Données et exports'])
    with t1:
        st.plotly_chart(hm_figure(rows,['Contrainte mineure (Pa)','Shields D50 / seuil','Puissance spécifique (W/m²)']),width='stretch',key='hm13sed')
        st.plotly_chart(hm_figure(rows,['Diamètre critique indicatif (mm)','Puissance totale (W/m)']),width='stretch',key='hm13power')
        with st.expander('Comparer les trois diamètres granulométriques'):
            st.plotly_chart(hm_figure(rows,['Shields D16 / seuil','Shields D50 / seuil','Shields D84 / seuil']),width='stretch',key='hm13fractions')
        st.caption('Rapport supérieur ou égal à 1 : seuil choisi atteint pour le diamètre considéré, pas preuve de mobilité réelle. Le diamètre critique n’est pas une taille réellement transportée.')
    with t2:
        st.plotly_chart(hm_figure(rows,['Largeur / profondeur moyenne','CV vitesse panneaux','Surface dans les plages (%)']),width='stretch',key='hm13hab')
        st.caption('CV pondéré par les aires des panneaux actifs. Un CV plus élevé traduit une plus grande dispersion des vitesses moyennes représentées, sans signification écologique automatique.')
        name=st.selectbox('Section à examiner',[i['section'] for i in sections],key='hm13section');d=panels[panels['Section']==name] if len(panels) else panels
        if len(d):
            fig=go.Figure()
            for label,color in COLORS.items():
                dd=d[d['Scénario']==label]
                for j,(_,r) in enumerate(dd.iterrows()):fig.add_scatter(x=[r['x début (m)'],r['x fin (m)']],y=[r['Vitesse moyenne (m/s)']]*2,mode='lines',line=dict(color=color,width=5),name=label,legendgroup=label,showlegend=j==0)
            fig.update_layout(height=320,xaxis_title='Distance transversale (m)',yaxis_title='Vitesse moyenne du panneau (m/s)');st.plotly_chart(fig,width='stretch',key='hm13panels');st.caption('Les traits couvrent l’emprise géométrique des panneaux actifs, y compris les portions émergées ; ils ne sont pas un champ de vitesse transversal.')
            st.dataframe(d.round(3),hide_index=True,width='stretch')
        else:st.info('Aucun panneau résolu pour cette section.')
    with t3:
        st.dataframe(rows.round(4),hide_index=True,width='stretch');st.subheader('Écarts appariés (après − avant)');st.dataframe(paired.round(4),hide_index=True,width='stretch')
        st.download_button('Exporter le diagnostic CSV',rows.to_csv(index=False,sep=';'),'hydromorphologie.csv','text/csv',key='hm13csv');st.download_button('Exporter les panneaux CSV',panels.to_csv(index=False,sep=';'),'panneaux.csv','text/csv',key='hm13panelscsv');st.download_button('Exporter le classeur Excel',hm_excel(rows,panels,grains,settings),'hydromorphologie.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='hm13xlsx')
    st.warning(HM_LIMITS)
    with st.expander('Méthodes et références'):
        st.latex(r'S_f=(Q/K)^2,\quad \tau_m=\rho g R_m S_f,\quad D_c=\frac{\tau_m}{(\rho_s-\rho)g\theta_c}')
        st.latex(r'\Omega=\rho gQS_f,\quad \omega=\Omega/T,\quad Q_i=QK_i/K')
        st.write('La profondeur totale de chaque colonne est interpolée linéairement entre points ; on intègre uniquement les colonnes dans la plage de profondeur et les panneaux dont la vitesse moyenne appartient à la plage choisie. Les lignes sur les graphiques relient des résultats discrets, sans résolution intermédiaire.')
        st.markdown('[USGS – indicateurs de stabilité des chenaux](https://pubs.usgs.gov/publication/sir20235145/full) · [USACE – contrainte et mobilité](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/latest/stable-channel-design-functions/stable-channel-design/tractive-force-method)')


def v13_tests():
    rows=[]
    def check(n,v):rows.append({'Test':'V13 '+n,'Réussi':bool(v)})
    sec=demo_troncon();data=dict(sections=sec,source='Fictif',reference='Commun',aligned=True);p=dict(nom='Test',Q=20.,d50=20.,tc=.045,avant=default_profile(),apres=default_profile(True));settings=(2650.,.045,0.,100.,0.,100.);gr=hm_grains(sec,20.);s=sec[0]['avant'];h=normal_stage(s,20.);m,parts=hm_section(s,h,20.,[5,20,50],settings);r=reach_result(s,20.,20.,.045)
    check('contrainte uniforme identique',np.isclose(m['Contrainte mineure (Pa)'],r['Contrainte mineure (Pa)']));check('puissance uniforme identique',np.isclose(m['Puissance spécifique (W/m²)'],r['Puissance spécifique (W/m²)']));check('bilan débit des panneaux',np.isclose(sum(v['Débit (m³/s)'] for v in parts),20));check('bilan aire panneaux',np.isclose(sum(v['Section active (m²)'] for v in parts),m['Section active (m²)']));check('toutes plages actives',np.isclose(m['Surface dans les plages (%)'],100));check('Shields équivalent',np.isclose(m['Shields D50 / seuil'],r['Shields / seuil']));check('ordre mobilité granulométrique',m['Shields D16 / seuil']>m['Shields D50 / seuil']>m['Shields D84 / seuil']);check('diamètre critique',np.isclose(m['Diamètre critique indicatif (mm)']/20,m['Shields D50 / seuil']));m2,_=hm_section(s,h,20.,[5,20,50],(2650,.045,0,100,90,100));check('plage vitesse exclue',m2['Surface dans les plages (%)']==0)
    tri=make_profile([-3,-1,0,1,3],[3,1,0,1,3],-1,1,.03,.06,.06,.001,'Test');check('intégrale de profondeur triangle',np.isclose(hm_depth_area(tri,1,range(4),.5,1),.75));check('intégrale triangle totale',np.isclose(hm_depth_area(tri,1,range(4),0,1),1.))
    result=hm_diagnostic(data,p,gr,settings);check('diagnostic local complet',len(result[0])==10 and result[0]['État'].eq('OK').all());check('appariement',hm_paired(result[0]).Comparables.sum()==5);gvsettings=('cote',101.7,101.7,.1,.3);gv=gvf_compare(data,p,gvsettings);gvr=hm_diagnostic(data,p,gr,settings,gv[0]);check('diagnostic GVF complet',gvr[0]['État'].eq('OK').all());check('pente frottement GVF',np.allclose(gvr[0].set_index(['Section','Scénario'])['Pente de frottement (m/m)'].sort_index(),gv[0].set_index(['Section','Scénario'])['Pente de frottement (m/m)'].sort_index()));bad=gv[0].copy();bad.loc[0,'État']='Test échec';rr=hm_diagnostic(data,p,gr,settings,bad)[0];check('section échouée sans valeur',pd.isna(rr.loc[0,'Contrainte mineure (Pa)']) and hm_paired(rr).Comparables.sum()==4)
    invalid=gr.copy();invalid.loc[0,'D16 (mm)']=100
    try:hm_validate_grains(sec,invalid);valid=False
    except ValueError:valid=True
    check('granulométrie non ordonnée refusée',valid);sig=hm_signature(data,p,gr,settings);state={'hm13result':(sig,gr,settings,None,result)};check('résultat compatible',hm_current(data,p,state) is not None);check('débit modifié invalide',hm_current(data,dict(p,Q=21.),state) is None);check('export Excel',zipfile.is_zipfile(io.BytesIO(hm_excel(*result,gr,settings))))
    return pd.DataFrame(rows)


# --- V14 : traçabilité, restitution longitudinale et contrôle qualité ---
def reach_geometry_id(data):
    return hashlib.sha256(json.dumps(troncon_pack(data),sort_keys=True,allow_nan=False).encode()).hexdigest()


def gvf14_settings(values):
    mode,ha,hb,cc,ce=values
    cc,ce=float(cc),float(ce)
    if mode not in ('normal','cote') or not (0<=cc<=1 and 0<=ce<=1):raise ValueError('Conditions aval invalides.')
    if mode=='normal':
        if ha is not None or hb is not None:raise ValueError('Cote incompatible avec la condition normale.')
    else:
        ha,hb=float(ha),float(hb)
        if not np.isfinite([ha,hb]).all():raise ValueError('Cotes aval non finies.')
    return mode,ha,hb,cc,ce


def pack14_settings(state):
    tr=state.get('troncon11'); out={}
    if not tr:return out
    gid=reach_geometry_id(tr)
    gv=state.get('gvf14config'); hm=state.get('hm14config')
    # Récupération des résultats V13 encore compatibles lors de la première mise à jour.
    if gv and gv[0]==gid:out['lignes_eau']=list(gvf14_settings(gv[1]))
    if hm and hm[0]==gid:
        gr=hm_validate_grains(validate_troncon(tr['sections']),hm[1]);settings=hm_settings(hm[2]);mode=hm[3]
        if mode not in ('normal','gvf'):raise ValueError('Origine hydraulique invalide.')
        out['hydromorphologie']={'granulometrie':gr.to_dict('records'),'hypotheses':list(settings),'mode':mode}
    return out


def unpack14_settings(data,state):
    if not data:return
    tr=state.get('troncon11')
    if not tr:raise ValueError('Réglages longitudinaux sans tronçon.')
    gid=reach_geometry_id(tr)
    if 'lignes_eau' in data:state['gvf14config']=(gid,gvf14_settings(data['lignes_eau']))
    if 'hydromorphologie' in data:
        h=data['hydromorphologie'];gr=hm_validate_grains(validate_troncon(tr['sections']),pd.DataFrame(h['granulometrie']));settings=hm_settings(h['hypotheses']);mode=h['mode']
        if mode not in ('normal','gvf'):raise ValueError('Origine hydraulique invalide.')
        state['hm14config']=(gid,gr,settings,mode)


def quality14(p,state):
    rows=[]
    def add(item,status,detail):rows.append({'Contrôle':item,'État':status,'Détail':detail})
    for name,k in [('Avant','avant'),('Après','apres')]:
        s=p[k];add('Profil transversal '+name,'À documenter',str(s.source))
        try:reach_result(s,p['Q'],p['d50'],p['tc']);add('Calcul local '+name,'OK','Solution obtenue pour le débit courant ; pas de validation terrain.')
        except ValueError as exc:add('Calcul local '+name,'À vérifier',str(exc))
    meta=state.get('metadata10',{})
    for k in ['Cours d’eau / tronçon','Origine et date des levés','Référentiel vertical','Hypothèses et remarques']:
        add(k,'Renseigné' if str(meta.get(k,'')).strip() else 'À documenter',str(meta.get(k,'')).strip() or 'Information absente.')
    tr=state.get('troncon11')
    if tr:
        try:
            sec=validate_troncon(tr['sections']);add('Tronçon','OK',f'{len(sec)} sections ; {sec[-1]["pk_m"]-sec[0]["pk_m"]:g} m ; {tr.get("source","")}')
            add('Repères communs','Renseigné' if tr.get('aligned') and str(tr.get('reference','')).strip() else 'À vérifier',str(tr.get('reference','')) or 'Non renseigné')
            for k,name in [('avant','Avant'),('apres','Après')]:
                pk=np.array([i['pk_m'] for i in sec]);z=np.array([min(i[k].z) for i in sec]);sl=-np.diff(z)/np.diff(pk)
                n=int((sl<=0).sum());add('Pente du fond '+name,'À vérifier' if n else 'Information',f'{n}/{len(sl)} intervalles à fond horizontal ou remontant ; min/max {sl.min():.5g}/{sl.max():.5g} m/m. Ne pas confondre pente entre fonds et pente locale de calcul.')
            gv=state.get('gvf12result');valid=bool(gv and gv[0]==gvf_signature(tr,p,gv[1]));hm=hm_current(tr,p,state)
            for label,valid,result in [('Lignes d’eau',valid,gv[2][0] if valid else None),('Hydromorphologie',bool(hm),hm[4][0] if hm else None)]:
                if valid:
                    n=int(result['État'].eq('OK').sum());add(label,'OK' if n==len(result) else 'À vérifier',f'{n}/{len(result)} sections-scénarios résolues.')
                else:add(label,'À calculer','Aucun résultat compatible avec le projet courant.')
        except (ValueError,TypeError,KeyError) as exc:add('Tronçon','À vérifier',str(exc))
    else:add('Tronçon','Non renseigné','Module facultatif pour une étude à section unique.')
    if tr and state.get('gis15') is not None:
        try:
            table=gis_table(state['gis15'],tr['sections']);add('Cartographie SIG','À documenter',f'{len(table)} positions ; écart maximal à l’axe {table.ecart_axe_m.max():.2f} m ; origine déclarée : '+str(state['gis15'].get('source','')))
        except (ValueError,TypeError,KeyError) as exc:add('Cartographie SIG','À vérifier',str(exc))
    raw=state.get('rawhyd10')
    if raw is not None:
        d,source,start,end=raw;expected=(pd.Timestamp(end)-pd.Timestamp(start)).days+1;observed=int(d.date.nunique());add('Chronique hydrologique','OK' if observed==expected else 'À vérifier',f'{observed}/{expected} jours observés ; {source}.')
    else:add('Chronique hydrologique','Non renseigné','Aucune chronique chargée.')
    add('Validation indépendante','À documenter','Les tests numériques et les mesures de démonstration ne constituent pas une validation terrain.')
    return pd.DataFrame(rows)


def report_long14(pdf,p,state):
    from matplotlib.figure import Figure
    import textwrap
    def heading(title,subtitle):
        f=Figure(figsize=(8.27,11.69));f.text(.09,.95,title,fontsize=17,weight='bold',color='#123c43');f.text(.09,.91,subtitle,fontsize=9);return f
    def note(f,y,msg):f.text(.09,y,'\n'.join(textwrap.wrap(str(msg),102)),fontsize=8.5,va='top',linespacing=1.5)
    def graph(f,rect,rows,metric,threshold=None):
        ax=f.add_axes(rect)
        for name,c in COLORS.items():
            d=rows[rows['Scénario']==name].sort_values('PK (m)');ax.plot(d['PK (m)'],d[metric],'-o',ms=3,color=c,label=name)
        if threshold is not None:ax.axhline(threshold,ls=':',color='#666666',lw=1)
        ax.set(xlabel='PK (m)',ylabel=metric);ax.tick_params(labelsize=8);ax.yaxis.label.set_size(8);ax.xaxis.label.set_size(8);ax.grid(alpha=.22);ax.legend(fontsize=8)
    f=heading('Traçabilité et contrôle qualité','Hypothèses et provenance — contrôle automatique, non certification');quality=quality14(p,state)
    y=.865
    for item,status,detail in quality.itertuples(index=False,name=None):
        lines=textwrap.wrap(str(detail),100) or ['—'];height=.036+.015*len(lines)
        if y-height<.09:pdf.savefig(f);f=heading('Traçabilité et contrôle qualité (suite)','Contrôles du projet');y=.865
        # Limiter la longueur d'une fiche ; le CSV conserve le texte entier.
        lines=lines[:14];f.text(.09,y,f'{item}  |  {status}',fontsize=9.5,weight='bold',color='#123c43');y-=.020
        f.text(.09,y,'\n'.join(lines),fontsize=8,va='top',linespacing=1.35);y-=.014*len(lines)+.022
    pdf.savefig(f)
    tr=state.get('troncon11')
    if not tr:return
    saved=state.get('tr11result');gv=state.get('gvf12result');hm=hm_current(tr,p,state)
    if saved and saved[0]==troncon_signature(tr,p):
        rows,areas,intervals=saved[1];f=heading('Tronçon | Diagnostic local',f'Q = {p["Q"]:g} m³/s · Cotes normales indépendantes');graph(f,[.14,.55,.72,.28],rows,'Vitesse moyenne (m/s)');graph(f,[.14,.18,.72,.28],rows,'Contrainte mineure (Pa)');note(f,.105,'Calculs indépendants à chaque section. Les segments reliant les points sont des guides visuels.');pdf.savefig(f)
        f=heading('Tronçon | Terrassements','Méthode des aires moyennes — estimations géométriques');valid=intervals['État'].eq('OK');c=intervals.loc[valid,'Déblai (m³)'].sum();r=intervals.loc[valid,'Remblai (m³)'].sum();note(f,.85,f'{valid.sum()}/{len(intervals)} intervalles estimés. '+(f'Déblai sur intervalles valides : {c:.2f} m³ ; remblai : {r:.2f} m³.' if valid.any() else 'Aucun volume estimé.'))
        ax=f.add_axes([.13,.30,.75,.41]);x=np.arange(len(intervals));ax.bar(x-.18,intervals['Déblai (m³)'],.36,label='Déblai');ax.bar(x+.18,intervals['Remblai (m³)'],.36,label='Remblai');ax.set_xticks(x,intervals.Intervalle,rotation=70,fontsize=6);ax.set_ylabel('Volume (m³)');ax.legend();note(f,.10,'Intervalles non estimés exclus des totaux. Pas de foisonnement ni de cubature d’exécution.');pdf.savefig(f)
    if gv and gv[0]==gvf_signature(tr,p,gv[1]):
        rows=gv[2][0];n=int(rows['État'].eq('OK').sum());f=heading('Tronçon | Lignes d’eau',f'{n}/{len(rows)} sections-scénarios résolues · Q = {p["Q"]:g} m³/s');note(f,.87,'Condition aval : '+str(gv[1]));graph(f,[.14,.52,.72,.28],rows,'Cote eau (m)');graph(f,[.14,.18,.72,.24],rows,'Pente de frottement (m/m)');note(f,.11,GVF_LIMITS);pdf.savefig(f)
    if hm:
        rows,panels=hm[4];settings=hm[2];n=int(rows['État'].eq('OK').sum());f=heading('Hydromorphologie | Mobilité',f'{n}/{len(rows)} sections-scénarios résolues · '+('Pas standards' if hm[3] else 'Hauteurs normales'));note(f,.87,f'Densité = {settings[0]:g} kg/m³ ; seuil de Shields = {settings[1]:g}. Granulométrie par section : voir classeur et JSON.');graph(f,[.14,.52,.72,.27],rows,'Shields D50 / seuil',1);graph(f,[.14,.18,.72,.24],rows,'Puissance spécifique (W/m²)');note(f,.11,'Seuil indicatif, aucune prédiction de transport solide.');pdf.savefig(f)
        f=heading('Hydromorphologie | Diversité hydraulique','Plages choisies, sans validation biologique');note(f,.87,f'Profondeur : {settings[2]:g}–{settings[3]:g} m ; vitesse : {settings[4]:g}–{settings[5]:g} m/s.');graph(f,[.14,.52,.72,.27],rows,'Surface dans les plages (%)');graph(f,[.14,.18,.72,.24],rows,'CV vitesse panneaux');note(f,.11,HM_LIMITS);pdf.savefig(f)


def quality_page14(st,p):
    st.header('Contrôle qualité du projet')
    st.caption('V14 — Préparer, vérifier et documenter une étude. Un contrôle OK n’est pas une validation scientifique indépendante.')
    state=st.session_state;df=quality14(p,state);c=st.columns(3);c[0].metric('Contrôles',len(df));c[1].metric('À vérifier',int(df['État'].eq('À vérifier').sum()));c[2].metric('À documenter',int(df['État'].eq('À documenter').sum()));st.dataframe(df,hide_index=True,width='stretch');st.download_button('Exporter les contrôles CSV',df.to_csv(index=False,sep=';'),'controle_qualite.csv','text/csv')
    st.subheader('Protocole conseillé pour une étude de terrain')
    st.markdown('1. Délimiter le tronçon, relever des profils perpendiculaires au chenal et mesurer le fond immergé.\n2. Renseigner un référentiel vertical commun, les PK, les limites du lit mineur et la provenance des levés.\n3. Estimer les rugosités, mesurer les débits et les niveaux d’eau concomitants, et documenter la condition aval.\n4. Caler sur une partie des mesures puis contrôler sur des observations indépendantes. Vérifier la sensibilité à l’espacement des sections et aux paramètres.\n5. Mesurer la granulométrie et documenter le seuil de mobilité. Définir les scénarios, comparer et exporter avec les hypothèses.')
    st.info('Pour une décision de travaux, compléter par une expertise hydraulique, écologique et réglementaire adaptée au site.')


def v14_tests():
    rows=[]
    def check(n,v):rows.append({'Test':'V14 '+n,'Réussi':bool(v)})
    p=dict(nom='Test',Q=20.,d50=20.,tc=.045,avant=default_profile(),apres=default_profile(True));tr=dict(sections=demo_troncon(),source='Fictif',reference='Commun',aligned=True);gid=reach_geometry_id(tr);gr=hm_grains(tr['sections'],20.);gs=('cote',101.7,101.7,.1,.3);hs=(2650.,.045,.2,1.5,.2,1.);state={'troncon11':tr,'gvf14config':(gid,gs),'hm14config':(gid,gr,hs,'gvf')}
    pp,ss=read_workspace(workspace_bytes(p,state));check('JSON conditions aval',ss['gvf14config'][1]==gs);check('JSON hypothèses HM',ss['hm14config'][2:]==(hs,'gvf'));check('JSON grains',ss['hm14config'][1].equals(hm_validate_grains(tr['sections'],gr)));check('JSON pas de résultats obsolètes','gvf12result' not in ss and 'hm13result' not in ss)
    check('changement géométrie invalide réglages',pack14_settings(dict(state,troncon11=dict(tr,reference='Autre')))=={});check('ancien JSON compatible',read_workspace(project_bytes(p))[0]['Q']==20.)
    try:gvf14_settings(('cote',float('nan'),101.7,.1,.3));bad=False
    except ValueError:bad=True
    check('cote non finie refusée',bad);check('contrôle validation non certifiée',quality14(p,state).loc[lambda d:d['Contrôle']=='Validation indépendante','État'].iloc[0]=='À documenter')
    return pd.DataFrame(rows)


# --- V15 : cartographie et géoréférencement ---
GIS_LIMITS = ('Les coordonnées sont horizontales (WGS84, longitude/latitude). Le chaînage est estimé par projection locale sur un axe orienté amont → aval. '
              'Les distances ne remplacent pas un levé géodésique. Les traits de sections sont construits perpendiculairement à l’axe, sauf azimut saisi ; '
              'ils ne sont pas des levés réels. Aucun fond cartographique ne fournit la bathymétrie. La carte ne représente pas une emprise inondable.')
GIS_COLUMNS = ['section','lon','lat','x_ref_m','azimut_deg']


def gis_axis(points):
    a=np.asarray(points,dtype=float)
    if a.ndim!=2 or a.shape[1]!=2 or not 2<=len(a)<=5000 or not np.isfinite(a).all():raise ValueError('Axe : 2 à 5000 couples longitude, latitude finis.')
    if (abs(a[:,0])>180).any() or (abs(a[:,1])>85).any() or np.ptp(a[:,0])>180:raise ValueError('Coordonnées hors domaine cartographique (pas de passage de l’antiméridien).')
    return a


def gis_projection(points):
    from pyproj import CRS,Transformer
    a=gis_axis(points); lon,lat=a.mean(axis=0)
    local=CRS.from_proj4(f'+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs')
    forward=Transformer.from_crs('EPSG:4326',local,always_xy=True); back=Transformer.from_crs(local,'EPSG:4326',always_xy=True)
    x,y=forward.transform(a[:,0],a[:,1]); xy=np.column_stack([x,y]); d=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if not np.isfinite(xy).all() or np.any(d<.01):raise ValueError('Points de l’axe confondus ou invalides (distance minimale 1 cm).')
    if d.sum()>100000:raise ValueError('Tronçon cartographique limité à 100 km.')
    return xy,d,forward,back


def gis_import_axis(raw,kind,crs='EPSG:4326'):
    if len(raw)>2_000_000:raise ValueError('Axe : 2 Mo maximum.')
    if kind=='csv':
        frame=pd.read_csv(io.BytesIO(raw),sep=None,engine='python'); cols=['lon','lat'] if crs=='EPSG:4326' else ['X','Y']; a=frame[cols].to_numpy(float)
        if crs!='EPSG:4326':
            from pyproj import Transformer
            a=np.column_stack(Transformer.from_crs(crs,'EPSG:4326',always_xy=True).transform(a[:,0],a[:,1]))
    elif kind=='kml':
        import xml.etree.ElementTree as ET
        if b'<!DOCTYPE' in raw.upper() or b'<!ENTITY' in raw.upper() or b'\x00' in raw:raise ValueError('KML : XML UTF-8 simple uniquement, sans DTD ni entités externes.')
        root=ET.fromstring(raw); lines=root.findall('.//{*}LineString/{*}coordinates')
        if len(lines)!=1:raise ValueError('KML : un seul LineString attendu.')
        a=[[float(x) for x in token.split(',')[:2]] for token in lines[0].text.split()]
    else:
        obj=json.loads(raw); typ=obj.get('type')
        if 'crs' in obj:raise ValueError('GeoJSON : exporter en WGS84 (RFC 7946), sans CRS personnalisé.')
        if typ=='FeatureCollection':
            if len(obj['features'])!=1:raise ValueError('GeoJSON : une seule entité LineString attendue.')
            obj=obj['features'][0]
        if obj.get('type')=='Feature':obj=obj['geometry']
        if obj.get('type')!='LineString':raise ValueError('GeoJSON : une seule LineString attendue.')
        a=[p[:2] for p in obj['coordinates']]
    a=gis_axis(a);gis_projection(a);return a.tolist()


def gis_snap(points,lon,lat):
    xy,d,fwd,back=gis_projection(points); q=np.asarray(fwd.transform(float(lon),float(lat)))
    if not np.isfinite(q).all():raise ValueError('Position invalide.')
    v=np.diff(xy,axis=0); t=np.clip(np.sum((q-xy[:-1])*v,axis=1)/(d*d),0,1); foot=xy[:-1]+t[:,None]*v
    dist=np.linalg.norm(foot-q,axis=1); i=int(np.argmin(dist)); pk=float(d[:i].sum()+t[i]*d[i]); az=float(np.degrees(np.arctan2(v[i,0],v[i,1]))+90)%360
    return pk,float(dist[i]),az,tuple(map(float,back.transform(*foot[i])))


def gis_validate(data,sections):
    a=gis_axis(data['axis']);gis_projection(a); f=pd.DataFrame(data['positions'],columns=GIS_COLUMNS)
    names=[s['section'] for s in validate_troncon(sections)]
    if len(f)!=len(names) or f.section.astype(str).duplicated().any() or set(f.section.astype(str))!=set(names):raise ValueError('Une position unique par section du tronçon courant est requise.')
    f['section']=f.section.astype(str)
    for c in GIS_COLUMNS[1:]:f[c]=pd.to_numeric(f[c],errors='raise')
    if not np.isfinite(f[GIS_COLUMNS[1:]].to_numpy()).all() or (abs(f.lon)>180).any() or (abs(f.lat)>85).any() or ((f.azimut_deg<0)|(f.azimut_deg>=360)).any():raise ValueError('Coordonnées, repères ou azimuts invalides (0 ≤ azimut < 360).')
    f=f.set_index('section').loc[names].reset_index(); out=dict(axis=a.tolist(),positions=f.to_dict('records'),source=str(data.get('source',''))[:200],fictif=bool(data.get('fictif',False)))
    return out


def gis_table(data,sections):
    data=gis_validate(data,sections); rows=[]
    for r in data['positions']:
        pk,dist,az,foot=gis_snap(data['axis'],r['lon'],r['lat']); rows.append(dict(**r,pk_calc_m=pk,ecart_axe_m=dist,azimut_auto_deg=az,lon_proj=foot[0],lat_proj=foot[1]))
    return pd.DataFrame(rows)


def gis_initial_positions(axis,sections):
    xy,d,_,back=gis_projection(axis); cum=np.r_[0,np.cumsum(d)]; sec=validate_troncon(sections); pks=np.array([i['pk_m'] for i in sec]); target=(pks-pks[0])/(pks[-1]-pks[0])*cum[-1]; rows=[]
    for s,k in zip(sec,target):
        j=min(len(d)-1,int(np.searchsorted(cum,k,side='right')-1)); v=xy[j+1]-xy[j]; pt=xy[j]+(k-cum[j])/d[j]*v; lon,lat=back.transform(*pt); az=(np.degrees(np.arctan2(v[0],v[1]))+90)%360
        rows.append(dict(section=s['section'],lon=float(lon),lat=float(lat),x_ref_m=float((s['avant'].left+s['avant'].right)/2),azimut_deg=float(az)))
    return rows


def gis_metrics(axis):
    xy,d,_,_=gis_projection(axis); length=float(d.sum()); direct=float(np.linalg.norm(xy[-1]-xy[0]));return length,direct,(length/direct if direct>=.01 else None)


def gis_apply_pk(data,sections,tolerance=10.):
    f=gis_table(data,sections); pk=f.pk_calc_m.to_numpy();tol=float(tolerance)
    if not np.isfinite(tol) or tol<0 or (f.ecart_axe_m>tol).any():raise ValueError('Section trop éloignée de l’axe : vérifier les positions et la tolérance.')
    if np.any(np.diff(pk)<=.01):raise ValueError('Chaînages projetés non strictement croissants : vérifier ordre amont → aval et intersections.')
    return validate_troncon([dict(s,pk_m=float(k)) for s,k in zip(validate_troncon(sections),pk)])


def gis_lines(data,sections):
    from pyproj import Geod
    geod=Geod(ellps='WGS84'); data=gis_validate(data,sections); sec={s['section']:s for s in sections}; out=[]
    for r in data['positions']:
        s=sec[r['section']]; left=min(s['avant'].x[0],s['apres'].x[0]);right=max(s['avant'].x[-1],s['apres'].x[-1]); ends=[]
        for x in (left,right):
            dx=x-r['x_ref_m']; lon,lat,_=geod.fwd(r['lon'],r['lat'],(r['azimut_deg']+(180 if dx<0 else 0))%360,abs(dx));ends.append([float(lon),float(lat)])
        out.append((r,ends))
    return out


def gis_geojson(data,sections):
    data=gis_validate(data,sections); rows=gis_table(data,sections).set_index('section'); f=[dict(type='Feature',geometry=dict(type='LineString',coordinates=data['axis']),properties=dict(type='axe',source=data['source'],fictif=data['fictif']))]
    for r,ends in gis_lines(data,sections):
        v=rows.loc[r['section']]; props=dict(type='section',section=r['section'],pk_calc_m=float(v.pk_calc_m),ecart_axe_m=float(v.ecart_axe_m),x_ref_m=r['x_ref_m'],azimut_deg=r['azimut_deg'],fictif=data['fictif']); f.append(dict(type='Feature',geometry=dict(type='LineString',coordinates=ends),properties=props));f.append(dict(type='Feature',geometry=dict(type='Point',coordinates=[r['lon'],r['lat']]),properties=dict(props,type='position')))
    return json.dumps(dict(type='FeatureCollection',features=f),ensure_ascii=False,allow_nan=False).encode()


def gis_results(data,p,state):
    tr=state['troncon11']; data=gis_validate(data,tr['sections']); pos={r['section']:r for r in data['positions']}; features=[]
    saved=state.get('tr11result'); gv=state.get('gvf12result'); hm=hm_current(tr,p,state)
    frames=[]
    if saved and saved[0]==troncon_signature(tr,p):frames.append(('normale_locale',saved[1][0]))
    if gv and gv[0]==gvf_signature(tr,p,gv[1]):frames.append(('ligne_eau',gv[2][0]))
    if hm:frames.append(('hydromorphologie',hm[4][0]))
    for module,frame in frames:
        for row in json.loads(frame.to_json(orient='records')):
            r=pos[row['Section']]; props=dict(row,module=module,debit_m3s=p['Q'],axe_fictif=data['fictif'],source_axe=data['source'],version=VERSION)
            features.append(dict(type='Feature',geometry=dict(type='Point',coordinates=[r['lon'],r['lat']]),properties=props))
    return json.dumps(dict(type='FeatureCollection',features=features),ensure_ascii=False,allow_nan=False).encode(),len(features)


def gis_map(data,sections,style='OpenStreetMap',stations=None):
    axis=np.asarray(data['axis']); length,_,_=gis_metrics(axis); fig=go.Figure(go.Scattermap(lon=axis[:,0],lat=axis[:,1],mode='lines+markers',name='Axe amont → aval',line=dict(color='#167f85',width=4),marker=dict(size=5)))
    for i,(r,ends) in enumerate(gis_lines(data,sections)):
        fig.add_trace(go.Scattermap(lon=[e[0] for e in ends],lat=[e[1] for e in ends],mode='lines',line=dict(color='#c46a36',width=3),name='Sections',legendgroup='sections',showlegend=i==0,hovertext=r['section'],hoverinfo='text'))
    rows=gis_table(data,sections); fig.add_trace(go.Scattermap(lon=rows.lon,lat=rows.lat,mode='markers+text',text=rows.section,textposition='top right',name='Position des sections',marker=dict(color='#b25324',size=10),customdata=rows[['pk_calc_m','ecart_axe_m']],hovertemplate='%{text}<br>PK %{customdata[0]:.1f} m<br>Écart axe %{customdata[1]:.1f} m<extra></extra>'))
    if stations is not None and not stations.empty:fig.add_trace(go.Scattermap(lon=stations.lon,lat=stations.lat,text=stations.Station,customdata=stations.Code,mode='markers',marker=dict(size=9,color='#4464a6'),name='Stations Hub’Eau',hovertemplate='%{text}<br>%{customdata}<extra></extra>'))
    m=dict(style='open-street-map',center=dict(lon=float(axis[:,0].mean()),lat=float(axis[:,1].mean())),zoom=float(np.clip(15-np.log2(max(length,400)/400),5,17)))
    if style=='Orthophotos IGN':
        m['style']='white-bg'; m['layers']=[dict(sourcetype='raster',source=['https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS&STYLE=normal&TILEMATRIXSET=PM&FORMAT=image/jpeg&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}'],sourceattribution='© IGN – Géoplateforme',below='traces')]
    elif style=='Sans fond':m['style']='white-bg'
    fig.update_layout(map=m,height=560,margin=dict(t=10,b=10,l=0,r=0),legend=dict(orientation='h',y=1.03));return fig


def gis_page(st,p,rev):
    st.header('Cartographie SIG · géoréférencement');st.caption(GIS_LIMITS)
    state=st.session_state
    if 'troncon11' not in state:st.info('Créer ou importer d’abord un tronçon dans « Tronçon fluvial ».');return
    sections=validate_troncon(state['troncon11']['sections']); data=state.get('gis15');
    with st.expander('1 · Définir l’axe du cours d’eau',expanded=data is None):
        st.caption('Ordre amont → aval. GeoJSON et KML : une LineString WGS84. CSV : colonnes lon,lat en degrés ou X,Y en Lambert-93 (m).')
        st.download_button('Modèle CSV fictif', 'lon,lat\n-1.4000,43.3600\n-1.3990,43.3602\n-1.3980,43.3598\n-1.3970,43.3601\n','axe_exemple_fictif.csv','text/csv')
        src=st.radio('Source axe',['Saisie manuelle','Fichier SIG'],horizontal=True,key='gis15src'); candidate=None
        if src=='Fichier SIG':
            file=st.file_uploader('Axe GeoJSON, KML ou CSV',type=['geojson','json','kml','csv'],key='gis15file');crs=st.selectbox('Référentiel du CSV',['EPSG:4326','EPSG:2154'],key='gis15crs')
            if file:
                try:candidate=gis_import_axis(file.getvalue(),file.name.lower().rsplit('.',1)[-1],crs)
                except Exception as e:st.error('Import refusé : '+str(e))
        else:
            base=data['axis'] if data else [[-1.4,43.36],[-1.399,43.3602],[-1.398,43.3598],[-1.397,43.3601]]
            edit=st.data_editor(pd.DataFrame(base,columns=['lon','lat']),num_rows='dynamic',hide_index=True,key='gis15axis'+str(rev));candidate=edit[['lon','lat']].to_numpy().tolist()
        origin=st.text_input('Origine / date de l’axe',value=data['source'] if data else 'Exemple fictif, non levé',key='gis15origin'+str(rev),max_chars=200);fictif=st.checkbox('Axe de démonstration ou hypothétique',value=True if data is None else data['fictif'],key='gis15fiction'+str(rev))
        if st.button('Enregistrer l’axe et proposer les positions',disabled=candidate is None,key='gis15saveaxis'):
            try:
                a=gis_axis(candidate).tolist();state.gis15=gis_validate(dict(axis=a,positions=gis_initial_positions(a,sections),source=origin,fictif=fictif),sections);state.rev6+=1;st.rerun()
            except Exception as e:st.error(str(e))
    if data is None:return
    try:data=gis_validate(data,sections)
    except (ValueError,TypeError,KeyError) as e:st.warning('Géoréférencement à reprendre : '+str(e)+' Réenregistrer l’axe pour proposer des positions adaptées.');return
    st.caption('Source : '+data['source']+' · '+('Axe fictif / hypothétique' if data['fictif'] else 'Origine déclarée, non vérifiée')+' · Les positions proposées ne constituent pas des levés.')
    length,direct,sinu=gis_metrics(data['axis']); c=st.columns(3);c[0].metric('Longueur de l’axe',f'{length:.1f} m');c[1].metric('Distance directe',f'{direct:.1f} m');c[2].metric('Sinuosité',f'{sinu:.3f}' if sinu is not None else 'Non définie')
    with st.expander('2 · Positionner les sections',expanded=True):
        st.caption('Les positions proposées sont interpolées selon les PK existants : les remplacer par les positions relevées. x_ref est la coordonnée transversale correspondant au point lon/lat ; azimut de x croissant (rive gauche → droite), en degrés depuis le nord.')
        st.download_button('Modèle CSV des positions',pd.DataFrame(data['positions']).to_csv(index=False),'positions_sections.csv','text/csv'); f=st.file_uploader('Importer positions CSV',type='csv',key='gis15positions'+str(rev)); base=pd.DataFrame(data['positions'])
        if f:
            try:
                if f.size>100000:raise ValueError('100 ko maximum.')
                base=pd.DataFrame(gis_validate(dict(data,positions=pd.read_csv(f,sep=None,engine='python').to_dict('records')),sections)['positions'])
            except Exception as e:st.error('Positions refusées : '+str(e));return
        frame=st.data_editor(base[GIS_COLUMNS],hide_index=True,disabled=['section'],key='gis15edit'+str(rev))
        if st.button('Enregistrer les positions',key='gis15savepos'):
            try:state.gis15=gis_validate(dict(data,positions=frame.to_dict('records')),sections);state.rev6+=1;st.rerun()
            except Exception as e:st.error(str(e))
    tab=gis_table(data,sections);st.dataframe(tab[['section','pk_calc_m','ecart_axe_m','azimut_auto_deg']].round(3),hide_index=True,width='stretch')
    style=st.selectbox('Fond de carte',['OpenStreetMap','Orthophotos IGN','Sans fond'],key='gis15style'); stations=None
    with st.expander('Stations hydrométriques Hub’Eau'):
        dept=st.text_input('Département',value='64',key='gis15dept').strip().upper()
        if st.button('Charger les stations',key='gis15station'):
            try:
                with st.spinner('Interrogation de Hub’Eau…'):state.gis15stations=(dept,fetch_stations(dept))
            except Exception as e:st.error(str(e))
        saved=state.get('gis15stations')
        if saved and saved[0]==dept and not saved[1].empty:
            stations=saved[1]; code=st.selectbox('Station',stations.Code.tolist(),format_func=lambda x:stations.loc[stations.Code==x,'Station'].iloc[0]+' — '+x,key='gis15stationcode')
            if st.button('Utiliser dans Hydrologie',key='gis15use'):state.stationcode9=code;st.success('Code transmis au module Hydrologie.')
    st.plotly_chart(gis_map(data,sections,style,stations),width='stretch',key='gis15map');st.caption('Fonds externes soumis à disponibilité ; choisir « Sans fond » si nécessaire. Les positions et traits ne représentent pas une zone inondable.')
    st.subheader('3 · Transférer les chaînages vers le modèle')
    tol=st.number_input('Distance maximale de projection sur l’axe (m)',0.,1000.,10.,key='gis15tol');confirm=st.checkbox('Je confirme les positions, l’ordre amont → aval et souhaite remplacer les PK du tronçon',key='gis15confirm'+str(rev))
    if st.button('Appliquer les chaînages calculés',disabled=not confirm,type='primary',key='gis15apply'):
        try:
            checked=gis_apply_pk(data,sections,tol); changed=commit_troncon_edit(state,checked)
            if changed:state.pop('hm13result',None);st.rerun()
            else:st.info('Chaînages déjà identiques.')
        except Exception as e:st.error(str(e))
    st.caption('Cette opération invalide les résultats longitudinaux et nécessite de reconfirmer les repères du tronçon. Les altitudes et les pentes locales ne sont pas modifiées.')
    st.subheader('4 · Exporter vers QGIS');st.download_button('GeoJSON WGS84 (axe, sections, positions)',gis_geojson(data,sections),'hydrorestore_sig.geojson','application/geo+json');st.download_button('Table des positions et PK CSV',tab.to_csv(index=False),'hydrorestore_positions.csv','text/csv')
    payload,count=gis_results(data,p,state)
    if count:st.download_button('Résultats compatibles géoréférencés (GeoJSON)',payload,'hydrorestore_resultats_sig.geojson','application/geo+json')
    else:st.caption('Calculer le diagnostic du tronçon, les lignes d’eau ou l’hydromorphologie pour exporter les résultats géoréférencés.')


def v15_tests():
    rows=[]
    def check(n,v):rows.append({'Test':'V15 '+n,'Réussi':bool(v)})
    def rejects(fn):
        try:fn();return False
        except (ValueError,TypeError,KeyError):return True
    axis=[[-1.4,43.36],[-1.398,43.36],[-1.396,43.36]];sec=demo_troncon();length,direct,sinu=gis_metrics(axis);d=gis_validate(dict(axis=axis,positions=gis_initial_positions(axis,sec),source='Fictif',fictif=True),sec);tab=gis_table(d,sec)
    check('longueur positive',320<length<330);check('sinuosité quasi rectiligne',abs(sinu-1)<1e-5);check('projection début',abs(tab.pk_calc_m.iloc[0])<.001);check('projection fin',abs(tab.pk_calc_m.iloc[-1]-length)<.001);check('distance axe nulle',tab.ecart_axe_m.max()<.001);check('PK strictement croissants',np.all(np.diff(tab.pk_calc_m)>0));check('application PK',abs(gis_apply_pk(d,sec)[-1]['pk_m']-length)<.001);check('ordre inverse refusé',rejects(lambda:gis_apply_pk(dict(d,axis=axis[::-1]),sec)));check('axe doublon refusé',rejects(lambda:gis_projection([axis[0],axis[0]])));check('position manquante refusée',rejects(lambda:gis_validate(dict(d,positions=d['positions'][:-1]),sec)));check('GeoJSON export',len(json.loads(gis_geojson(d,sec))['features'])==11);check('GeoJSON import',gis_import_axis(json.dumps(dict(type='LineString',coordinates=axis)).encode(),'geojson')==axis);check('KML import',gis_import_axis(b'<kml xmlns="http://www.opengis.net/kml/2.2"><LineString><coordinates>-1.4,43.36 -1.398,43.36 -1.396,43.36</coordinates></LineString></kml>','kml')==axis);check('CSV import',gis_import_axis(b'lon,lat\n-1.4,43.36\n-1.398,43.36\n-1.396,43.36\n','csv')==axis)
    from pyproj import Transformer
    X,Y=Transformer.from_crs(4326,2154,always_xy=True).transform(*np.asarray(axis).T); check('Lambert-93',np.allclose(gis_import_axis(pd.DataFrame(dict(X=X,Y=Y)).to_csv(index=False).encode(),'csv','EPSG:2154'),axis));check('carte IGN valide',len(gis_map(d,sec,'Orthophotos IGN').layout.map.layers)==1)
    p=dict(nom='Test',Q=20.,d50=20.,tc=.045,avant=default_profile(),apres=default_profile(True));tr=dict(sections=sec,source='Fictif',reference='Commun',aligned=True);_,s=read_workspace(workspace_bytes(p,{'troncon11':tr,'gis15':d}));check('JSON SIG',s['gis15']==d)
    stt={'troncon11':tr,'gis15':d,'tr11result':(troncon_signature(tr,p),troncon_diagnostic(sec,20.,20.,.045,True))};payload,count=gis_results(d,p,stt);check('résultats SIG compatibles',count==10 and len(json.loads(payload)['features'])==10);check('résultats SIG obsolètes exclus',gis_results(d,dict(p,Q=21.),stt)[1]==0)
    check('écart cote masqué sans confirmation',pd.isna(compare(p['avant'],p['apres'],20.,20.,.045).loc['Cote eau (m)','Écart']));check('écart cote autorisé après confirmation',np.isfinite(compare(p['avant'],p['apres'],20.,20.,.045,True).loc['Cote eau (m)','Écart']))
    return pd.DataFrame(rows)


def workspace():
    import streamlit as st
    st.set_page_config(page_title='HydroRestore | Restauration fluviale',page_icon='🌊',layout='wide')
    st.markdown('''<style>
    .block-container{padding-top:2rem;padding-bottom:2rem;max-width:1260px}
    [data-testid="stSidebar"]{border-right:1px solid rgba(120,150,150,.25)}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.35rem}
    [data-testid="stSidebar"] button{justify-content:flex-start;text-align:left;border-radius:8px;min-height:36px;font-weight:500;}
    [data-testid="stSidebar"] button[kind="primary"], [data-testid="stSidebar"] [data-testid="stBaseButton-primary"]{background:#176e72;color:#fff;border:1px solid #176e72}
    [data-testid="stSidebar"] button[kind="tertiary"]:hover,[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"]:hover{background:rgba(23,110,114,.10);color:#168084}
    [data-testid="stMetric"]{border:1px solid rgba(120,150,150,.30);border-radius:10px;padding:12px 16px;min-height:96px;}
    [data-testid="stMetricValue"]{font-size:1.55rem;font-weight:650}
    .hrhero{display:flex;align-items:center;gap:14px;background:#123c43;color:white;border-radius:12px;padding:12px 20px;margin-bottom:6px;min-height:78px}
    .hrhero svg{flex:0 0 42px}.hrhero .hrbrand{font-size:1.5rem;font-weight:720;line-height:1.2;color:white}
    .hrhero .hrsub{font-size:.83rem;color:#c1e3df;line-height:1.45;margin-top:3px}
    .hrhero .hrversion{margin-left:auto;font-size:.74rem;white-space:nowrap;color:#c1e3df;border:1px solid #497278;border-radius:6px;padding:4px 8px}
    .hrsection{font-size:1.55rem;font-weight:680;line-height:1.25;margin:0 0 4px;}
    /* Les titres occupent leur propre hauteur : pas de marges qui débordent sur les widgets. */
    [data-testid="stSidebar"] .hrnavtitle{
        display:block;box-sizing:border-box;font-size:.76rem;font-weight:750;
        letter-spacing:.075em;text-transform:uppercase;color:inherit;opacity:1;
        line-height:1.45;margin:0;padding:8px 0 10px;overflow-wrap:normal;
    }
    [data-testid="stSidebar"] .hrnavtitle.hrnavdivider{
        border-top:1px solid rgba(120,150,150,.36);padding-top:18px;padding-bottom:12px;
    }
    div[data-testid="stDownloadButton"] button[kind="primary"],div[data-testid="stDownloadButton"] [data-testid="stBaseButton-primary"]{background:#176e72;border-color:#176e72;color:white;}
    @media(max-width:600px){.hrhero{padding:10px;gap:8px}.hrhero .hrbrand{font-size:1.2rem}.hrhero .hrsub{font-size:.72rem}.hrhero .hrversion{display:none}}
    </style>''',unsafe_allow_html=True)
    st.markdown('<div class="hrhero"><svg width="42" height="42" viewBox="0 0 50 50" aria-hidden="true"><path d="M4 13 Q24 0 34 14 T14 30 T45 44" fill="none" stroke="#77d7cb" stroke-width="6" stroke-linecap="round"/><path d="M7 22 L12 31 M38 12 L44 4 M31 35 L25 44" stroke="#aed5a5" stroke-width="3" stroke-linecap="round"/></svg><div><div class="hrbrand">HydroRestore</div><div class="hrsub">Hydraulique · Hydromorphologie · Restauration fluviale</div></div><span class="hrversion">V15.0</span></div>',unsafe_allow_html=True)
    nav=[('Accueil','Accueil','home'),('Projet et topographie','Projet & topographie','folder_open'),('Éditeur de restauration','Éditeur de restauration','edit'),('Diagnostic hydraulique','Hydraulique','water'),('Tronçon V11','Tronçon fluvial','route'),('Cartographie V15','Cartographie SIG','map'),('Lignes eau V12','Lignes d’eau','show_chart'),('Hydromorphologie V13','Hydromorphologie','landscape'),('Hydrologie','Hydrologie','monitoring'),('Sédiments et sensibilité','Sédiments & sensibilité','layers'),('Mesures de terrain','Mesures de terrain','straighten'),('Science V9','Analyse scientifique','science'),('Exports et sauvegarde','Rapports & sauvegarde','download'),('Contrôle qualité V14','Contrôle qualité','fact_check'),('Documentation','Documentation','menu_book'),('Mode historique V5.2','Mode historique V5.2','history')]
    if 'hr_page' not in st.session_state: st.session_state.hr_page='Accueil'
    def go_to(target): st.session_state.hr_page=target
    page=st.session_state.hr_page
    if page!='Hydromorphologie V13':
        for k in list(st.session_state.keys()):
            if k.startswith('hm14base'):st.session_state.pop(k,None)
    st.sidebar.markdown('<div class="hrnavtitle">Espace de travail</div>',unsafe_allow_html=True)
    for i,(target,label,icon) in enumerate(nav):
        if target=='Exports et sauvegarde': st.sidebar.markdown('<div class="hrnavtitle hrnavdivider">Restitution</div>',unsafe_allow_html=True)
        st.sidebar.button(label,key='hrnav'+str(i),icon=':material/'+icon+':',width='stretch',type='primary' if target==page else 'tertiary',on_click=go_to,args=(target,))
    if page=='Mode historique V5.2':
        st.caption('Version historique conservée ; les réglages de ce mode restent indépendants du projet courant.')
        application(); return
    if 'project6' not in st.session_state:
        st.session_state.project6={'nom':'Démonstration – restauration fluviale','Q':20.,'d50':20.,'tc':.045,'avant':default_profile(),'apres':default_profile(True)}
        st.session_state.rev6=0
    try:
        restore_session_profiles(st.session_state)
    except ValueError as exc:
        st.error('Impossible de restaurer les profils conservés : '+str(exc))
        st.info('Ouvrir une nouvelle session ou réimporter une sauvegarde JSON si disponible. Les données existantes ne sont pas effacées automatiquement.')
        return
    global_sidebar(st)
    p=st.session_state.project6; a,b=p['avant'],p['apres']; Q,d50,tc=p['Q'],p['d50'],p['tc']; rev=st.session_state.rev6
    if page=='Accueil':
        st.markdown('<div class="hrsection">Tableau de bord</div>',unsafe_allow_html=True)
        st.caption(f"Comparaison des scénarios de restauration · {p['nom']} · Q = {Q:g} m³/s · D50 = {d50:g} mm")
        df=None
        try:
            df=compare(a,b,Q,d50,tc)
        except ValueError as e:
            st.warning('Comparaison non disponible : '+str(e))
        h=float(df.loc['Cote eau (m)','Après']) if df is not None else None
        st.plotly_chart(dashboard_fig(a,b,h),width='stretch',key='dashboard61',config={'displaylogo':False,'responsive':True})
        if df is not None:
            cols=st.columns(2)
            for col,k,label,unit in [(cols[0],'Vitesse moyenne (m/s)','Vitesse moyenne','m/s'),(cols[1],'Section active (m²)','Section active','m²')]:
                before=float(df.loc[k,'Avant']); after=float(df.loc[k,'Après']); var=float(df.loc[k,'Variation (%)'])
                delta=f'{var:+.1f} % par rapport à avant' if np.isfinite(var) else 'Variation non définie'
                col.metric(label,f'{after:.2f} {unit}',delta=delta,delta_color='off',help=f'Avant : {before:.2f} {unit}. Valeur calculée pour le projet courant.')
            st.caption('Valeurs calculées à partir des profils et du débit du projet courant. Eau représentée pour le scénario après restauration.')
            st.download_button('Exporter le diagnostic PDF',data=report_pdf(p,df),file_name='diagnostic_hydrorestore.pdf',mime='application/pdf',type='primary',icon=':material/download:',width='stretch',key='dashboardpdf61')
        c1,c2=st.columns(2)
        c1.button('Configurer mon projet',width='stretch',icon=':material/settings:',on_click=go_to,args=('Projet et topographie',),key='dashboardproject61')
        c2.button('Modifier la restauration',width='stretch',icon=':material/edit:',on_click=go_to,args=('Éditeur de restauration',),key='dashboardedit61')
        with st.expander('À propos du projet et limites scientifiques'):
            st.write('Projet universitaire – Master 2 Sciences de l’eau. Consultez la documentation pour les sources et hypothèses.')
            st.write(LIMITS);st.write(GVF_LIMITS)
            st.caption('Ne pas charger de données confidentielles sur cette application publique.')
    elif page=='Projet et topographie':
        st.header('Configurer le projet')
        st.caption('Le nom du projet, Q, D50 et le seuil de Shields sont modifiables dans la barre latérale, rubrique Paramètres du projet.')
        for col,k,after in zip(st.columns(2),['avant','apres'],[False,True]):
            with col:
                st.subheader('Après restauration' if after else 'Avant restauration'); s=p[k]
                st.plotly_chart(reach_fig(s),width='stretch',key='current'+k);st.caption(s.source)
                mode=st.selectbox('Source',['Profil actuel','Synthétique simple','Irrégulier fictif','Importer CSV'],key='source6'+k)
                candidate=s
                if mode=='Synthétique simple':candidate=default_profile(after)
                elif mode=='Irrégulier fictif':candidate=default_profile(after,True)
                elif mode=='Importer CSV':
                    import_guide(st,'topo','six'+k)
                    f=st.file_uploader('Profil x,z',type='csv',key='file6'+k)
                    if not f: continue
                    try:
                        frame=pd.read_csv(f,sep=None,engine='python');x=frame.x.to_numpy(float);z=frame.z.to_numpy(float)
                        if len(x)<3 or len(x)>2000 or not np.isfinite(x).all() or not np.isfinite(z).all() or not (np.diff(x)>0).all():raise ValueError('Coordonnées invalides ou plus de 2000 points.')
                        candidate=replace(s,x=tuple(x),z=tuple(z),left=float(np.quantile(x,.35)),right=float(np.quantile(x,.65)),source=f.name[:100]+' (import non authentifié)')
                    except Exception as e:st.error(str(e));continue
                import hashlib
                sig=hashlib.sha256(np.asarray([candidate.x,candidate.z]).tobytes()).hexdigest()[:10]
                with st.form('profile6'+k+sig+str(rev)):
                    l=st.number_input('Limite gauche (m)',value=float(candidate.left));r=st.number_input('Limite droite (m)',value=float(candidate.right))
                    n=st.number_input('Manning lit mineur',.01,.30,float(candidate.n),step=.005,format='%.3f');nl=st.number_input('Manning rive gauche',.01,.30,float(candidate.nf),step=.005,format='%.3f');nr=st.number_input('Manning rive droite',.01,.30,float(candidate.nright),step=.005,format='%.3f'); I=st.number_input('Pente (m/m)',.00001,.1,float(candidate.I),step=.0001,format='%.5f');con=st.checkbox('Exclure les dépressions isolées du chenal',value=candidate.connected)
                    if st.form_submit_button('Appliquer le profil'):
                        try:p[k]=make_profile(candidate.x,candidate.z,l,r,n,nl,nr,I,candidate.source,con);st.session_state.rev6+=1;st.rerun()
                        except ValueError as e:st.error(str(e))
    elif page=='Éditeur de restauration':
        editor7(st,p,rev)
    elif page=='Diagnostic hydraulique':
        st.header('Diagnostic comparatif')
        refkey='localdatum15'+hashlib.sha256(json.dumps([asdict(a),asdict(b)],sort_keys=True).encode()).hexdigest()[:16]
        datum=st.checkbox('Je confirme un même référentiel vertical pour ces deux profils',key=refkey)
        if not datum:st.caption('Écart de cote absolue masqué sans confirmation ; les profondeurs restent comparables.')
        try:
            d=compare(a,b,Q,d50,tc,aligned=datum); r=[reach_result(s,Q,d50,tc) for s in (a,b)]
            cols=st.columns(4)
            for col,k in zip(cols,['Hauteur max (m)','Vitesse moyenne (m/s)','Section active (m²)','Contrainte mineure (Pa)']):
                col.metric(k,f'{d.loc[k,"Après"]:.2f}',f'{d.loc[k,"Variation (%)"]:+.1f} %' if np.isfinite(d.loc[k,'Variation (%)']) else None,delta_color='off')
            st.caption('Valeurs après intervention et variation par rapport à l’état initial ; aucune couleur ne signifie un bénéfice écologique.')
            for col,s,res,name in zip(st.columns(2),[a,b],r,['Avant','Après']):
                with col:
                    st.subheader(name); fig=reach_fig(s,res['Cote eau (m)']);fig.update_xaxes(range=[min(a.x[0],b.x[0]),max(a.x[-1],b.x[-1])]);fig.update_yaxes(range=[min(min(a.z),min(b.z)),max(max(a.z),max(b.z))]); st.plotly_chart(fig,width='stretch',key='diag'+name)
            st.dataframe(d.round(3),width='stretch');st.caption('Échelles communes. Une cote est comparable uniquement si le référentiel vertical est commun. Dans les exports généraux, l’écart de cote absolue est masqué par précaution. Puissance spécifique = ρgQI / largeur active.')
        except ValueError as e:st.warning(str(e))
        if st.checkbox('Visualiser la relation cote / débit et les transitions',value=False):
            fig=go.Figure()
            for sec,name in [(a,'Avant'),(b,'Après')]:
                exact,segments=stage_brackets(sec);xx=[];yy=[]
                for l,r,ql,qr in segments:xx.extend([ql,qr,None]);yy.extend([l,r,None])
                fig.add_scatter(x=xx,y=yy,name=name,mode='lines',line=dict(color=COLORS[name]))
            fig.update_layout(xaxis_title='Q (m³/s)',yaxis_title='Cote (m)',height=370);st.plotly_chart(fig,width='stretch');st.caption('Courbe théorique en régime uniforme, branches tracées séparément aux transitions. Plusieurs solutions détectées : calcul refusé.')
        if st.checkbox('Calculer les courbes multi-débits',value=False):
            fig=make_subplots(rows=2,cols=2,subplot_titles=['Profondeur maximale','Vitesse moyenne','Contrainte mineure','Part du lit majeur']);metrics=['Hauteur max (m)','Vitesse moyenne (m/s)','Contrainte mineure (Pa)','Débit majeur total (%)']
            for s,name in [(a,'Avant'),(b,'Après')]:
                rows=[]
                for q in np.linspace(.01,min(10000,reach_flow(s,topo_levels(s)[1])*.999),100):
                    try:rows.append({'Q':q,**reach_result(s,q,d50,tc)})
                    except ValueError:rows.append({'Q':q})
                frame=pd.DataFrame(rows)
                for i,k in enumerate(metrics):
                    if k in frame:fig.add_scatter(x=frame.Q,y=frame[k],name=name,legendgroup=name,showlegend=i==0,line=dict(color=COLORS[name]),row=i//2+1,col=i%2+1)
            fig.update_layout(height=650);fig.update_xaxes(title_text='Débit (m³/s)');st.plotly_chart(fig,width='stretch')
    elif page=='Tronçon V11':
        troncon_page(st,p,rev)
    elif page=='Cartographie V15':
        gis_page(st,p,rev)
    elif page=='Hydromorphologie V13':
        hm_page(st,p,rev)
    elif page=='Lignes eau V12':
        gvf_page(st,p,rev)
    elif page=='Hydrologie':
        st.header('Hydrologie et sollicitation du lit majeur')
        st.caption('Comparaison sur les mêmes jours modélisables. Les moyennes journalières masquent les pointes de crue. Jours absents ≠ jours secs.')
        src=st.radio('Source',['CSV personnel','Hub’Eau','Chronique sauvegardée'],horizontal=True,key='hyd6source'); d=None; source=''; start=end=None
        if src=='CSV personnel':
            import_guide(st,'debit','sixhyd'); f=st.file_uploader('Chronique date,Q',type='csv',key='hyd6file')
            if f:
                try:
                    d=clean_daily(pd.read_csv(f,sep=None,engine='python'));source='CSV utilisateur — '+f.name
                    if len(d):
                        cc=st.columns(2);start=cc[0].date_input('Début de période étudiée',date(d.date.min().year,1,1),key='csvstart10');end=cc[1].date_input('Fin de période étudiée',date(d.date.max().year,12,31),key='csvend10')
                except Exception as e:st.error(str(e))
        elif src=='Chronique sauvegardée':
            raw=st.session_state.get('rawhyd10')
            if raw is None:st.info('Aucune chronique sauvegardée.')
            else:d,source,start,end=raw;st.caption(source)
        else:
            if 'stationcode9' not in st.session_state:st.session_state.stationcode9='Q931251001'
            station_picker(st)
            code=st.text_input('Code station Hub’Eau',key='stationcode9'); c1,c2=st.columns(2);start=c1.date_input('Début',date(2020,1,1));end=c2.date_input('Fin',date(2024,12,31)); key=(code,start,end)
            if st.button('Récupérer les débits'):
                if not 0<=(end-start).days<=3653:st.error('Période maximale : 10 ans.')
                else:
                    try:
                        with st.spinner('Interrogation de Hub’Eau…'):st.session_state.hyd6=(key,fetch_daily(code,start,end)[0])
                    except Exception as e:st.error(str(e))
            saved=st.session_state.get('hyd6');d=saved[1] if saved and saved[0]==key else None;source='Hub’Eau — '+code
        if d is not None and len(d):
            try:start,end=study_bounds(d,start,end);d=d[d.date.between(start,end)].reset_index(drop=True)
            except ValueError as e:st.error(str(e));return
            if d.empty:st.warning('Aucune observation dans la période sélectionnée.');return
            previous=st.session_state.get('rawhyd10');identity=(source,start.date(),end.date())
            if previous is None or previous[1:]!=identity or not previous[0].equals(d):
                st.session_state.pop('hydreport9',None);st.session_state.pop('hydresult6',None)
            st.session_state.rawhyd10=(d.copy(),*identity)
            if len(d)>3653 or (d.date.max()-d.date.min()).days>3653:st.error('Maximum 3653 observations quotidiennes sur une période de dix ans.');return
            cv=coverage(d,start,end);cols=st.columns(3);cols[0].metric('Jours observés',f'{len(d)}/{cv["Jours attendus"]}');cols[1].metric('Couverture des observations',f'{cv["Couverture observations (%)"]:.1f} %');cols[2].metric('Jours manquants',cv['Jours manquants']);st.caption(f'Période étudiée : {start:%d/%m/%Y} – {end:%d/%m/%Y} · {source}')
            if cv['Couverture observations (%)']<90:st.warning('Chronique incomplète : les fréquences observées ne représentent pas nécessairement toute la période.')
            fig=go.Figure(go.Scatter(x=d.date,y=d.Q,name='Débit',line=dict(color='#087f85')));fig.update_layout(yaxis_title='Q (m³/s)',height=300);st.plotly_chart(fig,width='stretch')
            qs=np.sort(d.Q.to_numpy())[::-1];fig=go.Figure(go.Scatter(x=100*np.arange(1,len(qs)+1)/(len(qs)+1),y=qs,line=dict(color='#087f85')));fig.update_layout(xaxis_title='Fréquence de dépassement empirique (%)',yaxis_title='Débit (m³/s)',height=300);st.plotly_chart(fig,width='stretch')
            import hashlib
            key=hashlib.sha256(json.dumps({'avant':asdict(a),'apres':asdict(b),'d50':d50,'tc':tc},sort_keys=True).encode()+d.to_csv(index=False).encode()+str((start,end,source)).encode()).hexdigest()
            if st.button('Calculer la comparaison hydrologique',type='primary'):
                with st.spinner('Calcul des jours modélisables…'):
                    out=common_daily(d,a,b,d50,tc);out.attrs.update(start=str(start.date()),end=str(end.date()));st.session_state.hydresult6=(key,out)
                    st.session_state.hydreport9=(hydro_signature(p),out,source)
            saved=st.session_state.get('hydresult6')
            if saved and saved[0]==key:
                out=saved[1];cv=coverage(out);cols=st.columns(3);cols[0].metric('Couverture observations',f'{cv["Couverture observations (%)"]:.1f} %');cols[1].metric('Domaine commun / observés',f'{cv["Couverture commune (%)"]:.1f} %');cols[2].metric('Domaine commun / période',f'{cv["Couverture totale modèle (%)"]:.1f} %')
                freq=st.radio('Regroupement',['Annuel','Mensuel'],horizontal=True);stats=period_stats(out,freq=='Mensuel');st.dataframe(stats.round(2),width='stretch')
                fig=go.Figure()
                for name in ['Avant','Après']:fig.add_bar(x=stats.Période,y=stats[name+' majeur (%)'],name=name,marker_color=COLORS[name])
                fig.update_layout(barmode='group',yaxis_title='Jours de sollicitation (%) — domaine commun',height=350);st.plotly_chart(fig,width='stretch')
                fig=go.Figure()
                for name in ['Avant','Après']:fig.add_bar(x=stats.Période,y=stats[name+' mobilité (%)'],name=name,marker_color=COLORS[name])
                fig.update_layout(barmode='group',yaxis_title='Mobilité indicative (%) — domaine commun',height=320);st.plotly_chart(fig,width='stretch')
                ev=episodes(out);st.subheader('Épisodes de sollicitation observés');st.caption('Une journée absente ou non modélisable coupe un épisode : durées minimales observées, non durées réelles de crue.');st.dataframe(ev,hide_index=True,width='stretch');st.download_button('Épisodes CSV',ev.to_csv(index=False,sep=';'),'episodes.csv')
                st.download_button('Bilan CSV',stats.to_csv(index=False,sep=';'),'bilan_commun.csv');st.download_button('Chronique CSV',out.to_csv(index=False,sep=';'),'chronique_commun.csv')
    elif page=='Sédiments et sensibilité':
        st.header('Mobilité potentielle et incertitude')
        st.caption('La contrainte est une moyenne du lit mineur, non une contrainte locale sur les grains. Aucun transport solide n’est calculé.')
        try:
            d=compare(a,b,Q,d50,tc);st.dataframe(d.loc[['Contrainte mineure (Pa)','Shields / seuil','Puissance spécifique (W/m²)']].round(3),width='stretch')
            sizes=[st.number_input('D16 (mm, hypothèse)',.1,500.,min(5.,d50)),d50,st.number_input('D84 (mm, hypothèse)',.1,500.,max(50.,d50))]
            if not sizes[0]<=sizes[1]<=sizes[2]:st.warning('Respecter D16 ≤ D50 ≤ D84.')
            else:
                rows=[]
                for s,name in [(a,'Avant'),(b,'Après')]:
                    for k,v in zip(['D16','D50','D84'],sizes):rows.append({'Scénario':name,'Fraction':k,'Diamètre (mm)':v,'Shields / seuil':reach_result(s,Q,v,tc)['Shields / seuil']})
                st.dataframe(pd.DataFrame(rows).round(3),width='stretch')
            s=a if st.radio('Scénario étudié',['Avant','Après'],horizontal=True)=='Avant' else b; pct=st.slider('Variation relative des paramètres (%)',5,50,20);metric=st.selectbox('Indicateur',['Hauteur max (m)','Vitesse moyenne (m/s)','Contrainte mineure (Pa)','Débit majeur total (%)']);base=reach_result(s,Q,d50,tc)[metric];rows=[]
            for k,label in [('n','Mineur'),('nf','Rive gauche'),('nright','Rive droite'),('I','Pente')]:
                for sign in (-1,1):
                    try:v=reach_result(replace(s,**{k:getattr(s,k)*(1+sign*pct/100)}),Q,d50,tc)[metric];rows.append({'Paramètre':label,'Perturbation (%)':sign*pct,'Écart absolu':v-base,'Variation du résultat (%)':100*(v-base)/base if base else np.nan})
                    except ValueError:rows.append({'Paramètre':label,'Perturbation (%)':sign*pct,'Écart absolu':np.nan,'Variation du résultat (%)':np.nan})
            df=pd.DataFrame(rows);st.dataframe(df.round(3),width='stretch');st.caption('Analyse locale un facteur à la fois, sans intervalle de confiance ; valeurs manquantes = calcul non résolu.')
        except ValueError as e:st.warning(str(e))
    elif page=='Mesures de terrain':
        st.header('Confrontation aux mesures de terrain')
        st.caption('Fournir Q en m³/s et cote en m, mesurée dans le même référentiel vertical que le profil. Le modèle uniforme ne représente pas les remous. Le calage exploratoire est disponible dans Analyse scientifique.')
        st.code('Q,cote\n15,12.2\n20,12.5\n30,12.9',language='text');st.download_button('Modèle CSV fictif','Q,cote\n15,12.2\n20,12.5\n30,12.9\n','modele_mesures.csv')
        sel=st.radio('Profil comparé',['Avant','Après'],horizontal=True); sec=a if sel=='Avant' else b
        f=st.file_uploader('Mesures hydrauliques CSV',type='csv')
        if f:
            try:
                dat=pd.read_csv(f,sep=None,engine='python');dat=dat[['Q','cote']].apply(pd.to_numeric,errors='raise');
                if len(dat)>5000 or len(dat)==0 or not np.isfinite(dat.to_numpy()).all() or (dat.Q<=0).any():raise ValueError('1 à 5000 mesures finies ; Q strictement positif.')
                rows=[]
                for q,h in dat.itertuples(index=False,name=None):
                    try:mod=reach_result(sec,q,d50,tc)['Cote eau (m)']
                    except ValueError:mod=np.nan
                    rows.append({'Q (m³/s)':q,'Cote observée (m)':h,'Cote calculée (m)':mod,'Résidu calcul - mesure (m)':mod-h})
                res=pd.DataFrame(rows);e=res['Résidu calcul - mesure (m)'].dropna();st.metric('Mesures comparables',f'{len(e)}/{len(res)}')
                if len(e):
                    c=st.columns(3);c[0].metric('Biais (m)',f'{e.mean():.3f}');c[1].metric('RMSE (m)',f'{np.sqrt(np.mean(e**2)):.3f}');c[2].metric('MAE (m)',f'{np.mean(abs(e)):.3f}')
                    fig=go.Figure()
                    for k,nm in [('Cote observée (m)','Observé'),('Cote calculée (m)','Calculé')]:fig.add_scatter(x=res['Q (m³/s)'],y=res[k],name=nm,mode='markers')
                    fig.update_layout(xaxis_title='Q (m³/s)',yaxis_title='Cote (m)',height=380);st.plotly_chart(fig,width='stretch')
                st.dataframe(res.round(3),width='stretch');st.download_button('Exporter les résidus',res.to_csv(index=False,sep=';'),'mesures_comparaison.csv')
            except Exception as e:st.error(str(e))
    elif page=='Science V9':
        science9(st,p)
    elif page=='Exports et sauvegarde':
        st.header('Enregistrer et partager un projet')
        with st.expander('Métadonnées du projet'):
            meta=st.session_state.setdefault('metadata10',{})
            for label in ['Cours d’eau / tronçon','Origine et date des levés','Référentiel vertical','Hypothèses et remarques']:
                meta[label]=st.text_area(label,value=meta.get(label,''),max_chars=1000,key='meta10'+label+str(rev))
        st.download_button('Sauvegarder le projet JSON complet',workspace_bytes(p,st.session_state),'hydrorestore_projet.json','application/json');st.caption('Profils, paramètres, variantes, brouillon et journal, métadonnées, tronçon multi-sections, réglages longitudinaux V14 et dernière chronique chargée. Les analyses doivent être recalculées après ouverture. Ne pas partager de données confidentielles.')
        f=st.file_uploader('Ouvrir un projet JSON',type='json')
        if f and st.button('Charger le projet'):
            try:
                loaded,state=read_workspace(f.getvalue())
                for k in ['variants9','variantsbase9','editor7','rawhyd10','metadata10','hyd6','hydresult6','hydreport9','cal9','mc9','calreport10','mcreport10','troncon11','tr11result','gvf12result','hm13result','hm13grainsettings','gvf14config','hm14config','gis15','gis15stations']:st.session_state.pop(k,None)
                st.session_state.update(state);st.session_state.project6=loaded;st.session_state.rev6+=1;st.rerun()
            except Exception as e:st.error('Projet invalide : '+str(e))
        st.subheader('Exporter les résultats du projet courant')
        with st.expander('Bilan géométrique des terrassements'):
            earthwork_panel(st,a,b,'report')
        for col,s,name in zip(st.columns(2),[a,b],['avant','apres']):col.download_button('Profil '+name+' CSV',section_frame(s).to_csv(index=False),'profil_'+name+'.csv')
        st.download_button('Graphique des profils PNG',png_profile(a,b),'profils.png','image/png')
        try:
            df=compare(a,b,Q,d50,tc);st.download_button('Comparaison CSV',df.to_csv(sep=';'),'diagnostic.csv');st.download_button('Diagnostic PDF',report_pdf(p,df),'diagnostic_hydrorestore.pdf','application/pdf');st.download_button('Classeur Excel',excel_export(p,df),'diagnostic_hydrorestore.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
            st.subheader('Rapport scientifique étendu')
            saved=st.session_state.get('hydreport9');valid=bool(saved and saved[0]==hydro_signature(p));aligned=st.checkbox('Inclure les terrassements : je confirme les mêmes repères x et z',key='reportaligned9');include=st.checkbox('Inclure le dernier bilan hydrologique calculé',value=valid,disabled=not valid,key='reporthyd9')
            if not valid:st.caption('Aucun bilan hydrologique compatible : recalculer dans Hydrologie pour l’inclure.')
            if valid:st.caption('Dernier bilan compatible : '+saved[2]+f' · {saved[1].date.min():%d/%m/%Y} – {saved[1].date.max():%d/%m/%Y}')
            hyd=saved[1] if valid and include else None;source=saved[2] if valid and include else '';science=current_science(p,st.session_state)
            if hm_current(st.session_state.get('troncon11'),p,st.session_state):st.caption('Le ZIP inclut également le dernier diagnostic hydromorphologique V13 calculé et compatible avec le tronçon. Le PDF étendu comprend également les résultats longitudinaux compatibles ; les réglages V14 sont sauvegardés dans le JSON.')
            st.caption('Dernières analyses compatibles incluses : '+(', '.join({'cal':'calage','mc':'Monte-Carlo'}[k] for k in science) if science else 'aucun calage ou Monte-Carlo calculé pour ces paramètres.'))
            st.download_button('Rapport scientifique PDF',report_pdf(p,df,hyd,source,aligned,science,st.session_state),'rapport_scientifique.pdf','application/pdf',key='report9')
            if st.button('Préparer le ZIP complet',key='zip10'):
                with st.spinner('Génération des exports…'):st.download_button('Télécharger le ZIP complet',export_zip10(p,st.session_state,df,hyd,source,aligned),'hydrorestore_diagnostic.zip','application/zip',on_click='ignore')
        except ValueError as e:st.warning(str(e))
    elif page=='Contrôle qualité V14':
        quality_page14(st,p)
    elif page=='Documentation':
        st.header('Méthodes, validation et guide utilisateur');st.write(LIMITS)
        st.markdown('**V15 :** cartographie WGS84, axe GeoJSON/KML/CSV, calcul du chaînage par projection locale, export SIG. '+GIS_LIMITS+' [IGN Géoplateforme](https://data.geopf.fr/) · [Plotly MapLibre](https://plotly.com/python/mapbox-layers/).')
        st.markdown('**V14 :** contrôle qualité, traçabilité, conservation des réglages aval et hydromorphologiques validés dans le JSON, rapport longitudinal et contrôles CSV. Les résultats restent à recalculer après réouverture.')
        st.markdown('**V13 :** diagnostic hydromorphologique longitudinal, granulométrie par section/scénario, puissance hydraulique, seuils de mobilité et plages profondeur/vitesse. '+HM_LIMITS)
        st.markdown('**V12.1 :** configuration directe du tronçon : génération de sections, édition du tableau longitudinal, coordonnées et paramètres de chaque profil avant/après, duplication et suppression. Une modification invalide les résultats et nécessite de reconfirmer les repères. Les pentes locales sont indépendantes des altitudes et des PK ; vérifier leur cohérence.')
        st.markdown('**V12 :** module distinct de lignes d’eau permanentes fluviales, pas standards avec condition aval. '+GVF_LIMITS+' [Référence USACE]('+GVF_REF+').')
        st.markdown('**V11 :** diagnostic de sections indépendantes à débit commun, PK croissant de l’amont vers l’aval. Pas de ligne d’eau non uniforme. Volumes par moyenne des aires aux extrémités si repères communs et emprises identiques avant/après. [Méthode FHWA](https://highways.fhwa.dot.gov/federal-lands/pddm/dpg/earthwork-design).')
        st.markdown('**V10 :** subdivision de la débitance des banquettes horizontales internes surélevées ; recherche des racines par intervalles de cote sans traverser les sauts de connectivité. Une ambiguïté détectée entraîne un refus, non une interpolation forcée. Le balayage numérique ne garantit pas de détecter toutes les racines d’un profil complexe. Couverture des observations et du domaine commun séparées ; sauvegarde JSON version 2 et exports groupés.')
        st.markdown('**V9 :** calage exploratoire de Manning par facteur commun avec contrôle sur des débits distincts ; Monte-Carlo apparié à distributions uniformes supposées ; comparaison de variantes à paramètres globaux identiques. Aucun calage terrain n’a été réalisé sur les démonstrations. [Référence USACE sur le calage](https://www.hec.usace.army.mil/confluence/rasdocs/rasum/latest/performing-a-1d-unsteady-flow-analysis/calibration-of-unsteady-flow-models).')
        st.markdown('**Paramètres globaux V8 :** modifiez le nom du projet, le débit instantané, le D50 et le seuil de Shields dans la barre latérale. Ces valeurs sont partagées entre les modules du projet et sauvegardées dans le fichier JSON. Les analyses hydrologiques utilisent les débits de la chronique et doivent être relancées si les paramètres de calcul changent. Le mode historique V5.2 reste indépendant.')
        st.markdown('**Atelier V7 :** les interventions modifient le profil en travers, pas la dynamique morphologique. Le journal du brouillon est exportable séparément. Les surfaces de terrassement sont intégrées sur l’emprise commune après interpolation linéaire et insertion des croisements ; une estimation de volume suppose une section constante le long du tronçon.')
        st.latex(r'Q=\sqrt{I}\sum_i\frac{A_i R_i^{2/3}}{n_i},\quad R_i=A_i/P_i');st.latex(r'\tau=\rho g R I,\quad \theta=\frac{\tau}{(\rho_s-\rho)gD}')
        st.markdown('Les sous-sections sont définies par les limites du lit mineur ; les interfaces fictives ne sont pas mouillées. La connectivité locale suit le chenal principal à une cote donnée ; les dépressions isolées sont exclues par défaut. Cela ne démontre pas une connexion longitudinale réelle. Si une transition crée une discontinuité de débitance non résolue, le calcul est refusé. Les profils ont une capacité limitée à la cote de leur extrémité la plus basse.')
        import_guide(st,'topo','doc6');import_guide(st,'debit','doc6d');st.markdown('**Références :** [USACE — données de section et zones inefficaces](https://www.hec.usace.army.mil/confluence/rasdocs/rasum/latest/entering-and-editing-geometric-data/cross-section-data) · [USGS — seuils indicatifs de mobilité](https://pubs.usgs.gov/sir/2008/5093/table7.html) · [Hub’Eau](https://hubeau.eaufrance.fr/)')
        if st.button('Exécuter les tests numériques'):
            tests=pd.concat([validation()[['Test','Réussi']],topo_tests()[['Test','Réussi']],v6_tests(),v7_tests(),v8_tests(),v9_tests(),v10_tests(),v11_tests(),v12_tests(),v121_tests(),v122_tests(),v13_tests(),v14_tests(),v15_tests()],ignore_index=True);st.metric('Tests réussis',f'{tests.Réussi.sum()}/{len(tests)}');st.dataframe(tests,width='stretch',hide_index=True)
        st.warning('Tests analytiques et numériques, non validation par mesures de terrain. Ne pas importer de données confidentielles sur un hébergement public.')

if __name__=='__main__':
    workspace()
