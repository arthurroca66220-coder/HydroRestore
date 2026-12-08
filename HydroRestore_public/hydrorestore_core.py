"""FluvioRestore V29 – noyau scientifique. Nom de module historique conservé."""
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
        f=guarded_upload16(st,'CSV : colonnes date (AAAA-MM-JJ), Q (m³/s)',type=['csv'],key='hydfile')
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
    fig.update_layout(height=470,yaxis_title='Débit (m³/s)'); chart21(st,fig,width='stretch')
    fig=go.Figure()
    for col in [c for c in annual if c.endswith('(%)') and c!='Couverture (%)']:
        fig.add_bar(x=annual['Année'].astype(str),y=annual[col],name=col)
    fig.update_layout(barmode='group',yaxis_title='% des jours observés',height=420); chart21(st,fig,width='stretch')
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
                f=guarded_upload16(st,'Topographie '+name,type=['csv'],key='topo'+name)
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
                    r=topo_result(s,Q,d50,tc); results.append(r); chart21(st,topo_plot(s,r['Cote eau (m)'],[min(a.x[0],b.x[0]),max(a.x[-1],b.x[-1])],[min(min(a.z),min(b.z)),max(max(a.z),max(b.z))]),width='stretch',key='plot'+name)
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
        fig.update_xaxes(title_text='Q (m³/s)'); fig.update_layout(height=620); chart21(st,fig,width='stretch')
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
            f=guarded_upload16(st,'CSV date,Q (m³/s)',type=['csv'],key='topohcsv')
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
    st.title('FluvioRestore | Laboratoire de restauration fluviale')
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
                chart21(st,profil(s,r['Hauteur (m)'],[-1.05*xmax,1.05*xmax],[-0.05*hmax,1.2*hmax]),width='stretch',key='prof'+label)
                x,y=st.columns(2); x.metric('Hauteur normale',f"{r['Hauteur (m)']:.2f} m"); y.metric('Vitesse moyenne',f"{r['Vitesse moyenne (m/s)']:.2f} m/s")
                if Q>r['Débit plein bord (m³/s)']: st.warning('Lit majeur sollicité dans le modèle.')
                else: st.success('Écoulement contenu dans le lit mineur (plein bord inclus).')
        df=pd.DataFrame({'Avant':ra,'Après':rb}); df['Variation (%)']=100*(df['Après']-df['Avant'])/df['Avant'].replace(0,np.nan)
        st.dataframe(df.round(3),width='stretch',height=490); st.caption('Variation non définie si la valeur initiale est nulle. Profils sur des axes communs, avec exagération verticale possible.')
        export=pd.concat([pd.DataFrame({'Avant':asdict(a),'Après':asdict(b)}),pd.DataFrame({'Avant':{'Q (m³/s)':Q,'D50 (mm)':d50,'Seuil Shields':tc},'Après':{'Q (m³/s)':Q,'D50 (mm)':d50,'Seuil Shields':tc}}),df])
        st.download_button('Exporter paramètres et résultats',export.to_csv(sep=';').encode('utf-8-sig'),'FluvioRestore_V4.csv','text/csv')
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
        fig.update_layout(height=650); chart21(st,fig,width='stretch')
        st.caption('Pointillés : débits de plein bord. Balayage de débits stationnaires, pas un hydrogramme de crue.')
        st.download_button('Exporter les courbes',sweep.to_csv(index=False,sep=';').encode('utf-8-sig'),'FluvioRestore_debits.csv','text/csv')
    with tabs[2]:
        st.subheader('Effet de chaque modification à partir de l’état initial')
        scenarios={'Initial':a,'Largeur seule':replace(a,b=b.b),'Talus seuls':replace(a,z=b.z),'Rugosité seule':replace(a,n=b.n),'Pente seule':replace(a,I=b.I),'Hauteur de berge seule':replace(a,H=b.H),'Largeur lit majeur seule':replace(a,L=b.L),'Rugosité lit majeur seule':replace(a,nf=b.nf),'Toutes modifications':b}
        iso=pd.DataFrame({name:calcul(Q,s,d50,tc) for name,s in scenarios.items()}).T
        m=st.selectbox('Indicateur', ['Hauteur (m)','Vitesse moyenne (m/s)','Contrainte lit mineur (Pa)','Débit plein bord (m³/s)'])
        fig=go.Figure(go.Bar(x=iso.index,y=iso[m],marker_color=['#69798b']+['#72aeb8']*(len(iso)-2)+['#087e89']))
        fig.update_layout(yaxis_title=m,height=380); chart21(st,fig,width='stretch')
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
        chart21(st,fig,width='stretch'); st.dataframe(sens.round(2),width='stretch')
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
        f=guarded_upload16(st,'Profil CSV',type=['csv'])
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
                chart21(st,fig,width='stretch')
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

VERSION = '32.0'
BRAND = 'FluvioRestore'
PUBLIC_URL = 'https://fluviorestore.streamlit.app'
CREATOR = 'Arthur ROCA'
from functools import lru_cache
import zipfile
COLORS = {'Avant':'#66788a', 'Après':'#087BA5'}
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


@lru_cache(maxsize=1024)
def cached_reach_result16(s,Q,d50,tc):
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


def reach_result(s,Q,d50,tc):
    return dict(cached_reach_result16(s,float(Q),float(d50),float(tc)))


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
    return json.dumps({'schema':1,'version':VERSION,'application':BRAND,'nom':p['nom'],'Q':p['Q'],'d50':p['d50'],'tc':p['tc'],'avant':asdict(p['avant']),'apres':asdict(p['apres'])},ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8')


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
    archive={'schema':2,'version':VERSION,'application':BRAND,'project':json.loads(project_bytes(p)),'variantes':{k:asdict(v) for k,v in variants.items()},'metadata':state.get('metadata10',{})}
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
    v17=state.get('config17saved');tr=state.get('troncon11')
    if v17 and tr and v17[0]==reach_geometry_id(tr):archive['hydraulique17']=v17[1]
    v18=state.get('config18saved')
    if v18 and tr and v18[0]==reach_geometry_id(tr):
        g,r=sed18_config(tr['sections'],v18[1],v18[2]);archive['sediments18']={'grains':g.to_dict('records'),'plages':list(r)}
    v19=state.get('reference19saved')
    if v19 and tr and v19[0]==reach_geometry_id(tr):archive['references19']={'observations':validate_reference19(v19[1]).to_dict('records'),'meta':v19[2]}
    design=design23_current(state)
    if design:archive['trace23']=design
    journal=state.get('morph25journal')
    if tr and journal and journal[0]==reach_geometry_id(tr):archive['morphologie25']=journal[1]
    annex=state.get('annex26saved')
    if tr and annex and annex[0]==reach_geometry_id(tr):archive['annexe26']=annex26_config(tr,annex[1])
    sed27=state.get('config27saved')
    if tr and sed27 and sed27[0]==reach_geometry_id(tr):archive['sediment27']=config27(tr,sed27[1])
    assessment=state.get('config28saved')
    if tr and assessment and assessment[0]==reach_geometry_id(tr):archive['evaluation28']=config28(assessment[1])
    if state.get('network29') is not None:archive['network29']=validate29(state['network29'])
    if tr:
        gid=reach_geometry_id(tr);pending={}
        for key in ('config17saved','config28saved','config18saved','config27saved','annex26saved','reference19saved'):
            value=state.get(key)
            if value and value[0]!=gid:
                payload=list(value[1:])
                if key in ('config18saved','reference19saved'):payload[0]=payload[0].to_dict('records')
                pending[key]={'geometry':str(value[0]),'values':payload}
        if pending:archive['revalidation31']=pending
        undo=state.get('morph25undo')
        if undo and undo[0]==gid:
            archive['revision31']={'geometry':gid,'previous':troncon_pack(undo[1]),'journal':undo[2][1] if undo[2] else None}
    raw=json.dumps(archive,ensure_ascii=False,allow_nan=False).encode('utf-8')
    return raw


def read_workspace(raw):
    if len(raw)>12_000_000:raise ValueError('Projet trop volumineux (12 Mo max).')
    data=json.loads(raw)
    if not isinstance(data,dict):raise ValueError('Le projet JSON doit être un objet.')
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
    if 'hydraulique17' in data:
        if 'troncon11' not in state:raise ValueError('Réglages V17 sans tronçon.')
        tr=state['troncon11'];state['config17saved']=(reach_geometry_id(tr),config17(tr['sections'],data['hydraulique17']))
    if 'sediments18' in data:
        if 'troncon11' not in state:raise ValueError('Réglages V18 sans tronçon.')
        tr=state['troncon11'];g,r=sed18_config(tr['sections'],pd.DataFrame(data['sediments18']['grains']),data['sediments18']['plages']);state['config18saved']=(reach_geometry_id(tr),g,r)
    if 'references19' in data:
        if 'troncon11' not in state:raise ValueError('Références V19 sans tronçon.')
        v=data['references19'];ref=validate_reference19(pd.DataFrame(v['observations']));meta={str(k)[:100]:str(vv)[:1000] for k,vv in v['meta'].items()}
        state['reference19saved']=(reach_geometry_id(state['troncon11']),ref,meta)
    if 'trace23' in data:
        if 'gis15' not in state:raise ValueError('Tracé V23 sans axe SIG.')
        state['design23']=design23_validate(state['gis15'],data['trace23'])
    if 'morphologie25' in data:
        if 'troncon11' not in state:raise ValueError('Journal V25 sans tronçon.')
        rows=data['morphologie25']
        if not isinstance(rows,list) or len(rows)>50:raise ValueError('Journal V25 invalide.')
        clean=[]
        for row in rows:
            cfg=morph25_params(**{k:row[k] for k in ('kind','center','length','height','lateral','width')}); a,b=float(row['deblai_m3']),float(row['remblai_m3']); n=int(row['sections'])
            if not np.isfinite([a,b]).all() or min(a,b)<0 or not 1<=n<=30:raise ValueError('Volumes ou sections du journal invalides.')
            clean.append(dict(cfg,axe=str(row['axe'])[:100],sections=n,deblai_m3=a,remblai_m3=b))
        state['morph25journal']=(reach_geometry_id(state['troncon11']),clean)
    if 'annexe26' in data:
        if 'troncon11' not in state:raise ValueError('Annexe V26 sans tronçon.')
        tr=state['troncon11'];state['annex26saved']=(reach_geometry_id(tr),annex26_config(tr,data['annexe26']))
    if 'sediment27' in data:
        if 'troncon11' not in state:raise ValueError('Bilan V27 sans tronçon.')
        tr=state['troncon11'];state['config27saved']=(reach_geometry_id(tr),config27(tr,data['sediment27']))
    if 'evaluation28' in data:
        if 'troncon11' not in state:raise ValueError('Évaluation V28 sans tronçon.')
        state['config28saved']=(reach_geometry_id(state['troncon11']),config28(data['evaluation28']))
    if 'network29' in data:state['network29']=validate29(data['network29'])
    if 'revalidation31' in data or 'revision31' in data:
        if 'troncon11' not in state:raise ValueError('Historique sans tronçon.')
        tr=state['troncon11'];gid=reach_geometry_id(tr)
        pending=data.get('revalidation31',{})
        if not isinstance(pending,dict):raise ValueError('Réglages en attente invalides.')
        for key,item in pending.items():
            if key not in ('config17saved','config28saved','config18saved','config27saved','annex26saved','reference19saved'):raise ValueError('Type de réglage en attente inconnu.')
            old=item['geometry'];values=item['values']
            if not isinstance(old,str) or not old or len(old)>128 or old==gid or key in state:raise ValueError('Empreinte de réglage en attente invalide.')
            count=2 if key in ('config18saved','reference19saved') else 1
            if not isinstance(values,list) or len(values)!=count:raise ValueError('Format de réglage en attente invalide.')
            if key=='config17saved' and isinstance(data.get('revision31'),dict):
                previous=troncon_unpack(data['revision31']['previous'])
                if reach_geometry_id(previous)==old:values[0]=config17(previous['sections'],values[0])
            if key=='config28saved':values[0]=config28(values[0])
            elif key in ('config18saved','reference19saved'):values[0]=pd.DataFrame(values[0])
            elif not isinstance(values[0],dict):raise ValueError('Réglage en attente invalide.')
            state[key]=(old,*values)
        if 'revision31' in data:
            u=data['revision31'];previous=troncon_unpack(u['previous']);prior=u.get('journal')
            if u['geometry']!=gid or [(s['section'],s['pk_m'],s['avant']) for s in previous['sections']]!=[(s['section'],s['pk_m'],s['avant']) for s in tr['sections']]:raise ValueError('Révision morphologique incompatible.')
            if prior is not None:
                # Reuse the journal reader on an isolated archive; no recursive history.
                isolated={'schema':2,'project':data['project'],'troncon11':u['previous'],'morphologie25':prior}
                _,previous_state=read_workspace(json.dumps(isolated).encode())
                prior=previous_state['morph25journal']
            state['morph25undo']=(gid,previous,prior)
    return p,state


def common_daily(d,a,b,d50,tc,progress=None):
    d=clean_daily(d); out=d.copy(); maps={}
    unique=d.Q.unique(); total=max(1,2*len(unique)); done=0
    for s,name in [(a,'Avant'),(b,'Après')]:
        vals={}
        for q in unique:
            done+=1
            if progress and (done%max(1,total//100)==0 or done==total):progress(done/total)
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
    ax.set(xlabel='Distance transversale (m)',ylabel='Cote (m)',title='FluvioRestore — comparaison des profils'); ax.legend(); ax.grid(alpha=.2); f.tight_layout(); buf=io.BytesIO(); f.savefig(buf,format='png',dpi=180); return buf.getvalue()


def report_pdf(p,df,hyd=None,source="",aligned=False,science=None,state=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_pdf import PdfPages
    import textwrap
    buf=io.BytesIO()
    with PdfPages(buf, metadata={'Title': 'FluvioRestore – Diagnostic exploratoire', 'Subject': 'Restauration écologique et hydromorphologique des cours d’eau', 'Creator': 'FluvioRestore V'+VERSION}) as pdf:
        f=Figure(figsize=(8.27,11.69)); ax=f.add_axes([.09,.08,.82,.84]); ax.axis('off')
        logo_ax=f.add_axes([.09,.936,.40,.047]);logo_ax.imshow(brand_image21('logo'));logo_ax.set_anchor('W');logo_ax.axis('off')
        f.text(.09,.909,'Diagnostic exploratoire · section locale',fontsize=18,color='#06464B',weight='bold')
        f.text(.09,.880,p['nom'][:90],fontsize=11); f.text(.09,.854,f"Version {VERSION}  •  Q = {p['Q']:.3g} m³/s  •  D50 = {p['d50']:.3g} mm  •  Shields = {p['tc']:.3g}",fontsize=9)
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
        if state is not None: report_provenance31(pdf,p,state)
        if hyd is not None or aligned: report_extra_pages(pdf,p,hyd,source,aligned)
        if science: report_science10(pdf,science)
        if state is not None:
            report_long14(pdf,p,state)
            report_validation19(pdf,p,state)
            report_sediment27(pdf,state)
            report28(pdf,state)
            report29(pdf,state)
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
    chart21(st,earthwork_fig(a,b),width='stretch',key='earthfig7'+key)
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
    c1,c2,c3,c4=st.columns(4)
    state.setdefault('redo16',[])
    if c1.button('Repartir de l’état initial',width='stretch',key='reset7a'):
        state.update(base=a,draft=a,steps=[],redo16=[],serial=state['serial']+1);st.rerun()
    if c2.button('Repartir du scénario Après',width='stretch',key='reset7b'):
        state.update(base=b,draft=b,steps=[],redo16=[],serial=state['serial']+1);st.rerun()
    if c3.button('Annuler la dernière action',width='stretch',disabled=not state['steps'],key='undo7'):
        undo_edit16(state);st.rerun()
    if c4.button('Rétablir',width='stretch',disabled=not state['redo16'],key='redo16'):
        redo_edit16(state);st.rerun()
    s=state['draft']; key=str(rev)+'_'+str(state['serial']); st.caption(f"{len(state['steps'])} intervention(s) dans le brouillon. Départ : {state['base'].source}")
    actions=['Élargir le lit','Reprofiler une berge','Créer une banquette','Araser un relief ou une digue','Rehausser ou abaisser le fond','Modifier les rugosités et la pente','Ajuster un point avec aperçu','Modifier les points manuellement']
    action=st.selectbox('Intervention',actions,key='action7')
    with st.expander('Comprendre l’intervention · schéma de principe',expanded=True):
        st.image(intervention_schema21(action),width=420)
        st.caption('Schéma illustratif non à l’échelle. Le profil calculé à partir de vos paramètres apparaît dans l’aperçu ci-dessous.')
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
        elif action=='Ajuster un point avec aperçu':
            i=st.selectbox('Point à modifier',range(len(s.x)),format_func=lambda i:f'Point {i+1} · x = {s.x[i]:.3f} m · z = {s.z[i]:.3f} m',key='point16'+key)
            fig=reach_fig(s);fig.add_scatter(x=[s.x[i]],y=[s.z[i]],mode='markers',marker=dict(size=14,color='#d28a3b',line=dict(color='white',width=2)),name='Point sélectionné');chart21(st,fig,width='stretch',key='pointfig16')
            cols=st.columns(2);xx=cols[0].number_input('Nouvelle distance x (m)',value=float(s.x[i]),format='%.4f',key='pointx16'+key+str(i));zz=cols[1].number_input('Nouvelle cote z (m)',value=float(s.z[i]),format='%.4f',key='pointz16'+key+str(i))
            candidate=move_point16(s,i,xx,zz);detail=f'Point {i+1} : x={xx:.4f} m, z={zz:.4f} m';st.caption('Sélection du point par son numéro et aperçu graphique ; pas de glisser-déposer. Les abscisses doivent rester croissantes.')
        else:
            f=st.data_editor(section_frame(s),num_rows='dynamic',key='points7'+key,hide_index=True,width='stretch');cols=st.columns(2);l=cols[0].number_input('Limite gauche (m)',value=s.left,key='left7'+key);r=cols[1].number_input('Limite droite (m)',value=s.right,key='right7'+key)
            candidate=rebuild_profile(s,f.x,f.z,l,r,source='Scénario V7 – points édités');detail='Modification manuelle des points et limites'
        if candidate is not None:
            # Keep source provenance on the baseline, rather than advertising a field survey for an edited profile.
            st.subheader('Aperçu de l’intervention')
            immediate=None
            try:immediate=compare(s,candidate,Q,d50,tc,aligned=True)
            except ValueError as exc:st.warning('Aperçu hydraulique indisponible : '+str(exc))
            for col,fig,label in zip(st.columns(2),paired_profiles21(s,candidate,immediate,relative=False),('Brouillon actuel','Proposition non appliquée')):
                with col:
                    with st.container(border=True):
                        st.markdown('**'+label+'**');chart21(st,fig,width='stretch',key='fr21editor'+label)
            with st.expander('Superposer les deux géométries'):
                chart21(st,overlay_fig(s,candidate),width='stretch',key='preview7')
            st.caption('Échelles communes. La proposition est construite dans le même repère que le brouillon. Eau : hauteur normale locale si résolue.')
            try:
                if immediate is None:raise ValueError('Calcul non disponible pour cette proposition.')
                cols=st.columns(3)
                for col,k,unit in zip(cols,['Hauteur max (m)','Vitesse moyenne (m/s)','Contrainte mineure (Pa)'],['m','m/s','Pa']):
                    col.metric(k,f'{immediate.loc[k,"Après"]:.2f} {unit}',f'{immediate.loc[k,"Écart"]:+.2f} {unit}',delta_color='off')
            except ValueError as exc:st.warning('Aperçu hydraulique indisponible : '+str(exc))
            if st.button('Ajouter cette intervention au brouillon',type='primary',disabled=len(state['steps'])>=30,key='add7'):
                state['steps'].append((s,detail));state['draft']=candidate;state['redo16']=[];state['serial']+=1;st.rerun()
    except (ValueError,TypeError,KeyError) as exc:st.warning(str(exc))
    st.divider();st.subheader('Bilan cumulé du brouillon')
    chart21(st,overlay_fig(a,s),width='stretch',key='cumulative7');st.caption('Avant : état initial du projet. Après : brouillon cumulé.')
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

def monte_carlo(p,n=200,rough=.2,slope=.1,grain=.2,seed=42,progress=None):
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
        if progress and ((i+1)%max(1,n//100)==0 or i+1==n):progress((i+1)/n)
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
        f=guarded_upload16(st,'Mesures Q,cote (m³/s, m)',type='csv',key='calfile9'); demo=st.checkbox('Utiliser des mesures synthétiques de démonstration',key='caldemo9'); dat=None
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
                fig.update_layout(xaxis_title='Q (m³/s)',yaxis_title='Cote (m)',height=380);chart21(st,fig,width='stretch')
                st.download_button('Exporter les prédictions CSV',frame.to_csv(index=False,sep=';'),'calage_predictions.csv');st.download_button('Exporter les erreurs CSV',stats.to_csv(index=False,sep=';'),'calage_erreurs.csv')
                if st.button('Appliquer les rugosités au profil',disabled=bool(demo and not f)):
                    p[k]=new;st.session_state.rev6+=1;st.rerun()
                if demo and not f:st.caption('Application au projet désactivée pour les mesures fictives.')
    elif mode=='Monte-Carlo':
        st.write('Tirages uniformes indépendants entre paramètres, multiplicateurs identiques entre scénarios pour une comparaison appariée. Q et seuil de Shields restent fixes.')
        c=st.columns(3);rough=c[0].slider('Rugosités ± (%)',0,50,20);slope=c[1].slider('Pente ± (%)',0,50,10);grain=c[2].slider('D50 ± (%)',0,50,20)
        n=st.select_slider('Nombre de simulations',options=[100,200,500,1000],value=200);seed=int(st.number_input('Graine aléatoire',0,999999,42));key=(sig,rough,slope,grain,n,seed)
        if st.button('Lancer les simulations',type='primary'):
            with st.spinner('Calcul des tirages…'):
                bar=st.progress(0.,text='Monte-Carlo');st.session_state.mc9=(key,monte_carlo(p,n,rough/100,slope/100,grain/100,seed,progress=bar.progress));bar.empty()
        saved=st.session_state.get('mc9')
        if saved and saved[0]==key:
            out=saved[1];c=out[out.Commun];st.session_state.mcreport10=(sig,key[1:],out.copy());st.metric('Tirages communs valides',f'{len(c)}/{n}')
            if len(c):
                metric=st.selectbox('Indicateur',V9_METRICS,key='mcmetric9');fig=go.Figure()
                for label in ['Avant','Après']:fig.add_box(y=c[label+' | '+metric],name=label,boxpoints=False,marker_color=COLORS[label])
                fig.update_layout(yaxis_title=metric,height=350);chart21(st,fig,width='stretch');summary=mc_summary(out);st.dataframe(summary[summary.Indicateur==metric].round(3),hide_index=True,width='stretch');st.download_button('Exporter les quantiles CSV',summary.to_csv(index=False,sep=';'),'monte_carlo_quantiles.csv')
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
        fig.update_layout(xaxis_title='Distance (m)',yaxis_title='Cote (m)',height=420);chart21(st,fig,width='stretch');st.download_button('Exporter la comparaison CSV',tab.to_csv(index=False,sep=';'),'variantes.csv')
        if variants:
            name=st.selectbox('Variante à sauvegarder en projet JSON',list(variants));st.download_button('Sauvegarder cette variante',project_bytes({**p,'apres':variants[name]}),'variante_fluviorestore.json','application/json')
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
        if len(c):ax.boxplot([c['Avant | '+metric],c['Après | '+metric]]);ax.set_xticks([1,2],['Avant','Après']);ax.set_ylabel(metric);ax.grid(axis='y',alpha=.2)
        else:ax.text(.5,.5,'Aucun tirage commun valide',ha='center',transform=ax.transAxes)
        ax=f.add_axes([.09,.20,.82,.19]);ax.axis('off');sub=summary[(summary.Indicateur.isin([metric,'Hauteur max (m)','Shields / seuil'])) & (summary.Scénario=='Écart après − avant')];t=ax.table(cellText=[[row.Indicateur,f'{row.P05:.3f}',f'{row.Médiane:.3f}',f'{row.P95:.3f}'] for row in sub.itertuples()],colLabels=['Écart après − avant','P05','Médiane','P95'],cellLoc='center',colWidths=[.49,.17,.17,.17],loc='center');t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.6);f.text(.09,.14,'Dispersion sous hypothèses uniformes appariées, non intervalle de confiance.',fontsize=9);pdf.savefig(f)


def export_zip10(p,state,df,hyd=None,source='',aligned=False):
    science=current_science(p,state);buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('provenance.json',json.dumps(provenance31(p,state),ensure_ascii=False,indent=2));z.writestr('projet.json',workspace_bytes(p,state));z.writestr('diagnostic.csv',df.to_csv(sep=';'));z.writestr('diagnostic.xlsx',excel_export(p,df));z.writestr('profils.png',png_profile(p['avant'],p['apres']));z.writestr('rapport.pdf',report_pdf(p,df,hyd,source,aligned,science,state));z.writestr('controle_qualite.csv',quality14(p,state).to_csv(index=False,sep=';'))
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
                design=design23_current(state)
                if design:z.writestr('sig/traces_avant_apres.geojson',design23_geojson(state['gis15'],design))
                results,count=gis_results(state['gis15'],p,state)
                if count:z.writestr('sig/resultats.geojson',results)
            except (ValueError,TypeError,KeyError):pass
        tr=state.get('troncon11');advanced=current17(tr,p,state)
        if advanced:
            z.writestr('hydraulique_v17/lignes_eau.csv',advanced[2].to_csv(index=False,sep=';'));z.writestr('hydraulique_v17/hypotheses.json',json.dumps(advanced[1],ensure_ascii=False,indent=2));z.writestr('hydraulique_v17/LIRE.txt',LIMITS17)
        sed=sed18_current(tr,p,state)
        if sed:
            rows,parts=sed[3];z.writestr('sediments_v18/diagnostic.xlsx',sed18_excel(sed));z.writestr('sediments_v18/sections.csv',rows.to_csv(index=False,sep=';'));z.writestr('sediments_v18/seuils.csv',sed18_thresholds(rows).to_csv(index=False,sep=';'));z.writestr('sediments_v18/gradients.csv',sed18_gradients(rows).to_csv(index=False,sep=';'));z.writestr('sediments_v18/LIRE.txt',SED18_LIMITS)
        val=current19(tr,p,state)
        if val:z.writestr('validation_v19/comparaison.xlsx',validation_excel19(val));z.writestr('validation_v19/appariements.csv',val[3][0].to_csv(index=False,sep=';'));z.writestr('validation_v19/statistiques.csv',val[3][1].to_csv(index=False,sep=';'))
        if state.get('benchmark19') is not None:
            b,d=state['benchmark19'];z.writestr('validation_v19/cas_reference.csv',b.to_csv(index=False,sep=';'));z.writestr('validation_v19/profils_reference.csv',d.to_csv(index=False,sep=';'))
        an=annex26_current(state)
        if an:
            _,record,qs,cfg,uses_raw,cv,day,stats=an
            meta={'Hydraulique':json.dumps(cfg,ensure_ascii=False),'Référentiel':str(tr['reference']),'Chronique':str(state['rawhyd10'][1]) if uses_raw else 'Aucune'}
            z.writestr('annexes_v26/diagnostic.xlsx',annex26_export(record,cv,day,stats,meta));z.writestr('annexes_v26/debits_simules.csv',cv.to_csv(index=False));z.writestr('annexes_v26/LIRE.txt',LIMITS26)
            if day is not None:z.writestr('annexes_v26/chronique.csv',day.to_csv(index=False));z.writestr('annexes_v26/frequences.csv',stats.to_csv(index=False))
            if state.get('gis15') is not None:
                try:z.writestr('annexes_v26/reperes.geojson',annex26_geojson(tr,state['gis15'],design23_current(state),record))
                except (ValueError,TypeError,KeyError):pass
        sediment=current27(state)
        if sediment:
            _,record,rows,summary,hyd27,cfg=sediment
            z.writestr('sediments_v27/bilan.xlsx',export27(record,rows,summary,hyd27,cfg));z.writestr('sediments_v27/biefs.csv',rows.to_csv(index=False));z.writestr('sediments_v27/bilan_global.csv',summary.to_csv(index=False));z.writestr('sediments_v27/LIRE.txt',LIMITS27)
        assessment=current28(state)
        if assessment:
            _,record,result=assessment;z.writestr('evaluation_v28/diagnostic.xlsx',export28(record,result,state));z.writestr('evaluation_v28/indicateurs.csv',annotated28_32(result[0],state,record).to_csv(index=False));z.writestr('evaluation_v28/LIRE.txt',LIMITS28)
        if state.get('network29',{}).get('edges'):z.writestr('reseau_v29/reseau.zip',export29(state['network29']))
        z.writestr('LIRE.txt','FluvioRestore V29 — résultats exploratoires. Les profils fictifs et mesures synthétiques ne sont pas des données terrain. Le JSON conserve les données brutes et les variantes ; recalculer les analyses après ouverture. '+LIMITS+' '+GVF_LIMITS)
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
    chart21(st,overlay_fig(item['avant'],item['apres']),width='stretch',key='tr11section')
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
        file=guarded_upload16(st,'Importer le CSV du tronçon',type='csv',key='tr11file'+str(rev))
        provenance=st.selectbox('Nature des données importées',['Non vérifiées','Fictives / estimées','Levé déclaré (non vérifié)'],key='tr31source')
        st.caption('Le réimport remplace les profils du tronçon, retire le lien SIG et nécessite de confirmer à nouveau le référentiel. Sauvegardez le projet si nécessaire.')
        c1,c2=st.columns(2)
        sig_confirm=st.checkbox('Je confirme le retrait de l’axe SIG et du tracé projeté associés',key='tr32confirm') if state.get('gis15') or state.get('design23') else True
        if c1.button('Charger le CSV',disabled=file is None or not sig_confirm,key='tr11load'):
            try:
                replace_reach32(state,read_troncon_csv(file.getvalue()),(provenance+' · '+file.name)[:200]);st.rerun()
            except Exception as e:st.error('Import refusé : '+str(e))
        if c2.button('Recharger la démonstration',key='tr11demo',disabled=not sig_confirm):
            replace_reach32(state,demo_troncon(),'Tronçon fictif de démonstration','Repère fictif commun (m)',True);st.rerun()
    st.caption('Source : '+data['source'])
    with st.expander('Contrôle des PK et pentes entre sections'):
        checks=[]
        for left,right in zip(sections,sections[1:]):
            distance=right['pk_m']-left['pk_m']
            checks.append({'Bief':left['section']+' → '+right['section'],'Distance (m)':distance,**{('Pente de fond '+label+' (m/m)'):(min(left[w].z)-min(right[w].z))/distance for w,label in [('avant','avant'),('apres','après')]}})
        st.dataframe(pd.DataFrame(checks),hide_index=True,width='stretch');st.caption('Pentes géométriques calculées entre minima, distinctes des pentes locales déclarées. Une contre-pente peut être réelle ; contrôler les levés et le repère.')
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
        which=st.radio('Scénario 3D',['Avant','Après'],horizontal=True,key='tr113dwhich');chart21(st,troncon_3d(sections,'avant' if which=='Avant' else 'apres'),width='stretch');st.caption('Axe de rivière redressé, échelles visuelles déformées ; ce n’est ni une carte ni un MNT interpolé.')
    sig=troncon_signature(data,p)
    if st.button('Calculer le diagnostic du tronçon',type='primary',key='tr11calc'):
        with st.spinner('Calcul indépendant des sections…'):state.tr11result=(sig,troncon_diagnostic(sections,p['Q'],p['d50'],p['tc'],data['aligned']))
    saved=state.get('tr11result')
    if saved and saved[0]==sig:
        rows,areas,intervals=saved[1];st.subheader('Profil longitudinal et indicateurs locaux')
        st.metric('Sections modélisables avant et après',f'{int(rows.groupby("Section")["État"].apply(lambda s:(s=="OK").all()).sum())}/{len(sections)}')
        chart21(st,troncon_long_fig(rows,data['aligned']),width='stretch',key='tr11long');st.caption('Les cotes d’eau sont des points indépendants. Les segments du fond relient les minima des sections, sans levé entre les sections.')
        chart21(st,troncon_metrics_fig(rows),width='stretch',key='tr11metrics');st.caption('Les lignes relient les indicateurs locaux à titre visuel. Les échecs de calcul restent manquants.')
        with st.expander('Détail hydraulique par section'):st.dataframe(rows.round(3),hide_index=True,width='stretch')
        st.subheader('Terrassements entre sections')
        valid=intervals['État']=='OK'; length=intervals.loc[valid,'Longueur (m)'].sum(); total=intervals['Longueur (m)'].sum()
        if valid.any():
            c=st.columns(3);c[0].metric('Déblai estimé',f'{intervals.loc[valid,"Déblai (m³)"].sum():,.1f} m³');c[1].metric('Remblai estimé',f'{intervals.loc[valid,"Remblai (m³)"].sum():,.1f} m³');c[2].metric('Longueur couverte',f'{length/total*100:.1f} %')
            fig=go.Figure();fig.add_bar(x=intervals.Intervalle,y=intervals['Déblai (m³)'],name='Déblai',marker_color='#c47d39');fig.add_bar(x=intervals.Intervalle,y=intervals['Remblai (m³)'],name='Remblai',marker_color='#087f85');fig.update_layout(barmode='group',yaxis_title='Volume (m³)',height=320);chart21(st,fig,width='stretch',key='tr11vol')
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
    chart21(st,gvf_figure(rows,st.checkbox('Afficher les lignes de charge',True,key='gvf_energy')),width='stretch',key='gvf_fig')
    st.caption('Les segments entre sections illustrent les résultats discrets ; aucune topographie intermédiaire ni solution continue n’est calculée.')
    fig=go.Figure();fig.add_scatter(x=delta['PK (m)'],y=delta['Écart de cote (m)'],mode='lines+markers',connectgaps=False,line=dict(color='#087f85'));fig.add_hline(y=0,line_dash='dot');fig.update_layout(height=290,xaxis_title='PK (m)',yaxis_title='Après − avant (m)');chart21(st,fig,width='stretch',key='gvf_delta')
    chart21(st,gvf_metrics(rows),width='stretch',key='gvf_metrics')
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
        chart21(st,hm_figure(rows,['Contrainte mineure (Pa)','Shields D50 / seuil','Puissance spécifique (W/m²)']),width='stretch',key='hm13sed')
        chart21(st,hm_figure(rows,['Diamètre critique indicatif (mm)','Puissance totale (W/m)']),width='stretch',key='hm13power')
        with st.expander('Comparer les trois diamètres granulométriques'):
            chart21(st,hm_figure(rows,['Shields D16 / seuil','Shields D50 / seuil','Shields D84 / seuil']),width='stretch',key='hm13fractions')
        st.caption('Rapport supérieur ou égal à 1 : seuil choisi atteint pour le diamètre considéré, pas preuve de mobilité réelle. Le diamètre critique n’est pas une taille réellement transportée.')
    with t2:
        chart21(st,hm_figure(rows,['Largeur / profondeur moyenne','CV vitesse panneaux','Surface dans les plages (%)']),width='stretch',key='hm13hab')
        st.caption('CV pondéré par les aires des panneaux actifs. Un CV plus élevé traduit une plus grande dispersion des vitesses moyennes représentées, sans signification écologique automatique.')
        name=st.selectbox('Section à examiner',[i['section'] for i in sections],key='hm13section');d=panels[panels['Section']==name] if len(panels) else panels
        if len(d):
            fig=go.Figure()
            for label,color in COLORS.items():
                dd=d[d['Scénario']==label]
                for j,(_,r) in enumerate(dd.iterrows()):fig.add_scatter(x=[r['x début (m)'],r['x fin (m)']],y=[r['Vitesse moyenne (m/s)']]*2,mode='lines',line=dict(color=color,width=5),name=label,legendgroup=label,showlegend=j==0)
            fig.update_layout(height=320,xaxis_title='Distance transversale (m)',yaxis_title='Vitesse moyenne du panneau (m/s)');chart21(st,fig,width='stretch',key='hm13panels');st.caption('Les traits couvrent l’emprise géométrique des panneaux actifs, y compris les portions émergées ; ils ne sont pas un champ de vitesse transversal.')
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
    if tr:
        gid=reach_geometry_id(tr)
        for key,label in [('config17saved','Hydraulique avancée'),('config18saved','Granulométrie V18'),('annex26saved','Annexe'),('config27saved','Bilan solide'),('config28saved','Objectifs')]:
            saved=state.get(key)
            if saved and saved[0]!=gid:add(label+' — réglages','À revalider','Réglages antérieurs conservés mais incompatibles avec la révision actuelle.')
        for key,fn,label in [('annex26result',annex26_current,'Reconnexion V26'),('result27',current27,'Bilan sédimentaire V27'),('result28',current28,'Évaluation V28')]:
            valid=fn(state);add(label,'OK' if valid else ('À recalculer' if state.get(key) else 'À calculer'),'Résultat compatible ; interprétation exploratoire.' if valid else 'Aucun résultat actuel compatible.')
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

    sed=sed18_current(tr,p,state)
    if sed:
        rows=sed[3][0];rows=rows[rows.Q_amont==p['Q']];f=heading('Sédiments | Diagnostic V18',f'Q amont = {p["Q"]:g} m³/s · hydraulique V17');note(f,.87,f'{rows["État transport"].eq("OK").sum()}/{len(rows)} capacités calculables. Lois et réglages par section : voir Excel et JSON.');graph(f,[.14,.54,.72,.24],rows,'Shields D50 / seuil',1);graph(f,[.14,.23,.72,.24],rows,'Puissance spécifique (W/m²)');note(f,.16,SED18_LIMITS);pdf.savefig(f)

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
    advanced=current17(tr,p,state);sed=sed18_current(tr,p,state)
    if advanced:frames.append(('hydraulique_v17',advanced[2]))
    if sed:frames.append(('sediments_v18',sed[3][0]))
    for module,frame in frames:
        for row in json.loads(frame.to_json(orient='records')):
            r=pos[row['Section']]; props=dict(row,module=module,debit_m3s=row.get('Débit local (m³/s)',row.get('Débit (m³/s)',p['Q'])),axe_fictif=data['fictif'],source_axe=data['source'],version=VERSION)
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
    fig.update_layout(map=m,height=720,margin=dict(t=10,b=10,l=0,r=0),legend=dict(orientation='h',y=1.03));return fig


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
            file=guarded_upload16(st,'Axe GeoJSON, KML ou CSV',type=['geojson','json','kml','csv'],key='gis15file');crs=st.selectbox('Référentiel du CSV',['EPSG:4326','EPSG:2154'],key='gis15crs')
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
        st.download_button('Modèle CSV des positions',pd.DataFrame(data['positions']).to_csv(index=False),'positions_sections.csv','text/csv'); f=guarded_upload16(st,'Importer positions CSV',type='csv',key='gis15positions'+str(rev)); base=pd.DataFrame(data['positions'])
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
    chart21(st,gis_map(data,sections,style,stations),width='stretch',key='gis15map');st.caption('Fonds externes soumis à disponibilité ; choisir « Sans fond » si nécessaire. Les positions et traits ne représentent pas une zone inondable.')
    st.subheader('3 · Transférer les chaînages vers le modèle')
    tol=st.number_input('Distance maximale de projection sur l’axe (m)',0.,1000.,10.,key='gis15tol');confirm=st.checkbox('Je confirme les positions, l’ordre amont → aval et souhaite remplacer les PK du tronçon',key='gis15confirm'+str(rev))
    if st.button('Appliquer les chaînages calculés',disabled=not confirm,type='primary',key='gis15apply'):
        try:
            checked=gis_apply_pk(data,sections,tol); changed=commit_troncon_edit(state,checked)
            if changed:state.pop('hm13result',None);st.rerun()
            else:st.info('Chaînages déjà identiques.')
        except Exception as e:st.error(str(e))
    st.caption('Cette opération invalide les résultats longitudinaux et nécessite de reconfirmer les repères du tronçon. Les altitudes et les pentes locales ne sont pas modifiées.')
    st.subheader('4 · Exporter vers QGIS');st.download_button('GeoJSON WGS84 (axe, sections, positions)',gis_geojson(data,sections),'fluviorestore_sig.geojson','application/geo+json');st.download_button('Table des positions et PK CSV',tab.to_csv(index=False),'fluviorestore_positions.csv','text/csv')
    payload,count=gis_results(data,p,state)
    if count:st.download_button('Résultats compatibles géoréférencés (GeoJSON)',payload,'fluviorestore_resultats_sig.geojson','application/geo+json')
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



# --- V16 : robustesse de l'interface et outils partagés ---
UPLOAD_LIMIT16=12_000_000

def guarded_upload16(st,label,*args,**kwargs):
    kwargs.setdefault('help','Limite exacte : 12 000 000 octets (12 Mo décimaux). La limite technique du sélecteur peut être exprimée en MiB ; le contrôle métier reste prioritaire.')
    import inspect
    if 'max_upload_size' in inspect.signature(st.file_uploader).parameters:kwargs.setdefault('max_upload_size',12)
    f=st.file_uploader(label+' · 12 Mo max.',*args,**kwargs)
    if f is not None and f.size>UPLOAD_LIMIT16:
        st.error('Fichier trop volumineux : 12 Mo maximum avant analyse.')
        return None
    return f


def daily_audit16(frame):
    dates=pd.to_datetime(frame['date'],errors='coerce').dt.normalize()
    q=pd.to_numeric(frame['Q'],errors='coerce')
    bad_date=dates.isna(); bad_q=(~np.isfinite(q)) & ~bad_date
    negative=(q<0)&~bad_date&~bad_q
    valid=~(bad_date|bad_q|negative)
    good=pd.DataFrame({'date':dates[valid],'Q':q[valid]})
    contradictory=good.groupby('date').Q.nunique().gt(1)
    return {'Lignes lues':len(frame),'Dates invalides':int(bad_date.sum()),'Débits non numériques ou non finis':int(bad_q.sum()),'Débits négatifs':int(negative.sum()),'Doublons identiques':int(good.duplicated().sum()),'Dates contradictoires':int(contradictory.sum()),'Jours uniques valides':int(good.date.nunique()-contradictory.sum())}


def move_point16(s,index,x,z):
    if not 0<=index<len(s.x):raise ValueError('Point inconnu.')
    xx=list(s.x);zz=list(s.z);xx[index]=float(x);zz[index]=float(z)
    return rebuild_profile(s,xx,zz,source='Scénario V16 – ajustement d’un point')


def undo_edit16(state):
    previous,detail=state['steps'].pop()
    state.setdefault('redo16',[]).append((state['draft'],detail))
    state['draft']=previous;state['serial']+=1


def redo_edit16(state):
    next_profile,detail=state['redo16'].pop()
    state['steps'].append((state['draft'],detail));state['draft']=next_profile;state['serial']+=1


def create_project16(name,Q,d50,tc,mode,count=5,length=400.):
    p={'nom':'Projet sans titre','Q':20.,'d50':20.,'tc':.045,'avant':default_profile(),'apres':default_profile(True)}
    for k,v in zip(('nom','Q','d50','tc'),(name,Q,d50,tc)):set_project_parameter(p,k,v)
    if mode=='section':return p,{}
    if mode=='troncon':
        sections=generate_troncon(p['avant'],p['apres'],count,0.,length,100.,100.,.001,.001)
        return p,{'troncon11':dict(sections=sections,source='Géométries fictives générées par l’assistant',reference='Repère fictif commun (m)',aligned=True)}
    raise ValueError('Type de projet inconnu.')


def reset_project16(state,p,new_state):
    # Preserve navigation and user preference; remove old project-specific widgets/results.
    keep={'hr_page','hr16_mode','fr20_language'}
    rev=int(state.get('rev6',0))+1
    # This function is called from a widget callback, before the next render.
    for k in list(state.keys()):
        if k not in keep:state.pop(k,None)
    state.update(new_state);state['project6']=p;state['rev6']=rev
    state['hr_page']='Tronçon V11' if 'troncon11' in new_state else 'Projet et topographie'


def all_tests16():
    return pd.concat([validation()[['Test','Réussi']],topo_tests()[['Test','Réussi']],v6_tests(),v7_tests(),v8_tests(),v9_tests(),v10_tests(),v11_tests(),v12_tests(),v121_tests(),v122_tests(),v13_tests(),v14_tests(),v15_tests(),v16_tests()],ignore_index=True)


def v16_tests():
    rows=[]
    def check(n,v):rows.append({'Test':'V16 : '+n,'Réussi':bool(v)})
    p,state=create_project16('  Test  ',20,20,.045,'section');a,b=p['avant'],p['apres']
    check('assistant section',p['nom']=='Test' and not state)
    p2,state2=create_project16('Tronçon',40,30,.05,'troncon',6,500.)
    check('assistant tronçon',len(state2['troncon11']['sections'])==6 and state2['troncon11']['sections'][-1]['pk_m']==500 and p2['Q']==40)
    restored,rs=read_workspace(workspace_bytes(p2,state2));check('sauvegarde assistant',restored==p2 and len(rs['troncon11']['sections'])==6)
    old={'project6':p,'rev6':5,'mc9':'ancien','hr16_mode':'Expert'};reset_project16(old,p2,state2);check('nouveau projet sans résidus',old['rev6']==6 and 'mc9' not in old and old['hr16_mode']=='Expert')
    ed={'draft':b,'steps':[(a,'test')],'serial':0};undo_edit16(ed);check('annuler',ed['draft']==a and not ed['steps']);redo_edit16(ed);check('rétablir',ed['draft']==b and ed['steps']==[(a,'test')])
    r=reach_result(a,20,20,.045);before=cached_reach_result16.cache_info().hits;r['Vitesse moyenne (m/s)']=-999;rr=reach_result(a,20,20,.045);check('cache isolé des mutations',rr['Vitesse moyenne (m/s)']>0 and cached_reach_result16.cache_info().hits>before)
    check('cache sensible au débit',reach_result(a,21,20,.045)!=rr)
    idx=0;moved=move_point16(a,idx,a.x[idx],a.z[idx]+.1);check('ajustement ponctuel',np.isclose(moved.z[0],a.z[0]+.1) and moved.x==a.x)
    try:move_point16(a,0,a.x[1],a.z[0]);invalid=False
    except ValueError:invalid=True
    check('refus abscisses non croissantes',invalid)
    frame=pd.DataFrame({'date':['2024-01-01','2024-01-01','2024-01-02','bad','2024-01-03','2024-01-04','2024-01-04'],'Q':[2,2,-1,3,'bad',4,5]});audit=daily_audit16(frame)
    check('bilan import',audit=={'Lignes lues':7,'Dates invalides':1,'Débits non numériques ou non finis':1,'Débits négatifs':1,'Doublons identiques':1,'Dates contradictoires':1,'Jours uniques valides':1})
    dd=pd.DataFrame({'date':['2024-01-01','2024-01-02'],'Q':[0,20]});prog=[];check('progression hydrologie',common_daily(dd,a,b,20,.045,progress=prog.append).equals(common_daily(dd,a,b,20,.045)) and prog[-1]==1)
    prog=[];check('progression Monte-Carlo',monte_carlo(p,3,progress=prog.append).equals(monte_carlo(p,3)) and prog[-1]==1)
    return pd.DataFrame(rows)


# --- V17 : pas standards avancés (module indépendant du solveur historique) ---
LIMITS17 = ('Calcul exploratoire 1D permanent fluvial. Le coefficient alpha est calculé par panneau. '
    'Les apports latéraux sont répartis sur le bief et décrits par leur charge totale imposée ; '
    'bilan de puissance mécanique approché avec débit moyen pour les pertes. Pas de résolution de la quantité de mouvement '
    'au confluent, de ressaut, d’ouvrage ni de crue transitoire. Le Froude global et la dérivée de charge sont des filtres, '
    'pas une preuve de régime dans chaque panneau. Les résultats V17 ne remplacent pas automatiquement ceux des modules V12/V13.')


def zones17(s,zones=()):
    """Zones disjointes (x début, x fin, Manning), remplaçant les n locaux."""
    zones=tuple(sorted(tuple(map(float,z)) for z in zones))
    if len(zones)>20:raise ValueError('20 zones personnalisées maximum par profil.')
    last=s.x[0]
    for a,b,n in zones:
        if not np.isfinite([a,b,n]).all() or not last<=a<b<=s.x[-1] or not .01<=n<=.3:
            raise ValueError('Zones disjointes, contenues dans le profil ; Manning entre 0,01 et 0,30.')
        last=b
    return zones


@lru_cache(maxsize=256)
def panels17(s,zones):
    zones=zones17(s,zones)
    if not zones:return s,tuple(v for group in panel_indices(s) for v in group)
    x=np.unique(np.r_[s.x,[v for a,b,n in zones for v in (a,b)]])
    z=np.interp(x,s.x,s.z);s=replace(s,x=tuple(x),z=tuple(z))
    out=[]
    for group in panel_indices(s):
        for i,j,n in group:
            cuts=sorted({i,j}|{int(np.searchsorted(x,v)) for a,b,_ in zones for v in (a,b) if x[i]<v<x[j]})
            for k,l in zip(cuts,cuts[1:]):
                mid=(x[k]+x[l])/2
                nn=next((v for a,b,v in zones if a<=mid<b),n)
                out.append((k,l,nn))
    return s,tuple(out)


def state17(s,h,Q,zones=(),factor=1.,weighted=True):
    low,high,_,_=topo_levels(s)
    if not np.isfinite([h,Q,factor]).all() or not low<h<high or Q<=0 or factor<=0:raise ValueError('Cote, débit ou facteur hors domaine.')
    geom,panels=panels17(s,tuple(zones));a,p,t=segment_geometry(geom,h)
    parts=[]
    for i,j,n in panels:
        A,P,T=float(a[i:j].sum()),float(p[i:j].sum()),float(t[i:j].sum())
        if A>0 and P>0:parts.append((A,T,A*(A/P)**(2/3)/(n*factor)))
    A,T,K=map(sum,zip(*parts)) if parts else (0.,0.,0.)
    if min(A,T,K)<=1e-14:raise ValueError('Section active insuffisante.')
    V=Q/A; flows=[Q*k/K for _,_,k in parts]
    alpha=max(1.,sum(q**3/a**2 for q,(a,t,k) in zip(flows,parts))/(Q*V**2)) if weighted else 1.
    vh=alpha*V**2/(2*G);sf=(Q/K)**2;fr=V/np.sqrt(G*A/T)
    if not np.isfinite([alpha,vh,sf,fr]).all():raise ValueError('État non fini.')
    return dict(h=float(h),Q=float(Q),depth=h-low,A=A,T=T,K=K,V=V,alpha=alpha,vh=vh,sf=sf,fr=fr,E=h+vh,mass=sum(flows)-Q)


def roots17(s,fun,accept):
    low,high,_,_=topo_levels(s);levels=np.unique(np.r_[low,np.asarray(s.z)[(np.asarray(s.z)>low)&(np.asarray(s.z)<high)],high]);roots=[]
    def f(h):
        try:return float(fun(float(h)))
        except (ValueError,OverflowError,ZeroDivisionError):return np.nan
    def add(h):
        if np.isfinite(f(h)) and abs(f(h))<1e-6 and accept(float(h)):roots.append(float(h))
    for h in levels[1:-1]:add(h)
    for a,b in zip(levels,levels[1:]):
        lo=np.nextafter(a,b);hi=np.nextafter(b,a)
        if hi<=lo:continue
        xs=np.unique(np.r_[np.linspace(lo,hi,13),a+(b-a)*np.array([.00001,.001,.01,.99,.999,.99999])]);ys=[f(h) for h in xs]
        for x,y in zip(xs,ys):
            if np.isfinite(y) and abs(y)<1e-9:add(x)
        for l,r,fl,fr in zip(xs,xs[1:],ys,ys[1:]):
            if not np.isfinite([fl,fr]).all() or fl==0 or fr==0 or np.sign(fl)==np.sign(fr):continue
            try:add(brentq(f,l,r,xtol=1e-11))
            except (ValueError,RuntimeError):pass
    unique=[]
    for h in sorted(roots):
        if not unique or abs(h-unique[-1])>1e-6:unique.append(h)
    if len(unique)!=1:raise ValueError('Aucune solution admissible détectée.' if not unique else 'Plusieurs solutions admissibles : résultat ambigu.')
    return unique[0]


def subcritical17(s,r,zones,factor,weighted):
    if r['fr']>=.98:return False
    h=r['h'];geom,_=panels17(s,tuple(zones));levels=np.unique(geom.z)
    # At exact geometry events use right and left derivatives separately; no derivative across a jump.
    step=max(1e-7,1e-5*r['depth']);slopes=[]
    for sign in (-1,1):
        dist=(levels-h)*sign;dist=dist[dist>1e-9]
        if not len(dist):continue
        d=min(step,float(dist.min())/4)
        try:
            v1=state17(s,h+sign*d,r['Q'],zones,factor,weighted);v2=state17(s,h+sign*d/2,r['Q'],zones,factor,weighted)
            slopes.append((v1['E']-v2['E'])/(sign*d/2))
        except ValueError:return False
    return bool(slopes and min(slopes)>0.02)


def rating17(points,Q):
    a=np.asarray(points,float)
    if a.ndim!=2 or a.shape[1]!=2 or not 2<=len(a)<=100 or not np.isfinite(a).all() or (a[:,0]<=0).any() or (np.diff(a[:,0])<=0).any() or (np.diff(a[:,1])<0).any():
        raise ValueError('Tarage : 2 à 100 couples Q,cote, Q positifs croissants et cotes non décroissantes.')
    if not a[0,0]<=Q<=a[-1,0]:raise ValueError('Débit aval hors courbe de tarage : extrapolation interdite.')
    return float(np.interp(Q,a[:,0],a[:,1]))


def balance17(up,down,L,cc,ce,inflow_head=None,mix=0.):
    qu,qd=up['Q'],down['Q'];ql=qd-qu;qm=(qu+qd)/2
    if ql < -1e-8:raise ValueError('Les prélèvements ne sont pas pris en charge dans V17.')
    hf,ht=gvf_losses(up,down,L,cc,ce)
    if ql>1e-8 and (inflow_head is None or not np.isfinite(inflow_head)):raise ValueError('Charge totale de l’apport requise.')
    if ql<=1e-8:ql=0.;mix=0.
    # Divide energy flux balance by mean discharge, using the downstream energy as datum.
    res=(qu*((up['h']-down['h'])+(up['vh']-down['vh']))+(ql*(inflow_head-down['E']) if ql else 0.))/qm-hf-ht-mix
    return res,hf,ht,mix


def config17(sections,settings):
    ss=validate_troncon(sections);names=[x['section'] for x in ss]
    mode=settings.get('mode','normal');cc=float(settings.get('cc',.1));ce=float(settings.get('ce',.3))
    if mode not in ('normal','cote','tarage') or not (0<=cc<=1 and 0<=ce<=1):raise ValueError('Condition aval ou coefficients invalides.')
    stage=float(settings.get('stage',0.));factor=float(settings.get('factor',1.))
    if not np.isfinite([stage,factor]).all() or not .2<=factor<=3:raise ValueError('Cote ou multiplicateur de Manning invalide.')
    inflows=settings.get('inflows',{});out={}
    if set(inflows)-set(names[1:]):raise ValueError('Un apport est associé à une section aval inconnue.')
    for name,value in inflows.items():
        q,h,m=map(float,value)
        if not np.isfinite([q,h,m]).all() or q<0 or m<0 or m>10:raise ValueError('Apport ou perte de mélange invalide.')
        out[name]=(q,h,m)
    zones=settings.get('zones',{});zz={}
    for key,v in zones.items():
        name,which=key.rsplit('|',1)
        if name not in names or which not in ('avant','apres'):raise ValueError('Zone de rugosité sans section correspondante.')
        zz[key]=zones17(ss[names.index(name)][which],v)
    rating=settings.get('rating',[])
    if mode=='tarage':rating17(rating,float(rating[0][0]) if rating else 0.)
    return dict(mode=mode,cc=cc,ce=ce,stage=stage,factor=factor,weighted=bool(settings.get('weighted',True)),inflows=out,zones=zz,rating=rating)


def profile17(sections,which,Q,settings):
    ss=validate_troncon(sections);cfg=config17(ss,settings);factor=cfg['factor'];weighted=cfg['weighted'];qs=[];q=float(Q)
    if not np.isfinite(q) or q<=0:raise ValueError('Débit amont strictement positif.')
    for item in ss:
        q+=cfg['inflows'].get(item['section'],(0.,0.,0.))[0];qs.append(q)
    rows=[];down=None;nextitem=None
    fields=GVF_FIELDS+['Alpha','Débit (m³/s)','Apport amont (m³/s)','Perte mélange vers aval (m)','Résidu débit panneaux (m³/s)']
    for i in reversed(range(len(ss))):
        item=ss[i];s=item[which];name=item['section'];q=qs[i];zones=cfg['zones'].get(name+'|'+which,());row={'Section':name,'PK (m)':item['pk_m'],'Scénario':'Avant' if which=='avant' else 'Après','Fond min. (m)':min(s.z),'État':'OK',**{k:np.nan for k in fields}}
        row['Débit (m³/s)']=q;row['Apport amont (m³/s)']=cfg['inflows'].get(name,(0,0,0))[0]
        def at(h):return state17(s,h,q,zones,factor,weighted)
        def admissible(h):
            try:return subcritical17(s,at(h),zones,factor,weighted)
            except ValueError:return False
        try:
            if i==len(ss)-1:
                h=roots17(panels17(s,tuple(zones))[0],lambda h:at(h)['K']*np.sqrt(s.I)-q,admissible) if cfg['mode']=='normal' else (rating17(cfg['rating'],q) if cfg['mode']=='tarage' else cfg['stage'])
                r=at(h)
                if not admissible(h):raise ValueError('Condition aval critique ou non admissible.')
                hf=ht=res=mix=np.nan
            else:
                if down is None:raise ValueError('Non calculé : échec aval.')
                L=nextitem['pk_m']-item['pk_m'];_,head,mix=cfg['inflows'].get(nextitem['section'],(0.,0.,0.))
                def bal(h):return balance17(at(h),down,L,cfg['cc'],cfg['ce'],head,mix)
                h=roots17(panels17(s,tuple(zones))[0],lambda h:bal(h)[0],admissible);r=at(h);res,hf,ht,mix=bal(h)
            row.update(dict(zip(GVF_FIELDS,[r['h'],r['depth'],r['E'],r['V'],r['A'],r['T'],r['fr'],r['sf'],hf,ht,res])))
            row.update({'Alpha':r['alpha'],'Perte mélange vers aval (m)':mix,'Résidu débit panneaux (m³/s)':r['mass']});down=r
        except (ValueError,TypeError) as e:row['État']=str(e);down=None
        rows.append(row);nextitem=item
    return pd.DataFrame(rows[::-1])


def compare17(data,Q,settings):
    if not data.get('aligned') or not str(data.get('reference','')).strip():raise ValueError('Confirmer le référentiel vertical commun dans Tronçon fluvial.')
    return pd.concat([profile17(data['sections'],w,Q,settings) for w in ('avant','apres')],ignore_index=True)


def signature17(data,p,cfg):
    return hashlib.sha256(json.dumps([troncon_signature(data,p),cfg],sort_keys=True,allow_nan=False).encode()).hexdigest()


def convergence17(data,Q,cfg,which):
    ss=validate_troncon(data['sections'])
    if len(ss)<4:raise ValueError('Au moins quatre sections nécessaires.')
    if any(v[0]>0 for v in cfg['inflows'].values()):raise ValueError('Test de retrait de sections limité au débit constant.')
    coarse=ss[::2];coarse=coarse if coarse[-1]==ss[-1] else coarse+[ss[-1]]
    names={x['section'] for x in coarse};cfg2={**cfg,'inflows':{},'zones':{k:v for k,v in cfg['zones'].items() if k.rsplit('|',1)[0] in names}}
    a=profile17(ss,which,Q,cfg).set_index('Section');b=profile17(coarse,which,Q,cfg2).set_index('Section')
    f=pd.DataFrame({'PK (m)':b['PK (m)'],'Complet (m)':a.loc[b.index,'Cote eau (m)'],'Espacé (m)':b['Cote eau (m)']});f['Écart (m)']=f['Espacé (m)']-f['Complet (m)'];return f.reset_index()


def calibrate17(data,Q,cfg,which,obs,lo=.7,hi=1.3,steps=7):
    # Fit one common roughness multiplier on known sections, hold out other locations.
    d=obs[['section','cote','usage']].copy();d['cote']=pd.to_numeric(d.cote,errors='raise');names={i['section'] for i in data['sections']}
    if len(d)<3 or len(d)>30 or d.section.duplicated().any() or not set(d.section)<=names or not set(d.usage)<= {'calage','controle'} or sum(d.usage=='calage')<2 or sum(d.usage=='controle')<1 or not np.isfinite(d.cote).all():raise ValueError('Mesures uniques par section : ≥2 calage, ≥1 controle, cotes finies.')
    if not .2<=lo<hi<=3 or not 3<=steps<=15:raise ValueError('Grille de multiplicateurs invalide.')
    def prediction(f):
        a=profile17(data['sections'],which,Q,{**cfg,'factor':float(f)}).set_index('Section');return d.section.map(a['Cote eau (m)']).to_numpy(float)
    fit=d.usage.to_numpy()=='calage';scores=[];preds=[]
    for f in np.linspace(lo,hi,steps):
        pred=prediction(f);preds.append(pred);scores.append(float(np.sqrt(np.mean((pred[fit]-d.cote.to_numpy()[fit])**2))) if np.isfinite(pred[fit]).all() else np.inf)
    if not np.isfinite(scores).any():raise ValueError('Aucun facteur ne résout toutes les sections de calage.')
    i=int(np.argmin(scores));d['calcul']=preds[i];d['residu']=d.calcul-d.cote
    return float(np.linspace(lo,hi,steps)[i]),d,pd.DataFrame({'facteur':np.linspace(lo,hi,steps),'RMSE calage (m)':np.where(np.isfinite(scores),scores,np.nan)})


def v17_tests():
    rows=[]
    def check(n,v):rows.append({'Test':'V17 : '+n,'Réussi':bool(v)})
    s=default_profile(True);h=2.2;Q=20.;a=state17(s,h,Q);b=gvf_state(s,h,Q);u=state17(s,h,Q,weighted=False)
    check('alpha >= 1',a['alpha']>=1);check('alpha composé > 1',a['alpha']>1.01);check('alpha 1 reproduit V12',np.isclose(u['E'],b['E']) and np.isclose(u['sf'],b['sf']));check('somme des débits',abs(a['mass'])<1e-10)
    x=state17(s,h,Q,((s.left,s.right,.06),));check('rugosité personnalisée',x['K']<a['K'] and np.isclose(x['A'],a['A']));check('facteur de rugosité',np.isclose(state17(s,h,Q,factor=1.2)['sf'],a['sf']*1.2**2))
    check('tarage interpolé',rating17([(10,100),(30,102)],20)==101)
    try:rating17([(10,100),(30,102)],40);check('tarage sans extrapolation',False)
    except ValueError:check('tarage sans extrapolation',True)
    try:zones17(s,[(s.left,0,.03),(-1,s.right,.04)]);check('zones chevauchantes refusées',False)
    except ValueError:check('zones chevauchantes refusées',True)
    data={'sections':demo_troncon(),'aligned':True,'reference':'fictif','source':'test'};cfg=config17(data['sections'],{'mode':'cote','stage':101.7});r=compare17(data,20,cfg)
    check('démonstration complète',len(r)==10 and (r['État']=='OK').all());check('résidu énergie',r['Résidu énergie (m)'].abs().max()<1e-6);check('condition commune aval',np.allclose(r.groupby('Scénario')['Cote eau (m)'].last(),101.7))
    old=gvf_profile(data['sections'],'avant',20,'cote',101.7);new=profile17(data['sections'],'avant',20,{**cfg,'weighted':False});check('régression V12 sans alpha',np.allclose(old['Cote eau (m)'],new['Cote eau (m)'],atol=1e-6))
    rt=profile17(data['sections'],'avant',20,{**cfg,'mode':'tarage','rating':[(10,101.5),(30,101.9)]});check('condition tarage',np.allclose(rt['Cote eau (m)'],new['Cote eau (m)'],atol=.1) and np.isclose(rt['Cote eau (m)'].iloc[-1],101.7))
    inf={**cfg,'inflows':{'P03':(2.,101.85,.01)}};v=profile17(data['sections'],'avant',20,inf);check('débits cumulés',np.allclose(v['Débit (m³/s)'],[20,20,22,22,22]));check('apport bilan énergétique',v['État'].eq('OK').all() and v['Résidu énergie (m)'].abs().max()<1e-6)
    conv=convergence17(data,20,cfg,'avant');check('comparaison maillage espacé',len(conv)==3 and np.isclose(conv['Écart (m)'].iloc[-1],0))
    obs=profile17(data['sections'],'avant',20,{**cfg,'factor':1.2});df=pd.DataFrame({'section':obs.Section[:3],'cote':obs['Cote eau (m)'][:3],'usage':['calage','calage','controle']});f,d,_=calibrate17(data,20,cfg,'avant',df,.8,1.2,3);check('calage synthétique',np.isclose(f,1.2) and d.residu.abs().max()<1e-6)
    return pd.DataFrame(rows)


def all_tests17():
    return pd.concat([all_tests16(),v17_tests()],ignore_index=True)

# --- V18 : transport potentiel, sollicitation et diversité hydraulique ---
SED18_LIMITS = ('Capacités potentielles de transport sur fond fixe, pour matériau non cohésif et largeur active du lit mineur. '
    'Contrainte moyenne par panneau, fraction de frottement granulaire fournie par l’utilisateur (pas de séparation physique des traînées), '
    'D50 représentatif et pas de masquage/exposition ni de tri granulométrique. MPM/Wong-Parker : charriage de matériaux grossiers ; '
    'Engelund-Hansen : charge totale de sable relativement uniforme. Ne jamais additionner ou comparer directement ces deux types de charge. '
    'Les gradients de capacité ne sont pas un bilan solide réel : aucun apport solide, stockage, érosion, dépôt ni évolution du fond n’est résolu. '
    'Les classes profondeur-vitesse sont descriptives, pas des faciès morphologiques observés ni des habitats biologiquement validés. '
    'Les seuils en débit sont encadrés par les débits simulés, sans interpolation ni extrapolation.')
SED18_REF_MPM='https://www.hec.usace.army.mil/confluence/rasdocs/rassed1d/1d-sediment-transport-technical-reference-manual/computing-transport-capacity/sediment-transport-potential-functions/meyer-peter-mueller'
SED18_REF_EH='https://www.hec.usace.army.mil/confluence/rasdocs/rassed1d/1d-sediment-transport-technical-reference-manual/computing-transport-capacity/sediment-transport-potential-functions/engelund-hansen'
SED18_COLS=['Section','Scénario',*HM_GRAINS,'rho_s','theta_c','fraction_grains','loi','non_cohesif']
SED18_METRICS=['Capacité (kg/s)','Shields D50 / seuil','Contrainte granulaire (Pa)','Puissance spécifique (W/m²)','Débit majeur (%)','Surface dans les plages (%)','CV vitesse panneaux','Largeur / profondeur moyenne']


def sed18_defaults(sections,p):
    g=hm_grains(sections,p['d50']);g['rho_s']=2650.;g['theta_c']=p['tc'];g['fraction_grains']=1.;g['loi']='MPM-WP';g['non_cohesif']=False
    return g[SED18_COLS]


def sed18_config(sections,frame,ranges):
    if not set(SED18_COLS)<=set(frame.columns):raise ValueError('Paramètres sédimentaires incomplets.')
    g=frame[SED18_COLS].copy();hm_validate_grains(sections,g)
    nums=HM_GRAINS+['rho_s','theta_c','fraction_grains'];g[nums]=g[nums].apply(pd.to_numeric,errors='raise');a=g[nums].to_numpy(float)
    if not np.isfinite(a).all() or not g.rho_s.between(1000.01,5000).all() or not g.theta_c.between(.001,.5).all() or not g.fraction_grains.between(0,1).all():raise ValueError('Masse volumique, seuil ou fraction de frottement granulaire invalides.')
    if not g.loi.isin(['MPM','MPM-WP','EH','Aucune']).all() or not all(isinstance(v,(bool,np.bool_)) for v in g.non_cohesif):raise ValueError('Loi ou confirmation du matériau invalide.')
    dmin,dmax,vmin,vmax=map(float,ranges);hm_settings((2650,.045,dmin,dmax,vmin,vmax))
    return g.sort_values(['Section','Scénario']).reset_index(drop=True),(dmin,dmax,vmin,vmax)


def sediment_curve18(frame):
    """Log-linear interpolation of cumulative passing curve, no extrapolation."""
    d=frame[['diametre_mm','passant_pct']].apply(pd.to_numeric,errors='raise').sort_values('diametre_mm');x=d.diametre_mm.to_numpy();y=d.passant_pct.to_numpy()
    if not 3<=len(d)<=200 or not np.isfinite([x,y]).all() or np.any(x<=0) or np.any(np.diff(x)<=0) or np.any(np.diff(y)<=0) or y[0]<0 or y[-1]>100 or y[0]>16 or y[-1]<84:raise ValueError('3 à 200 diamètres positifs strictement croissants, passants strictement croissants dans [0,100], couvrant 16 à 84 %.')
    return np.exp(np.interp([16,50,84],y,np.log(x)))


def capacity18(law,d16,d50,d84,rhos,tau,v,width,confirmed):
    """Mass capacity kg/s, grain sizes mm; empirical domain screening, not validation."""
    if not np.isfinite([d16,d50,d84,rhos,tau,v,width]).all() or not 0<d16<=d50<=d84 or rhos<=RHO or min(tau,v,width)<0:raise ValueError('Variables de transport invalides.')
    if law=='Aucune':return np.nan,'Loi désactivée'
    if not confirmed:return np.nan,'Matériau non cohésif / fond compatible non confirmé'
    D=d50/1000.;R=rhos/RHO-1;theta=tau/((rhos-RHO)*G*D)
    if law in ('MPM','MPM-WP'):
        # Conservative screening for the representative gravel approximation, not the full original calibration domain.
        if not 2<=d50<=64:return np.nan,'MPM : D50 hors plage de sélection prudente 2–64 mm'
        c,crit=(8.,.047) if law=='MPM' else (3.97,.0495)
        q=c*max(theta-crit,0.)**1.5*np.sqrt(R*G*D**3)
    elif law=='EH':
        if not (.19<=d50<=.93 and d16>=.063 and d84<=2 and d84/d16<=4):return np.nan,'EH : sable quasi uniforme hors critères de sélection V18'
        q=.05*v*v*np.sqrt(D/(G*R))*theta**1.5
    else:raise ValueError('Loi inconnue.')
    return float(q*rhos*width),'OK'


def sed18_section(s,h,Q,zones,factor,weighted,grain,ranges):
    r=state17(s,h,Q,zones,factor,weighted);geom,panels=panels17(s,tuple(zones));a,per,t=segment_geometry(geom,h);x=np.asarray(geom.x);parts=[];minor=[];eligible=variance=major=0.;dmin,dmax,vmin,vmax=ranges
    for i,j,n in panels:
        A,P,T=map(float,(a[i:j].sum(),per[i:j].sum(),t[i:j].sum()))
        if min(A,P,T)<=0:continue
        K=A*(A/P)**(2/3)/(n*factor);q=Q*K/r['K'];v=q/A;depth=A/T;is_minor=geom.left<=(x[i]+x[j])/2<=geom.right
        tau=RHO*G*A/P*r['sf'];tg=tau*grain['fraction_grains'];ok=hm_depth_area(geom,h,range(i,j),dmin,dmax) if vmin<=v<=vmax else 0.
        # Nine hydraulic classes, based on the user thresholds, not field facies.
        label=('Peu profond' if depth<dmin else 'Intermédiaire' if depth<=dmax else 'Profond')+' / '+('Lent' if v<vmin else 'Intermédiaire' if v<=vmax else 'Rapide')
        eligible+=ok;variance+=A*(v-r['V'])**2
        if is_minor:minor.append((A,P,T,q,tg))
        else:major+=q
        parts.append({'Zone':'Lit mineur' if is_minor else 'Lit majeur','x début (m)':x[i],'x fin (m)':x[j],'Section active (m²)':A,'Largeur (m)':T,'Débit (m³/s)':q,'Vitesse (m/s)':v,'Profondeur moyenne (m)':depth,'Contrainte granulaire (Pa)':tg,'Classe hydraulique':label,'Surface dans les plages (m²)':ok})
    if not minor:raise ValueError('Lit mineur actif insuffisant.')
    am,pm,tm,qm,_=map(sum,zip(*minor));tau=RHO*G*am/pm*r['sf']*grain['fraction_grains'];rho=grain['rho_s'];tc=grain['theta_c'];critical=tau/((rho-RHO)*G*tc)*1000
    # Aggregate representative minor channel capacity, consistent width/mean velocity.
    cap,status=capacity18(grain['loi'],*(grain[k] for k in HM_GRAINS),rho,tau,qm/am,tm,grain['non_cohesif'])
    omega=RHO*G*Q*r['sf'];m={'État transport':status,'Loi':grain['loi'],'Type de charge':'Totale' if grain['loi']=='EH' else 'Charriage' if grain['loi'] in ('MPM','MPM-WP') else 'Aucune','Capacité (kg/s)':cap,'Contrainte granulaire (Pa)':tau,'Pente de frottement (m/m)':r['sf'],'Puissance totale (W/m)':omega,'Puissance spécifique (W/m²)':omega/r['T'],'Diamètre critique (mm)':critical,'Largeur mineure active (m)':tm,'Débit mineur (m³/s)':qm,'Vitesse mineure (m/s)':qm/am,'Débit majeur (%)':100*major/Q,'Surface dans les plages (%)':100*eligible/r['A'],'CV vitesse panneaux':np.sqrt(variance/r['A'])/r['V'],'Largeur / profondeur moyenne':r['T']**2/r['A'],'Résidu débit panneaux (m³/s)':sum(v['Débit (m³/s)'] for v in parts)-Q}
    if not grain['non_cohesif']:m['Diamètre critique (mm)']=np.nan
    for k in ('D16','D50','D84'):m['Shields '+k+' / seuil']=critical/grain[k+' (mm)'] if grain['non_cohesif'] else np.nan
    return m,parts


def current17(data,p,state):
    saved=state.get('result17');cfg=state.get('config17saved')
    try:
        if not data or not saved:return None
        if cfg and (cfg[0]!=reach_geometry_id(data) or saved[0]!=signature17(data,p,config17(data['sections'],cfg[1]))):return None
        return saved if saved[0]==signature17(data,p,saved[1]) else None
    except (ValueError,TypeError,KeyError,AttributeError):return None


def sed18_signature(data,p,advanced,grains,ranges):
    g,r=sed18_config(data['sections'],grains,ranges)
    return hashlib.sha256(json.dumps([signature17(data,p,advanced[1]),advanced[2].to_json(orient='split',double_precision=15),g.to_dict('records'),r],sort_keys=True,allow_nan=False).encode()).hexdigest()


def sed18_diagnostic(data,p,advanced,grains,ranges):
    ss=validate_troncon(data['sections']);grains,ranges=sed18_config(ss,grains,ranges);g=grains.set_index(['Section','Scénario']);cfg=advanced[1];rows=[];parts=[];hyd=advanced[2]
    for q0 in sorted(hyd.Q_amont.unique()):
        stage=hyd[hyd.Q_amont==q0].set_index(['Section','Scénario'])
        for item in ss:
            for w,name in [('avant','Avant'),('apres','Après')]:
                ident=(item['section'],name);rr=stage.loc[ident];grain=g.loc[ident];base={'Section':ident[0],'Scénario':name,'PK (m)':item['pk_m'],'Q_amont':q0,'Débit local (m³/s)':rr['Débit (m³/s)']};row={**base,'État':'OK','État transport':'Non calculé','Loi':grain.loi,'Type de charge':'Totale' if grain.loi=='EH' else 'Charriage' if grain.loi in ('MPM','MPM-WP') else 'Aucune',**{k:np.nan for k in SED18_METRICS+['Shields D16 / seuil','Shields D84 / seuil']}}
                try:
                    if rr['État']!='OK':raise ValueError('Hydraulique non résolue : '+str(rr['État']))
                    m,pp=sed18_section(item[w],float(rr['Cote eau (m)']),float(rr['Débit (m³/s)']),cfg['zones'].get(ident[0]+'|'+w,()),cfg['factor'],cfg['weighted'],grain,ranges)
                    if not np.isclose(m['Pente de frottement (m/m)'],rr['Pente de frottement (m/m)'],rtol=1e-8,atol=1e-12):raise ValueError('Incohérence avec le calcul V17.')
                    row.update(m);parts.extend({**base,**v} for v in pp)
                except (ValueError,KeyError,TypeError) as e:row['État']=str(e)
                rows.append(row)
    return pd.DataFrame(rows),pd.DataFrame(parts)


def sed18_thresholds(rows):
    out=[]
    for (sec,sc),d in rows.groupby(['Section','Scénario'],sort=False):
        d=d.sort_values('Q_amont');qs=d.Q_amont.to_numpy(float)
        for size in ('D16','D50','D84'):
            v=d['Shields '+size+' / seuil'].where(d['État']=='OK').to_numpy(float);above=np.flatnonzero(v>=1);lo=hi=np.nan
            if not len(above):status='Non atteint sur la grille' if np.isfinite(v).all() else 'Indéterminé (données ou états manquants)'
            else:
                i=above[0];hi=qs[i]
                if i==0:status='Atteint dès le premier débit testé'
                elif np.isfinite(v[:i]).all():lo=qs[i-1];status='Premier franchissement échantillonné'
                else:status='Atteint ; borne basse indéterminée'
            if np.any((v[:-1]>=1)&(v[1:]<1)):status+=' ; non monotone sur la grille'
            out.append({'Section':sec,'Scénario':sc,'Diamètre':size,'Q amont inférieur testé (m³/s)':lo,'Q amont atteint testé (m³/s)':hi,'Diagnostic':status})
    return pd.DataFrame(out)


def sed18_gradients(rows):
    out=[]
    for (q,sc),d in rows.groupby(['Q_amont','Scénario'],sort=False):
        records=d.sort_values('PK (m)').to_dict('records')
        for a,b in zip(records,records[1:]):
            good=a['État transport']==b['État transport']=='OK' and a['Loi']==b['Loi'];delta=b['Capacité (kg/s)']-a['Capacité (kg/s)'] if good else np.nan
            out.append({'Q_amont':q,'Scénario':sc,'Bief':a['Section']+' → '+b['Section'],'PK amont (m)':a['PK (m)'],'PK aval (m)':b['PK (m)'],'Loi':a['Loi'] if good else 'Non comparable','Variation capacité (kg/s)':delta,'Gradient capacité (kg/s/m)':delta/(b['PK (m)']-a['PK (m)']),'Lecture':'Capacité croissante' if good and delta>1e-9 else 'Capacité décroissante' if good and delta< -1e-9 else 'Capacité stable' if good else 'Non calculable'})
    return pd.DataFrame(out)


def sed18_paired(rows):
    a=rows[rows.Scénario=='Avant'].set_index(['Q_amont','Section']);b=rows[rows.Scénario=='Après'].set_index(['Q_amont','Section']);ok=a['État'].eq('OK')&b['État'].eq('OK');c=pd.DataFrame({'PK (m)':a['PK (m)'],'Hydraulique comparable':ok,'Transport comparable':ok&a['État transport'].eq('OK')&b['État transport'].eq('OK')&a.Loi.eq(b.Loi)})
    for k in SED18_METRICS:c[k+' · après − avant']=(b[k]-a[k]).where(c['Transport comparable'] if k=='Capacité (kg/s)' else ok)
    return c.reset_index()


def sed18_current(data,p,state):
    saved=state.get('result18');adv=current17(data,p,state)
    try:return saved if adv and saved and saved[0]==sed18_signature(data,p,adv,saved[1],saved[2]) else None
    except (ValueError,KeyError,TypeError):return None


def sed18_excel(saved):
    _,g,r,(rows,parts)=saved;buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine='openpyxl') as w:
        for name,f in [('Sections',rows),('Panneaux',parts),('Seuils de debit',sed18_thresholds(rows)),('Gradients',sed18_gradients(rows)),('Ecarts apparies',sed18_paired(rows)),('Granulometrie',g)]:f.to_excel(w,sheet_name=name,index=False)
        pd.DataFrame({'Paramètre':['Profondeur min m','Profondeur max m','Vitesse min m/s','Vitesse max m/s','Limites','Référence MPM','Référence EH'],'Valeur':[*r,SED18_LIMITS,SED18_REF_MPM,SED18_REF_EH]}).to_excel(w,sheet_name='Hypotheses',index=False)
    return buf.getvalue()


def v18_tests():
    checks=[]
    def ck(n,v):checks.append({'Test':'V18 : '+n,'Réussi':bool(v)})
    d=.02;rho=2650.;t=.1*(rho-RHO)*G*d;cap,status=capacity18('MPM-WP',10,20,40,rho,t,1,8,True);ck('Wong-Parker analytique',status=='OK' and np.isclose(cap,3.97*(.1-.0495)**1.5*np.sqrt(1.65*G*d**3)*rho*8));ck('MPM original',np.isclose(capacity18('MPM',10,20,40,rho,t,1,8,True)[0],8*(.1-.047)**1.5*np.sqrt(1.65*G*d**3)*rho*8));ck('charriage nul sous seuil',capacity18('MPM',10,20,40,rho,t*.1,1,8,True)[0]==0);ck('pas de capacité sans confirmation',np.isnan(capacity18('MPM',10,20,40,rho,t,1,8,False)[0]));ck('EH refus gravier',np.isnan(capacity18('EH',10,20,40,rho,t,1,8,True)[0]));tau=.2*(rho-RHO)*G*.0005;ck('EH analytique',np.isclose(capacity18('EH',.3,.5,.7,rho,tau,2,8,True)[0],.05*4*np.sqrt(.0005/(G*1.65))*.2**1.5*rho*8));ck('interpolation granulométrique',np.allclose(sediment_curve18(pd.DataFrame({'diametre_mm':[1,4,16],'passant_pct':[16,50,84]})),[1,4,16]));
    p=make_default_project18();data={'sections':demo_troncon(),'aligned':True,'reference':'fictif','source':'test'};cfg=config17(data['sections'],{'mode':'cote','stage':101.7,'inflows':{'P03':(2.,101.85,.01)},'zones':{'P01|avant':[(data['sections'][0]['avant'].left,data['sections'][0]['avant'].right,.04)]}});hyd=pd.concat([compare17(data,q,cfg).assign(Q_amont=q) for q in (10.,20.)],ignore_index=True);adv=(signature17(data,p,cfg),cfg,hyd);g=sed18_defaults(data['sections'],p);g['non_cohesif']=True;r=(.2,1.5,.2,1.);rows,parts=sed18_diagnostic(data,p,adv,g,r);saved=(sed18_signature(data,p,adv,g,r),g,r,(rows,parts));state={'result17':adv,'result18':saved}
    ck('20 états hydrauliques',len(rows)==20 and rows['État'].eq('OK').all());ck('débits latéraux transmis',rows.loc[(rows.Q_amont==20)&(rows.Section=='P03'),'Débit local (m³/s)'].eq(22).all());ck('conservation des débits panneaux',rows['Résidu débit panneaux (m³/s)'].abs().max()<1e-9);ck('fraction majeure bornée',rows['Débit majeur (%)'].between(0,100).all());ck('surface bornée',rows['Surface dans les plages (%)'].between(0,100).all());ck('frottement V17 transmis',np.allclose(rows.sort_values(['Q_amont','Section','Scénario'])['Pente de frottement (m/m)'],hyd.sort_values(['Q_amont','Section','Scénario'])['Pente de frottement (m/m)']));ck('gradient par bief',len(sed18_gradients(rows))==16);ck('comparaison appariée',len(sed18_paired(rows))==10);ck('seuils trois diamètres',len(sed18_thresholds(rows))==30);ck('signature valide',sed18_current(data,p,state) is not None);ck('débit modifié invalide',sed18_current(data,dict(p,Q=21),state) is None);ck('grille modifiée invalide',sed18_current(data,p,dict(state,result17=(adv[0],cfg,hyd.iloc[:10]))) is None);ck('classeur valide',zipfile.is_zipfile(io.BytesIO(sed18_excel(saved))));
    sample=pd.DataFrame({'Section':['A']*3,'Scénario':['Avant']*3,'Q_amont':[1,2,3],'État':['OK']*3,**{'Shields '+k+' / seuil':[.5,1.2,.9] for k in ('D16','D50','D84')}});th=sed18_thresholds(sample);ck('encadrement sans interpolation',th['Q amont inférieur testé (m³/s)'].eq(1).all() and th['Q amont atteint testé (m³/s)'].eq(2).all() and th.Diagnostic.str.contains('non monotone').all())
    return pd.DataFrame(checks)


def make_default_project18():
    return {'nom':'Test V18','Q':20.,'d50':20.,'tc':.045,'avant':default_profile(False),'apres':default_profile(True)}


def all_tests18():
    return pd.concat([all_tests17(),v18_tests()],ignore_index=True)

# --- V19 : vérification indépendante et confrontation aux références ---
VALID19_REF='https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/7.0/theoretical-basis-for-one-dimensional-and-two-dimensional-hydrodynamic-calculations/1d-steady-flow-water-surface-profiles/equations-for-basic-profile-calculations'
VALID19_LIMITS=('Vérification numérique sur chenal trapézoïdal fictif, non validation terrain. Les références externes sont fournies par l’utilisateur ; '
 'aucun calcul HEC-RAS n’est exécuté ici. Les débits amont, identifiants et scénarios sont appariés exactement ; aucun remplissage ni extrapolation. '
 'Comparer uniquement des états permanents correspondants, mêmes géométries, repère vertical, conditions limites et débits latéraux. '
 'Les points de calage et de condition limite, ainsi que la section aval par précaution, sont exclus des statistiques de contrôle. '
 'L’indépendance des observations doit être attestée par l’utilisateur ; un rapprochement entre deux modèles ne prouve pas l’exactitude terrain.')
VALID19_KEYS=['section','scenario','q_amont']
VALID19_COLS=VALID19_KEYS+['cote_m','usage']


def benchmark19():
    """Independent prismatic GVF ODE; analytic geometry, no calls to FluvioRestore geometry in reference."""
    from scipy.integrate import solve_ivp
    b,m,n,S,Q,L,z0=8.,1.,.03,.001,20.,800.,100.
    def ap(y):return b*y+m*y*y,b+2*y*np.sqrt(1+m*m),b+2*m*y
    def sf_fr(y):
        A,P,T=ap(y);return (n*Q/(A*(A/P)**(2/3)))**2,Q*Q*T/(G*A**3)
    yn=brentq(lambda y:sf_fr(y)[0]-S,.1,4.,xtol=1e-13)
    yout=yn+.6
    def rhs(x,y):
        sf,fr2=sf_fr(float(y[0]));return [(S-sf)/(1-fr2)]
    ode=solve_ivp(rhs,(L,0.),[yout],rtol=1e-11,atol=1e-12,dense_output=True,max_step=5.)
    if not ode.success:raise RuntimeError('Échec intégration de référence.')
    summary=[];details=[]
    for case,count,tol in [('Uniforme',5,1e-6),('Remous · grossier',5,.02),('Remous · fin',17,.002)]:
        items=[];xs=np.linspace(0,L,count);ref=np.full(count,yn) if case=='Uniforme' else ode.sol(xs)[0]
        for i,x in enumerate(xs):
            z=z0-S*x;s=make_profile([-10.,-8.,-4.,4.,8.,10.],[z+6,z+4,z,z,z+4,z+6],-8.,8.,n,n,n,S,'Référence trapézoïdale fictive')
            items.append(dict(section=f'B{i+1:02}',pk_m=float(x),avant=s,apres=s))
        cfg={'mode':'normal' if case=='Uniforme' else 'cote','stage':z0-S*L+yout,'cc':0.,'ce':0.,'weighted':False}
        r=profile17(items,'avant',Q,cfg);pred=r['Cote eau (m)'].to_numpy(float);target=z0-S*xs+ref;err=pred-target
        ok=r['État'].eq('OK').all() and np.isfinite(err).all();maxerr=float(np.max(np.abs(err))) if ok else np.nan
        summary.append({'Cas':case,'Sections':count,'Pas (m)':L/(count-1),'Erreur max (m)':maxerr,'RMSE (m)':float(np.sqrt(np.mean(err**2))) if ok else np.nan,'Tolérance (m)':tol,'Réussi':bool(ok and maxerr<=tol)})
        details.extend({'Cas':case,'PK (m)':x,'Référence (m)':t,'FluvioRestore (m)':v,'Résidu (m)':e,'État':st} for x,t,v,e,st in zip(xs,target,pred,err,r['État']))
    return pd.DataFrame(summary),pd.DataFrame(details)


def validate_reference19(frame):
    if not set(VALID19_COLS)<=set(frame.columns) or not 1<=len(frame)<=10000:raise ValueError('1 à 10 000 lignes ; colonnes requises : '+', '.join(VALID19_COLS))
    d=frame[VALID19_COLS].copy()
    if d.isna().any().any():raise ValueError('Référence incomplète : aucune valeur manquante admise.')
    for col in ['section','scenario','usage']:d[col]=d[col].astype(str).str.strip()
    d['scenario']=d.scenario.str.lower().replace({'après':'apres'});d['usage']=d.usage.str.lower()
    for col in ['q_amont','cote_m']:d[col]=pd.to_numeric(d[col],errors='raise').astype(float)
    if not np.isfinite(d[['q_amont','cote_m']]).all().all() or (d.q_amont<=0).any() or d.section.str.len().eq(0).any() or d.section.str.len().gt(120).any():raise ValueError('Identifiants, débits ou cotes invalides.')
    if not d.scenario.isin(['avant','apres']).all() or not d.usage.isin(['controle','calage','limite']).all():raise ValueError('scenario : avant/apres ; usage : controle/calage/limite.')
    if d.duplicated(VALID19_KEYS).any():raise ValueError('Doublons section/scénario/débit : fournir un état de référence unique pour chaque clé.')
    return d.reset_index(drop=True)


def reference_csv19(raw):
    if len(raw)>2_000_000:raise ValueError('CSV limité à 2 Mo.')
    return validate_reference19(pd.read_csv(io.BytesIO(raw),sep=None,engine='python',encoding='utf-8-sig',dtype={'section':str}))


def reference_template19(hyd):
    d=hyd[['Section','Scénario','Q_amont']].copy();d.columns=VALID19_KEYS;d['scenario']=d.scenario.map({'Avant':'avant','Après':'apres'});d['cote_m']='';d['usage']='controle';return d


def compare_reference19(hyd,ref,sections):
    ref=validate_reference19(ref);names=[x['section'] for x in validate_troncon(sections)];down=names[-1]
    h=hyd[['Section','Scénario','Q_amont','Cote eau (m)','État']].copy();h.columns=VALID19_KEYS+['modele_m','etat_modele'];h['scenario']=h.scenario.map({'Avant':'avant','Après':'apres'})
    d=ref.merge(h,on=VALID19_KEYS,how='left',validate='one_to_one',indicator=True)
    good=d['_merge'].eq('both')&d.etat_modele.eq('OK')&np.isfinite(d.modele_m)
    independent=d.usage.eq('controle')&d.section.ne(down)
    d['appariement']=np.select([d['_merge'].ne('both'),~good,~independent],['Non apparié','État hydraulique invalide','Exclu du contrôle'],default='Contrôle')
    d['residu_m']=(d.modele_m-d.cote_m).where(good);d=d.drop(columns='_merge')
    summaries=[]
    for label,group in [('Ensemble',d),*[(f'{sc} · Q={q:g}',v) for (sc,q),v in d.groupby(['scenario','q_amont'])]]:
        valid=group[group.appariement.eq('Contrôle')];e=valid.residu_m.to_numpy(float);count=int((group.usage.eq('controle')&group.section.ne(down)).sum())
        summaries.append({'Groupe':label,'Références':len(group),'Contrôles attendus':count,'Contrôles appariés':len(e),'Couverture (%)':100*len(e)/count if count else np.nan,'Biais (m)':e.mean() if len(e) else np.nan,'MAE (m)':np.abs(e).mean() if len(e) else np.nan,'RMSE (m)':np.sqrt(np.mean(e**2)) if len(e) else np.nan,'Max absolu (m)':np.abs(e).max() if len(e) else np.nan})
    return d,pd.DataFrame(summaries)


def signature19(adv,ref,meta):
    return hashlib.sha256(json.dumps([adv[0],adv[2].to_json(orient='split',double_precision=15),validate_reference19(ref).to_dict('records'),meta],sort_keys=True,allow_nan=False).encode()).hexdigest()


def current19(tr,p,state):
    adv=current17(tr,p,state);saved=state.get('result19')
    try:return saved if adv and saved and saved[0]==signature19(adv,saved[1],saved[2]) else None
    except (ValueError,TypeError,KeyError):return None


def validation_excel19(saved):
    _,ref,meta,(rows,stats)=saved;buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine='openpyxl') as w:
        ref.to_excel(w,sheet_name='References',index=False);rows.to_excel(w,sheet_name='Appariements',index=False);stats.to_excel(w,sheet_name='Statistiques',index=False)
        pd.DataFrame(list(meta.items())+[('Limites',VALID19_LIMITS),('Version',VERSION)],columns=['Paramètre','Valeur']).to_excel(w,sheet_name='Provenance',index=False)
    return buf.getvalue()


def v19_tests():
    checks=[]
    def ck(n,v):checks.append({'Test':'V19 : '+n,'Réussi':bool(v)})
    b,details=benchmark19();ck('hauteur normale indépendante',b.iloc[0]['Réussi']);ck('remous référence ODE grossier',b.iloc[1]['Réussi']);ck('remous référence ODE fin',b.iloc[2]['Réussi']);ck('convergence spatiale',b.iloc[2]['Erreur max (m)']<b.iloc[1]['Erreur max (m)'])
    tr={'sections':demo_troncon(),'aligned':True,'reference':'fictif','source':'test'};p=make_default_project18();cfg=config17(tr['sections'],{'mode':'cote','stage':101.7});h=compare17(tr,20,cfg).assign(Q_amont=20.);adv=(signature17(tr,p,cfg),cfg,h);ref=reference_template19(h);ref['cote_m']=h['Cote eau (m)'].to_numpy()+.1;ref.loc[0,'usage']='calage';ref.loc[1,'usage']='limite';ref.loc[2,'q_amont']=999.;rows,stats=compare_reference19(h,ref,tr['sections']);s=stats.iloc[0]
    ck('points de limite et calage exclus',s['Contrôles attendus']==6);ck('débit non apparié explicite',s['Contrôles appariés']==5 and rows.appariement.eq('Non apparié').sum()==1);ck('biais signé',np.isclose(s['Biais (m)'],-.1));ck('RMSE et MAE',np.isclose(s['RMSE (m)'],.1) and np.isclose(s['MAE (m)'],.1));ck('couverture',np.isclose(s['Couverture (%)'],100*5/6));
    try:validate_reference19(pd.concat([ref,ref.iloc[:1]]));ck('doublons refusés',False)
    except ValueError:ck('doublons refusés',True)
    invalid=h.copy();invalid.loc[3,'État']='Échec';r,_=compare_reference19(invalid,ref,tr['sections']);ck('échec hydraulique exclu',r.appariement.eq('État hydraulique invalide').sum()==1)
    meta={'source':'Fictif','type':'Synthétique','confirmation':'oui'};saved=(signature19(adv,ref,meta),ref,meta,(rows,stats));state={'result17':adv,'result19':saved};ck('signature valide',current19(tr,p,state) is not None);ck('signature projet modifié',current19(tr,dict(p,Q=21),state) is None);ck('export classeur',zipfile.is_zipfile(io.BytesIO(validation_excel19(saved))))
    return pd.DataFrame(checks)


def all_tests19():return pd.concat([all_tests18(),v19_tests()],ignore_index=True)


def report_validation19(pdf,p,state):
    from matplotlib.figure import Figure
    import textwrap
    val=current19(state.get('troncon11'),p,state);bench=state.get('benchmark19')
    if not val and bench is None:return
    f=Figure(figsize=(8.27,11.69));f.text(.09,.95,'Validation scientifique | V19',fontsize=18,weight='bold',color='#123c43');y=.89
    if bench is not None:
        f.text(.09,y,'Cas synthétiques indépendants',fontsize=12,weight='bold');y-=.035
        for row in bench[0].to_dict('records'):
            f.text(.09,y,f"{row['Cas']} : écart max {row['Erreur max (m)']*1000:.4g} mm ; {'OK' if row['Réussi'] else 'Échec'}",fontsize=10);y-=.03
        y-=.035
    if val:
        _,_,meta,(rows,stats)=val;s=stats.iloc[0];f.text(.09,y,'Comparaison externe – déclaration utilisateur',fontsize=12,weight='bold');y-=.035
        for line in textwrap.wrap(str(meta.get('type',''))+' | '+str(meta.get('source','')),90)[:7]:f.text(.09,y,line,fontsize=9);y-=.025
        f.text(.09,y,f"Contrôles appariés : {s['Contrôles appariés']}/{s['Contrôles attendus']} ; RMSE = {s['RMSE (m)']:.4g} m ; biais = {s['Biais (m)']:.4g} m",fontsize=10);y-=.06
    f.text(.09,y,'Limites',fontsize=11,weight='bold');y-=.03
    f.text(.09,y,'\n'.join(textwrap.wrap(VALID19_LIMITS,100)),fontsize=9,va='top',linespacing=1.5);pdf.savefig(f)


# --- V20 : identité, exemples, exports à la demande ---
def example20(kind):
    if kind=='section':
        return create_project16('Exemple fictif – restauration d’une section',20.,20.,.045,'section')
    if kind=='troncon':
        p=make_default_project18();p['nom']='Exemple fictif – restauration d’un tronçon de 400 m'
        tr={'sections':demo_troncon(),'source':'Tronçon fictif de démonstration','reference':'Repère fictif commun (m)','aligned':True}
        return p,{'troncon11':tr,'config17saved':(reach_geometry_id(tr),config17(tr['sections'],{'mode':'cote','stage':101.7})),'metadata10':{'Origine et date des levés':'Géométries fictives de démonstration ; aucun levé réel.'}}
    raise ValueError('Exemple inconnu.')


def export_key20(p,state,hyd=None,source='',aligned=False):
    import pickle
    # Hash only project and results affecting the export, not unrelated widgets.
    # No pickle is read from users or external sources.
    relevant=('calreport10','mcreport10','tr11result','gvf12result','hm13result','result17','result18','result19','benchmark19','gis15stations','annex26result','result27','result28')
    h=hashlib.sha256(workspace_bytes(p,state))
    h.update(pickle.dumps((source,bool(aligned),hyd,tuple(state.get(k) for k in relevant)),protocol=4))
    return h.hexdigest()


def v20_tests():
    out=[]
    def ck(name,v):out.append({'Test':'V20 : '+name,'Réussi':bool(v)})
    for kind in ('section','troncon'):
        p,state=example20(kind);raw=workspace_bytes(p,state);d=json.loads(raw)
        q,s=read_workspace(raw)
        ck('exemple '+kind+' : aller-retour',p==q and ('troncon11' in s)==(kind=='troncon'))
        ck('identité '+kind,d['application']=='FluvioRestore' and d['version']==VERSION)
        d['version']='19.0';d.pop('application');d['project'].pop('application');d['project']['version']='19.0'
        q,s=read_workspace(json.dumps(d).encode());ck('archive ancienne '+kind,q==p)
    p,state=example20('section');key=export_key20(p,state)
    ck('signature stable',key==export_key20(p,state))
    ck('signature sensible au débit',key!=export_key20(dict(p,Q=21.),state))
    ck('signature sensible aux options',key!=export_key20(p,state,aligned=True))
    ck('signature sensible aux résultats',key!=export_key20(p,{'benchmark19':(pd.DataFrame({'a':[1]}),pd.DataFrame())}))
    ck('widgets hors signature',key==export_key20(p,{'fr20_language':'English','hr_page':'Documentation'}))
    try:read_workspace(b'[]');ck('JSON non objet refusé',False)
    except ValueError:ck('JSON non objet refusé',True)
    old={'fr20_language':'English','hr16_mode':'Expert','rev6':1};reset_project16(old,p,state);ck('langue conservée à la création',old['fr20_language']=='English')
    return pd.DataFrame(out)


def all_tests20():return pd.concat([all_tests19(),v20_tests()],ignore_index=True)


# --- V21 : identité visuelle, présentation des données et diagrammes ---
# Images intégrées dans le module afin de conserver le déploiement à deux fichiers.
import base64 as _b64_21
from functools import lru_cache as _lru_21
LOGO21 = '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'
ICON21 = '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'
LOGO_WHITE21 = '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'

@_lru_21(maxsize=3)
def brand_image21(kind='logo'):
    from PIL import Image
    raw={'logo':LOGO21,'icon':ICON21,'white':LOGO_WHITE21}[kind]
    return Image.open(io.BytesIO(_b64_21.b64decode(raw))).copy()

def chart_style21(fig):
    # Mise en forme seulement : aucun changement de données, unités ou échelles.
    styled=go.Figure(fig)
    styled.update_layout(template='plotly_white',paper_bgcolor='#ffffff',plot_bgcolor='#ffffff',font=dict(family='Arial, sans-serif',color='#173C43',size=12),colorway=['#087BA5','#648D3D','#C5AB7A','#66788A','#9B6B42','#06464B'])
    styled.update_xaxes(gridcolor='#E5ECEA',zerolinecolor='#CBD9D6',linecolor='#CBD9D6')
    styled.update_yaxes(gridcolor='#E5ECEA',zerolinecolor='#CBD9D6',linecolor='#CBD9D6')
    return styled

def chart21(st,fig,*args,**kwargs):
    config=dict(kwargs.pop('config',{}) or {})
    config.setdefault('displaylogo',False);config.setdefault('scrollZoom',False)
    kwargs['theme']=None
    # La V20 employait déjà width='stretch'; use_container_width est pris en charge par Streamlit 1.49.
    if kwargs.pop('width',None)=='stretch':kwargs.setdefault('use_container_width',True)
    return st.plotly_chart(chart_style21(fig),*args,config=config,**kwargs)

def paired_profiles21(a,b,df=None,relative=True):
    floor=[min(a.z),min(b.z)] if relative else [0.,0.]; heights=[None,None] if df is None else [float(df.loc['Cote eau (m)',k])-z for k,z in zip(('Avant','Après'),floor)]
    profiles=[replace(s,z=tuple(float(v-z) for v in s.z)) for s,z in zip((a,b),floor)]
    xrange=[min(a.x[0],b.x[0]),max(a.x[-1],b.x[-1])]
    ymin=min(min(s.z) for s in profiles);ymax=max([max(s.z) for s in profiles]+[h for h in heights if h is not None]);pad=max(.05*(ymax-ymin),.02);yrange=[ymin-pad,ymax+pad]
    figs=[]
    for s,h,label in zip(profiles,heights,('Avant','Après')):
        fig=reach_fig(s,h,name=label);fig.update_xaxes(range=xrange);fig.update_yaxes(title='Hauteur au-dessus du fond min. (m)' if relative else 'Cote (m)',range=yrange);fig.update_layout(height=310,margin=dict(l=60,r=14,t=15,b=48));figs.append(fig)
    return figs

def intervention_schema21(action):
    # Schémas de principe, et non géométries calculées. Les vrais profils sont affichés séparément.
    initial='M12 25 L65 25 L108 108 L252 108 L295 25 L348 25'
    variants={
      'Élargir le lit':'M12 25 L42 25 L80 108 L280 108 L318 25 L348 25',
      'Reprofiler une berge':'M12 25 L40 25 L108 108 L252 108 L295 25 L348 25',
      'Créer une banquette':'M12 25 L65 25 L91 65 L150 65 L165 108 L252 108 L295 25 L348 25',
      'Araser un relief ou une digue':'M12 49 L75 49 L108 108 L252 108 L295 25 L348 25',
      'Rehausser ou abaisser le fond':'M12 25 L65 25 L108 88 L252 88 L295 25 L348 25',
      'Modifier les rugosités et la pente':initial,
      'Ajuster un point avec aperçu':'M12 25 L65 25 L108 108 L182 83 L252 108 L295 25 L348 25',
      'Modifier les points manuellement':'M12 25 L65 25 L108 108 L182 83 L252 108 L295 25 L348 25'}
    target=variants.get(action,initial); extra=''
    if action=='Modifier les rugosités et la pente':extra='<path d="M110 100 L250 100" stroke="#648D3D" stroke-width="8" stroke-dasharray="3 7"/>'
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="360" height="142" viewBox="0 0 360 142"><rect width="360" height="142" rx="8" fill="#F2F7F5"/><path d="{target} L348 124 H12 Z" fill="#DCC9A8" opacity=".55"/><path d="{initial}" stroke="#66788A" stroke-dasharray="6 5" stroke-width="2.5" fill="none"/><path d="{target}" fill="none" stroke="#087BA5" stroke-width="3" stroke-linejoin="round"/>{extra}<path d="M16 134 H40" stroke="#66788A" stroke-dasharray="5 4"/><text x="45" y="137" font-family="Arial" font-size="10" fill="#173C43">Avant</text><path d="M108 134 H132" stroke="#087BA5" stroke-width="3"/><text x="138" y="137" font-family="Arial" font-size="10" fill="#173C43">Intervention indicative</text></svg>'

def v21_tests():
    rows=[]
    def ck(name,v):rows.append({'Test':'V21 : '+name,'Réussi':bool(v)})
    ck('logo transparent',brand_image21().mode=='RGBA' and brand_image21().width>500)
    ck('favicon carré',brand_image21('icon').size==(192,192))
    p,state=example20('section');df=compare(p['avant'],p['apres'],p['Q'],p['d50'],p['tc']);f1,f2=paired_profiles21(p['avant'],p['apres'],df)
    ck('axes de comparaison communs',tuple(f1.layout.xaxis.range)==tuple(f2.layout.xaxis.range) and tuple(f1.layout.yaxis.range)==tuple(f2.layout.yaxis.range))
    ck('origine verticale relative',min(f1.data[-1].y)==0 and min(f2.data[-1].y)==0)
    styled=chart_style21(f1);ck('style préserve données et axes',list(styled.data[-1].y)==list(f1.data[-1].y) and tuple(styled.layout.yaxis.range)==tuple(f1.layout.yaxis.range))
    ck('diagramme intervention',intervention_schema21('Créer une banquette').startswith('<svg'))
    raw=workspace_bytes(p,state);ck('sauvegarde V21',json.loads(raw)['version']==VERSION and read_workspace(raw)[0]==p)
    ck('PDF signé',report_pdf(p,df).startswith(b'%PDF'))
    return pd.DataFrame(rows)

def all_tests21():return pd.concat([all_tests20(),v21_tests()],ignore_index=True)


# --- V22 : territoire et parcours de projet. Pas de modification des équations. ---
def territory22_setup(axis, sections=None, a=None, b=None, count=5, z=100., slope=.001, source='', fictif=False):
    """Prépare un axe et des positions proposées. Ne modifie jamais les entrées."""
    axis=gis_axis(axis).tolist(); length,_,_=gis_metrics(axis)
    generated=sections is None
    if generated:
        if a is None or b is None: raise ValueError('Profils de départ nécessaires.')
        sections=generate_troncon(a,b,count,0.,length,z,z,slope,slope)
    sections=validate_troncon(sections)
    geo=gis_validate(dict(axis=axis,positions=gis_initial_positions(axis,sections),source=source,fictif=fictif),sections)
    return sections,geo,generated


def territory22_status(data,sections):
    """Compare les PK relatifs: l’origine du PK du modèle peut être arbitraire."""
    rows=gis_table(data,sections).copy(); sec=validate_troncon(sections)
    pk=np.array([i['pk_m'] for i in sec]);rows['pk_modele_m']=pk
    rows['ecart_pk_m']=(rows.pk_calc_m-rows.pk_calc_m.iloc[0])-(pk-pk[0])
    return rows


def territory22_map(data,sections,selected,style='OpenStreetMap'):
    fig=gis_map(data,sections,style)
    for r,ends in gis_lines(data,sections):
        if r['section']==selected:
            fig.add_trace(go.Scattermap(lon=[e[0] for e in ends],lat=[e[1] for e in ends],mode='lines',line=dict(color='#06464B',width=7),name='Section sélectionnée',hovertext=selected,hoverinfo='text'))
            fig.add_trace(go.Scattermap(lon=[r['lon']],lat=[r['lat']],mode='markers',marker=dict(color='#06464B',size=15),name='Section active',showlegend=False,hovertext=selected,hoverinfo='text'))
            break
    fig.update_layout(height=640,map_uirevision='territory22',uirevision='territory22')
    return fig


def territory22_example():
    p,state=example20('troncon')
    # Axe synthétique en projection locale. Pas un levé du cours d’eau à cet endroit.
    from pyproj import Geod
    geod=Geod(ellps='WGS84'); axis=[[-1.4,43.36]]
    for az,dist in [(70,100),(115,100),(70,100),(115,100)]:
        lon,lat,_=geod.fwd(*axis[-1],az,dist);axis.append([lon,lat])
    _,geo,_=territory22_setup(axis,state['troncon11']['sections'],source='Axe synthétique de démonstration ; aucune localisation de rivière réelle',fictif=True)
    state['gis15']=geo
    return p,state


def v22_tests():
    out=[]
    def ck(name,v):out.append({'Test':'V22 : '+name,'Réussi':bool(v)})
    p,state=territory22_example(); tr=state['troncon11'];ss=tr['sections'];geo=state['gis15']
    ck('exemple explicitement fictif',geo['fictif'] and len(geo['positions'])==len(ss))
    ck('longueur de l’axe 400 m',abs(gis_metrics(geo['axis'])[0]-400)<.01)
    tab=territory22_status(geo,ss);ck('cohérence chaînage relatif',abs(tab.ecart_pk_m).max()<.01)
    shifted=[dict(x,pk_m=x['pk_m']+1000) for x in ss];ck('origine PK arbitraire',abs(territory22_status(geo,shifted).ecart_pk_m).max()<.01)
    new,g,generated=territory22_setup(geo['axis'],a=p['avant'],b=p['apres'],count=7,source='test')
    ck('création depuis axe',generated and len(new)==7 and abs(new[-1]['pk_m']-400)<.01)
    ck('géométries existantes conservées',territory22_setup(geo['axis'],ss)[0]==ss)
    try:territory22_setup([[0,0],[0,0]],ss);ok=False
    except ValueError:ok=True
    ck('axe dégénéré refusé',ok)
    fig=territory22_map(geo,ss,ss[2]['section'],'Sans fond');ck('carte section active',fig.data[-1].hovertext==ss[2]['section'] and fig.layout.map.style=='white-bg')
    ck('carte sérialisable',bool(fig.to_json()))
    pp,st=read_workspace(workspace_bytes(p,state));ck('sauvegarde compatible',pp==p and st['gis15']==geo and st['troncon11']==tr)
    ck('export cartographique',len(json.loads(gis_geojson(geo,ss))['features'])==1+2*len(ss))
    return pd.DataFrame(out)


def all_tests22():return pd.concat([all_tests21(),v22_tests()],ignore_index=True)

# --- V23 : scénario de tracé, indépendant des PK du moteur historique ---
def axis23_checked(axis):
    from shapely.geometry import LineString
    a=gis_axis(axis); xy,d,_,_=gis_projection(a)
    if not LineString(xy).is_simple:raise ValueError('Le tracé se recoupe ou revient sur lui-même.')
    return a.tolist()


def drawing23_axis(drawings):
    if not isinstance(drawings,list) or len(drawings)!=1:raise ValueError('Dessiner exactement une polyligne (effacer les autres).')
    g=drawings[0].get('geometry',{})
    if g.get('type')!='LineString':raise ValueError('Une polyligne est nécessaire.')
    return axis23_checked(g.get('coordinates'))


def design23_axis(base,after,tolerance=10.):
    base=axis23_checked(base);after=axis23_checked(after)
    _,_,fwd,_=gis_projection(base); a=np.column_stack(fwd.transform(*np.asarray(base).T)); b=np.column_stack(fwd.transform(*np.asarray(after).T))
    tol=float(tolerance)
    if not np.isfinite(tol) or not 0<=tol<=100:raise ValueError('Tolérance des extrémités : 0 à 100 m.')
    if max(np.linalg.norm(a[0]-b[0]),np.linalg.norm(a[-1]-b[-1]))>tol+1e-8:raise ValueError('Les extrémités doivent correspondre à celles de l’axe initial, dans le sens amont → aval.')
    after[0]=base[0];after[-1]=base[-1]
    return axis23_checked(after)


def design23_generate(base,amplitude,waves):
    xy,d,_,back=gis_projection(axis23_checked(base));amp=float(amplitude);waves=int(waves)
    if not np.isfinite(amp) or not 0<=amp<=500 or not 1<=waves<=12:raise ValueError('Amplitude 0–500 m ; 1 à 12 oscillations.')
    # Sinuosité paramétrique autour de la corde, pas un modèle morphodynamique.
    v=xy[-1]-xy[0];length=np.linalg.norm(v)
    if length<1:raise ValueError('Extrémités trop proches.')
    t=np.linspace(0,1,max(81,40*waves+1));normal=np.array([-v[1],v[0]])/length
    pts=xy[0]+t[:,None]*v+amp*np.sin(2*np.pi*waves*t)[:,None]*normal
    out=np.column_stack(back.transform(*pts.T)).tolist();out[0]=list(base[0]);out[-1]=list(base[-1]);return design23_axis(base,out,.01)


def design23_validate(geo,record):
    if not isinstance(record,dict) or record.get('base')!=geo['axis']:raise ValueError('Le scénario de tracé ne correspond plus à l’axe initial.')
    return dict(base=axis23_checked(geo['axis']),axis=design23_axis(geo['axis'],record['axis'],.001),name=str(record.get('name','Reméandrage'))[:100])


def design23_current(state):
    geo=state.get('gis15');tr=state.get('troncon11');record=state.get('design23')
    if not geo or not tr or not record:return None
    try:return design23_validate(gis_validate(geo,tr['sections']),record)
    except (ValueError,TypeError,KeyError):return None


def design23_metrics(geo,record,sections,tolerance=10.):
    ss=validate_troncon(sections);geo=gis_validate(geo,ss);r=design23_validate(geo,record)
    l0,c,s0=gis_metrics(geo['axis']);l1,_,s1=gis_metrics(r['axis']);tab=gis_table(geo,ss)
    pk=tab.pk_calc_m.to_numpy();tol=float(tolerance)
    if np.any(np.diff(pk)<=.01) or (tab.ecart_axe_m>tol).any():raise ValueError('Positions des sections incompatibles : vérifier les projections sur l’axe initial.')
    if pk[0]>tol or l0-pk[-1]>tol:raise ValueError('Les sections extrêmes doivent couvrir l’axe (à la tolérance près).')
    # On conserve la position longitudinale relative de chaque section, non ses coordonnées terrain.
    p0=pk.copy();p0[0]=0.;p0[-1]=l0;p1=p0*l1/l0
    before=[dict(s,pk_m=float(k)) for s,k in zip(ss,p0)];after=[dict(s,pk_m=float(k)) for s,k in zip(ss,p1)]
    validate_troncon(before);validate_troncon(after)
    z0=np.array([min(s['avant'].z) for s in ss]);z1=np.array([min(s['apres'].z) for s in ss]);
    table=pd.DataFrame({'Section':[s['section'] for s in ss],'PK initial (m)':p0,'PK projeté (m)':p1,'Fond initial (m)':z0,'Fond projeté (m)':z1,'Pente géométrique initiale vers aval (m/m)':np.r_[-np.diff(z0)/np.diff(p0),np.nan],'Pente géométrique projetée vers aval (m/m)':np.r_[-np.diff(z1)/np.diff(p1),np.nan]})
    return dict(length0=l0,length1=l1,sinu0=s0,sinu1=s1,table=table,before=before,after=after)


def design23_geojson(geo,record):
    r=design23_validate(geo,record)
    return json.dumps(dict(type='FeatureCollection',features=[dict(type='Feature',geometry=dict(type='LineString',coordinates=r[k]),properties=dict(scenario=label,source=geo.get('source','') if k=='base' else r['name'],hypothetique=True if k=='axis' else bool(geo.get('fictif',False)))) for k,label in [('base','initial'),('axis','restaure')]]),ensure_ascii=False,allow_nan=False).encode()


def design23_hydraulic(tr,metrics,Q,stage,settings=None):
    if not tr.get('aligned') or not str(tr.get('reference','')).strip():raise ValueError('Confirmer le référentiel vertical commun avant la simulation.')
    # Même cote aval et débit amont ; paramètres V17 compatibles repris si fournis.
    cfg=dict(settings or {},mode='cote',stage=float(stage))
    a=profile17(metrics['before'],'avant',Q,cfg);b=profile17(metrics['after'],'apres',Q,cfg)
    return pd.concat([a,b],ignore_index=True)


def map23_leaflet(base=None,after=None,style='OpenStreetMap',draw=True):
    import folium
    from folium.plugins import Draw,Fullscreen
    loc=[46.6,2.4] if base is None else list(np.mean(np.asarray(base),axis=0)[::-1])
    m=folium.Map(location=loc,zoom_start=6 if base is None else 15,tiles=None,control_scale=True)
    if style=='Orthophotos IGN':
        folium.TileLayer(tiles='https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS&STYLE=normal&TILEMATRIXSET=PM&FORMAT=image/jpeg&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}',attr='IGN / Géoplateforme',name='Orthophotos IGN',max_zoom=19).add_to(m)
    elif style=='OpenStreetMap':folium.TileLayer('OpenStreetMap',name='OpenStreetMap').add_to(m)
    if base is not None:
        coords=[list(p[::-1]) for p in base];folium.PolyLine(coords,color='#087BA5',weight=5,tooltip='Axe initial').add_to(m)
        folium.CircleMarker(coords[0],radius=7,color='#06464B',fill=True,tooltip='Amont').add_to(m);folium.CircleMarker(coords[-1],radius=7,color='#06464B',fill=True,tooltip='Aval').add_to(m)
        if after is not None:folium.PolyLine([list(p[::-1]) for p in after],color='#648D3D',weight=5,tooltip='Tracé restauré enregistré').add_to(m)
        pts=coords+([] if after is None else [list(p[::-1]) for p in after]);m.fit_bounds(pts,padding=(35,35))
    Fullscreen().add_to(m)
    if draw:Draw(export=False,show_geometry_on_click=False,draw_options={'polyline':{'shapeOptions':{'color':'#c47d39','weight':5}},'polygon':False,'rectangle':False,'circle':False,'circlemarker':False,'marker':False},edit_options={'edit':True,'remove':True}).add_to(m)
    return m


def v23_tests():
    out=[]
    def ck(n,v):out.append({'Test':'V23 : '+n,'Réussi':bool(v)})
    def fails(fn):
        try:fn();return False
        except (ValueError,TypeError,KeyError):return True
    p,st=territory22_example();geo=st['gis15'];tr=st['troncon11'];axis=geo['axis'];a=design23_generate(axis,30,2);r=dict(base=axis,axis=a,name='Test')
    ck('extrémités fixes',a[0]==axis[0] and a[-1]==axis[-1]);ck('axe simple',axis23_checked(a)==a)
    ck('sens inversé refusé',fails(lambda:design23_axis(axis,a[::-1],10)))
    ck('intersection refusée',fails(lambda:axis23_checked([[0,0],[.01,.01],[0,.01],[.01,0]])))
    ck('dessin unique décodé',drawing23_axis([{'geometry':{'type':'LineString','coordinates':a}}])==a)
    ck('dessins multiples refusés',fails(lambda:drawing23_axis([{},{}])))
    m=design23_metrics(geo,r,tr['sections']);ck('PK distincts et longueur conservée',abs(m['after'][-1]['pk_m']-m['length1'])<1e-8 and abs(m['before'][-1]['pk_m']-400)<.01)
    ck('profils non modifiés',m['after'][0]['apres']==tr['sections'][0]['apres'])
    ck('pente par segment',abs(m['table'].iloc[0,6]-(min(tr['sections'][0]['apres'].z)-min(tr['sections'][1]['apres'].z))/(m['after'][1]['pk_m']-m['after'][0]['pk_m']))<1e-12)
    ck('export deux axes',len(json.loads(design23_geojson(geo,r))['features'])==2)
    st['design23']=r;pp,new=read_workspace(workspace_bytes(p,st));ck('JSON scénario conservé',new['design23']==r and pp==p)
    ck('axe changé invalide le scénario',fails(lambda:design23_validate(dict(geo,axis=axis[::-1]),r)))
    ck('carte Leaflet avec outil dessin','L.Control.Draw' in map23_leaflet(axis,a).get_root().render())
    same=dict(base=axis,axis=axis,name='identique');same_m=design23_metrics(geo,same,tr['sections']);ck('axe identique PK identiques',np.allclose(same_m['table']['PK initial (m)'],same_m['table']['PK projeté (m)']))
    result=design23_hydraulic(tr,m,p['Q'],101.7);ck('simulation deux chaînages',len(result)==2*len(tr['sections']) and result['État'].eq('OK').all())
    ck('repère non confirmé refusé',fails(lambda:design23_hydraulic(dict(tr,aligned=False),m,p['Q'],101.7)))
    return pd.DataFrame(out)


def all_tests23():return pd.concat([all_tests22(),v23_tests()],ignore_index=True)

# --- V24 : corridor 3D interpolé, sans extrapolation hors profils ---
LIMITS24 = ('Maillage de conception interpolé entre profils en travers, positionnés transversalement à l’axe (raccords en biseau aux virages) '
            'aux PK relatifs V23. Les azimuts et décalages mesurés ne sont pas reproduits. Aucun MNT, '
            'aucune bathymétrie nouvelle, aucun calcul 2D. Les raccords en biseau étirent localement les profils en plan. Les profils restaurés sont hypothétiques ; '
            'la surface d’eau est une intersection géométrique de la cote 1D interpolée et du maillage, '
            'sans contrôle de connectivité latérale. Ce n’est pas une carte d’inondation.')


def geometry24_inputs(tr,geo,design=None):
    if not tr.get('aligned') or not str(tr.get('reference','')).strip():
        raise ValueError('Confirmer le référentiel vertical commun des profils dans Tronçon fluvial.')
    geo=gis_validate(geo,tr['sections'])
    # Même axe possible : comparaison des modifications transversales seules.
    record=design or dict(base=geo['axis'],axis=geo['axis'],name='Même axe')
    m=design23_metrics(geo,record,tr['sections'])
    return geo,design23_validate(geo,record),m


def _clip24(v,d):
    """Clip un triangle dans la demi-surface profondeur >= 0. v inclut la cote eau."""
    out=[]
    for i in range(3):
        a,b=v[i-1],v[i];da,db=d[i-1],d[i]
        if (da>0)!=(db>0):out.append(a+(b-a)*da/(da-db))
        if db>0:out.append(b)
    return np.asarray(out)


def corridor24(axis, sections, which, positions, fwd, stage=None, resolution=100):
    """Loft par bandes. x des profils croît de rive gauche vers rive droite, u normalisé par profil."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    ss=validate_troncon(sections); resolution=int(resolution)
    if which not in ('avant','apres') or not 20<=resolution<=240:raise ValueError('Résolution : 20 à 240 pas longitudinaux.')
    a=np.asarray(axis23_checked(axis));xy=np.column_stack(fwd.transform(*a.T));d=np.linalg.norm(np.diff(xy,axis=0),axis=1);cum=np.r_[0.,np.cumsum(d)];L=cum[-1]
    if len(a)>600:raise ValueError('Axe trop détaillé pour la 3D : simplifier à 600 sommets au maximum.')
    pk=np.array([s['pk_m'] for s in ss]);station=(pk-pk[0])/(pk[-1]-pk[0])*L
    pos={r['section']:float(r['x_ref_m']) for r in positions}
    if stage is not None:
        h=np.array([stage[s['section']] for s in ss],float)
        if not np.isfinite(h).all():raise ValueError('Toutes les cotes d’eau doivent être résolues.')
    def center(k):return np.array([np.interp(k,cum,xy[:,j]) for j in (0,1)])
    # Raccords en biseau (miter) : les berges restent parallèles aux segments
    # plutôt que de faire tourner brutalement un profil à un sommet.
    directions=np.diff(xy,axis=0)/d[:,None]; normals=np.column_stack([directions[:,1],-directions[:,0]])
    miter=np.vstack([normals[0],(normals[:-1]+normals[1:])/(1+np.sum(normals[:-1]*normals[1:],axis=1))[:,None],normals[-1]])
    if not np.isfinite(miter).all() or np.linalg.norm(miter,axis=1).max()>4:raise ValueError('Virage trop fermé pour le raccord géométrique du corridor.')
    def normal(k):return np.array([np.interp(k,cum,miter[:,j]) for j in (0,1)])
    vertices=[];faces=[];water=[];waterfaces=[];lines=[];footprints=[];edge_lines=[]
    for i in range(len(ss)-1):
        s0,s1=ss[i],ss[i+1]; p0,p1=s0[which],s1[which]
        x0,x1=np.asarray(p0.x),np.asarray(p1.x);z0,z1=np.asarray(p0.z),np.asarray(p1.z)
        # Tous les sommets des profils sources sont conservés, même si leurs abscisses diffèrent.
        u0=(x0-x0[0])/(x0[-1]-x0[0]);u1=(x1-x1[0])/(x1[-1]-x1[0]);u=np.unique(np.r_[u0,u1,np.linspace(0,1,25)]);u=u[np.r_[True,np.diff(u)>1e-10]];u[-1]=1.
        xx0=np.interp(u,u0,x0)-pos[s0['section']];xx1=np.interp(u,u1,x1)-pos[s1['section']]
        zz0=np.interp(u,u0,z0);zz1=np.interp(u,u1,z1)
        k0,k1=station[i:i+2];inside=cum[(cum>k0+1e-7)&(cum<k1-1e-7)];nn=max(2,int(np.ceil(resolution*(k1-k0)/L))+1)
        ks=np.sort(np.r_[np.linspace(k0,k1,nn),inside]);ks=ks[np.r_[True,np.diff(ks)>1e-7]];ks[-1]=k1
        if len(ks)*len(u)+len(vertices)>60000:raise ValueError('Maillage trop volumineux : réduire les détails de l’axe ou des profils.')
        rows=[];depths=[]
        for k in ks:
            t=(k-k0)/(k1-k0);xx=(1-t)*xx0+t*xx1;zz=(1-t)*zz0+t*zz1;plane=center(k)+xx[:,None]*normal(k);rows.append(np.column_stack([plane,zz]))
            if stage is not None:depths.append((1-t)*h[i]+t*h[i+1]-zz)
        rows=np.asarray(rows);nu=len(u);start=len(vertices);vertices.extend(rows.reshape(-1,3).tolist())
        # Vérifie les bandes en plan : pas de quadrilatère replié ni de recouvrement global.
        for j in range(len(ks)-1):
            quad=np.array([rows[j,0,:2],rows[j+1,0,:2],rows[j+1,-1,:2],rows[j,-1,:2]])
            poly=Polygon(quad)
            if not poly.is_valid or poly.area<1e-9:raise ValueError('Maillage replié dans un virage : réduire la largeur ou adoucir le tracé.')
            # Le repère amont-aval / gauche-droite doit garder son orientation.
            v=rows[j+1,:,:2]-rows[j,:,:2];w=rows[j,1:,:2]-rows[j,:-1,:2];w2=rows[j+1,1:,:2]-rows[j+1,:-1,:2]
            cross=lambda a,b:a[:,0]*b[:,1]-a[:,1]*b[:,0]
            if np.any(cross(v[:-1],w)>=-1e-10) or np.any(cross(v[1:],w2)>=-1e-10):raise ValueError('Maillage inversé : profil trop large ou courbure trop forte.')
            footprints.append(poly)
            for k in range(nu-1):
                ids=[(j,k),(j+1,k),(j+1,k+1),(j,k+1)]
                for tri in ((0,1,2),(0,2,3)):
                    idx=[ids[t] for t in tri];faces.append([start+jj*nu+kk for jj,kk in idx])
                    if stage is not None:
                        pts=np.array([rows[jj,kk] for jj,kk in idx]);dep=np.array([depths[jj][kk] for jj,kk in idx]);pts[:,2]+=dep
                        clipped=_clip24(pts,dep)
                        if len(clipped)>=3:
                            n=len(water)
                            if n+len(clipped)>240000:raise ValueError('Surface d’eau trop détaillée : réduire la résolution.')
                            water.extend(clipped.tolist());waterfaces.extend([[n,n+k2,n+k2+1] for k2 in range(1,len(clipped)-1)])
        lines.append((s0['section'],rows[0]));edge_lines.append(rows[:,[0,-1],:]);
        if i==len(ss)-2:lines.append((s1['section'],rows[-1]))
    total=sum(v.area for v in footprints);union=unary_union(footprints)
    if total-union.area>max(1e-5,total*1e-6):raise ValueError('Le corridor se recouvre en plan : revoir le tracé ou les largeurs.')
    return dict(vertices=np.asarray(vertices,float),faces=np.asarray(faces,int),water=np.asarray(water,float).reshape(-1,3),waterfaces=np.asarray(waterfaces,int).reshape(-1,3),lines=lines,edges=edge_lines,area=float(union.area),length=float(pk[-1]-pk[0]))


def build24(tr,geo,design=None,Q=None,stage=None,settings=None,resolution=100,use_boundary=False):
    geo,r,m=geometry24_inputs(tr,geo,design);_,_,fwd,_=gis_projection(geo['axis']);hyd=None
    if stage is not None or use_boundary:
        if Q is None:raise ValueError('Débit nécessaire pour les surfaces d’eau.')
        if use_boundary:
            cfg=config17(tr['sections'],settings or {})
            hyd=pd.concat([profile17(m['before'],'avant',Q,cfg),profile17(m['after'],'apres',Q,cfg)],ignore_index=True)
        else:hyd=design23_hydraulic(tr,m,Q,stage,settings)
        if not hyd['État'].eq('OK').all():
            errors=hyd.loc[hyd['État']!='OK',['Section','Scénario','État']]
            raise ValueError('Hydraulique non résolue : '+' ; '.join(' / '.join(map(str,row)) for row in errors.head(4).itertuples(index=False,name=None))+'. Afficher le terrain seul ou revoir la condition aval.')
    meshes=[]
    for key,label,axis in [('avant','Avant',r['base']),('apres','Après',r['axis'])]:
        levels=None if hyd is None else hyd[hyd['Scénario']==label].set_index('Section')['Cote eau (m)'].to_dict()
        meshes.append(corridor24(axis,m['before' if key=='avant' else 'after'],key,geo['positions'],fwd,levels,resolution))
    return meshes,hyd


def figures24(meshes,exaggeration=1.,show_sections=True,show_water=True,mode='Comparaison'):
    from plotly.subplots import make_subplots
    ex=float(exaggeration)
    if not 1<=ex<=15:raise ValueError('Exagération verticale : 1 à 15.')
    points=np.vstack([m['vertices'] for m in meshes]+[m['water'] for m in meshes if len(m['water'])]);lo=points.min(axis=0);hi=points.max(axis=0);span=np.maximum(hi-lo,.1);pad=span*.04
    fig=make_subplots(rows=1,cols=2 if mode=='Comparaison' else 1,specs=[[{'type':'scene'}]*(2 if mode=='Comparaison' else 1)],subplot_titles=['Avant restauration','Après restauration'] if mode=='Comparaison' else [mode])
    inds=[0,1] if mode=='Comparaison' else [0 if mode=='Avant restauration' else 1]
    for col,ind in enumerate(inds,1):
        m=meshes[ind];v=m['vertices'];f=m['faces'];color='#087BA5' if ind==0 else '#648D3D'
        fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],intensity=v[:,2],cmin=lo[2],cmax=max(hi[2],lo[2]+.01),colorscale=[[0,'#aa8e66'],[.45,'#d7c6a0'],[1,'#78985e']],showscale=col==1,colorbar=dict(title='Cote (m)',x=1.02),name='Terrain interpolé',hovertemplate='X %{x:.1f} m<br>Y %{y:.1f} m<br>Z %{z:.2f} m<extra></extra>',lighting=dict(ambient=.75,diffuse=.75)),row=1,col=col)
        if show_water and len(m['waterfaces']):
            v=m['water'];f=m['waterfaces'];fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],color='#1689bd',opacity=.67,name='Surface d’eau géométrique',showlegend=col==1,hovertemplate='Cote eau %{z:.2f} m<extra></extra>'),row=1,col=col)
        if show_sections:
            x=[];y=[];z=[];labels=[]
            for n,line in m['lines']:
                x.extend(line[:,0]);x.append(None);y.extend(line[:,1]);y.append(None);z.extend(line[:,2]);z.append(None);labels.extend([n]*len(line)+[None])
            fig.add_trace(go.Scatter3d(x=x,y=y,z=z,text=labels,mode='lines',line=dict(color=color,width=5),name='Profils sources repositionnés',showlegend=col==1,hovertemplate='%{text}<br>Z %{z:.2f} m<extra></extra>'),row=1,col=col)
        aspect=span.copy();aspect[2]*=ex;aspect/=max(aspect)
        scene=dict(xaxis=dict(title='X local (m)',range=[lo[0]-pad[0],hi[0]+pad[0]]),yaxis=dict(title='Y local (m)',range=[lo[1]-pad[1],hi[1]+pad[1]]),zaxis=dict(title='Z (m)',range=[lo[2]-pad[2],hi[2]+pad[2]]),aspectmode='manual',aspectratio=dict(x=aspect[0],y=aspect[1],z=aspect[2]),camera=dict(eye=dict(x=1.45,y=1.45,z=1.15)))
        fig.update_layout(**{('scene' if col==1 else 'scene'+str(col)):scene})
    fig.update_layout(height=660,margin=dict(l=0,r=70,t=80,b=35),legend=dict(orientation='h',y=-.04),uirevision='corridor24',title=dict(text=f'Corridor interpolé · Exagération verticale ×{ex:g}',x=.5,font=dict(size=17)));return fig


def v24_tests():
    checks=[]
    def ck(n,v):checks.append({'Test':'V24 : '+n,'Réussi':bool(v)})
    p,st=territory22_example();tr=st['troncon11'];geo=st['gis15'];r=dict(base=geo['axis'],axis=design23_generate(geo['axis'],20,2),name='Test')
    meshes,h=build24(tr,geo,r,20,101.7,resolution=40)
    ck('dix états hydrauliques',len(h)==10 and h['État'].eq('OK').all());ck('deux maillages',len(meshes)==2 and all(len(m['faces'])>0 for m in meshes));ck('eau présente',all(len(m['waterfaces'])>0 for m in meshes));ck('indices valides',all(m['faces'].max()<len(m['vertices']) and m['waterfaces'].max()<len(m['water']) for m in meshes));ck('longueurs distinctes',not np.isclose(meshes[1]['length'],meshes[0]['length']));ck('altitudes des profils conservées',all(np.isclose(line[:,2].min(),min(s[w].z)) for m,w in zip(meshes,('avant','apres')) for (_,line),s in zip(m['lines'],tr['sections'])));ck('aires planimétriques positives',all(m['area']>0 for m in meshes));ck('figure sérialisable',len(figures24(meshes,4).to_json())>100);ck('terrain seul',all(len(m['water'])==0 for m in build24(tr,geo,r,resolution=20)[0]));ck('axe inchangé possible',np.isclose(*[m['length'] for m in build24(tr,geo,resolution=20)[0]]));
    try:build24(dict(tr,aligned=False),geo,r);ck('repère obligatoire',False)
    except ValueError:ck('repère obligatoire',True)
    v=np.array([[0,0,1],[1,0,1],[0,1,1]],float);clip=_clip24(v,np.array([1.,-1.,-1.]));ck('intersection eau exacte',len(clip)==3 and np.isclose(clip[:,0].max(),.5) and np.isclose(clip[:,1].max(),.5));ck('triangle sec absent',len(_clip24(v,np.array([-1.,-1.,-1.])))==0)
    try:build24(tr,geo,dict(base=geo['axis'],axis=design23_generate(geo['axis'],30,2),name='trop fermé'),resolution=40);ck('corridor replié refusé',False)
    except ValueError:ck('corridor replié refusé',True)
    return pd.DataFrame(checks)


def all_tests24():return pd.concat([all_tests23(),v24_tests()],ignore_index=True)


def mesh24_signature(tr,geo,design,Q,stage,settings,resolution,use_boundary=False):
    return hashlib.sha256(json.dumps([reach_geometry_id(tr),bool(tr.get('aligned')),tr.get('reference'),geo,design,float(Q),stage,settings,int(resolution),bool(use_boundary)],sort_keys=True,allow_nan=False).encode()).hexdigest()


def mesh24_export(meshes,hyd,geo,design,Q,stage,settings,resolution,use_boundary=False):
    """Export des sommets et faces (indices 0-based), coordonnées métriques du repère local."""
    _,_,fwd,_=gis_projection(geo['axis']);buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        meta=dict(version=VERSION,projection_wkt=fwd.target_crs.to_wkt(),origin='Projection azimutale équidistante centrée sur l’axe initial',index_faces=0,Q_amont_m3s=Q,cote_aval_m=active_boundary32(settings,stage,use_boundary).get('stage'),condition_aval=((settings or {}).get("mode","normal") if use_boundary else "cote imposée" if stage is not None else "terrain seul"),reglages=active_boundary32(settings,stage,use_boundary),reglages_memorises=settings,resolution=resolution,source_axe=geo.get('source'),axe_fictif=geo.get('fictif'),limites=LIMITS24)
        z.writestr('metadata.json',json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False));z.writestr('LIRE.txt',LIMITS24+'\nIndices des faces à partir de zéro, unités m. Les deux maillages ne représentent pas le terrain hors du corridor.')
        if design:z.writestr('axes.geojson',design23_geojson(geo,design))
        for label,m in zip(('avant','apres'),meshes):
            for k,f,s in [('vertices','faces','terrain'),('water','waterfaces','eau')]:
                if len(m[k]):
                    z.writestr(f'{label}/{s}_sommets.csv',pd.DataFrame(m[k],columns=['x_m','y_m','z_m']).to_csv(index=False));z.writestr(f'{label}/{s}_triangles.csv',pd.DataFrame(m[f],columns=['i','j','k']).to_csv(index=False))
        if hyd is not None:z.writestr('hydraulique.csv',hyd.to_csv(index=False))
    return buf.getvalue()

# --- V25 : interventions morphologiques longitudinales sur les profils projetés ---
LIMITS25 = ('Aménagement géométrique prescrit, échantillonné aux sections existantes ; interpolation linéaire entre sections. '
            'Aucune prédiction d’érosion, de dépôt, de stabilité ou d’habitat. Les volumes sont des estimations par '
            'moyenne des aires aux extrémités, sur le chaînage du scénario projeté, non un bilan de terrassement 3D géoréférencé. '
            'Les pentes locales et rugosités ne sont pas recalées automatiquement ; utiliser les lignes d’eau pour évaluer le projet.')


def morph25_chainage(tr,geo=None,design=None):
    ss=validate_troncon(tr['sections'])
    if geo is not None:
        _,_,m=geometry24_inputs(tr,geo,design)
        return np.array([s['pk_m'] for s in m['after']]), 'PK de l’axe projeté SIG'
    if design is not None:raise ValueError('Tracé projeté sans axe SIG.')
    return np.array([s['pk_m'] for s in ss]), 'PK du tronçon hydraulique'


def morph25_params(kind,center,length,height,lateral,width):
    if kind not in ('Mouille','Radier','Banc alluvial'):raise ValueError('Type d’aménagement inconnu.')
    center,length,height,lateral,width=map(float,(center,length,height,lateral,width))
    if not np.isfinite([center,length,height,lateral,width]).all() or length<=0 or not 0<height<=10 or not 0<width<=1 or not 0<=lateral<=1:
        raise ValueError('Paramètres invalides : longueur positive, amplitude 0–10 m, fractions entre 0 et 1.')
    if lateral-width/2 < -1e-10 or lateral+width/2 > 1+1e-10:raise ValueError('L’emprise transversale doit rester dans le lit mineur.')
    return dict(kind=kind,center=center,length=length,height=height,lateral=lateral,width=width)


def morph25_profile(s,amplitude,lateral,width):
    if abs(amplitude)<1e-12:return s
    L=s.right-s.left;lo=s.left+L*(lateral-width/2);hi=s.left+L*(lateral+width/2)
    x=np.unique(np.r_[s.x,np.linspace(lo,hi,17)])
    if len(x)>500:raise ValueError('L’intervention dépasserait 500 points par profil. Simplifier la section avant de continuer.')
    t=np.clip((x-lo)/(hi-lo),0.,1.);shape=np.where((x>lo)&(x<hi),np.sin(np.pi*t)**2,0.)
    z=np.interp(x,s.x,s.z)+amplitude*shape
    return make_profile(x,z,s.left,s.right,s.n,s.nf,s.nright,s.I,str(s.source)[:130]+' · modification V25',s.connected)


def morph25_preview(tr,params,geo=None,design=None):
    if not tr.get('aligned') or not str(tr.get('reference','')).strip():raise ValueError('Confirmer les repères x et z communs avant les interventions.')
    cfg=morph25_params(**params);ss=validate_troncon(tr['sections']);pk,axis_label=morph25_chainage(tr,geo,design)
    c,L,h,u,w=[cfg[k] for k in ('center','length','height','lateral','width')]
    if c-L/2<pk[0]-1e-7 or c+L/2>pk[-1]+1e-7:raise ValueError('L’aménagement doit être entièrement compris entre les sections extrêmes.')
    d=2*(pk-c)/L;weights=np.where(abs(d)<1,np.cos(np.pi*d/2)**2,0.)
    weights[weights<=1e-8]=0.
    if not np.any(weights>0):raise ValueError('Aucune section dans l’aménagement : ajouter des sections ou augmenter sa longueur.')
    out=[];rows=[]
    for item,k,weight in zip(ss,pk,weights):
        a=item['apres'];delta=(-1 if cfg['kind']=='Mouille' else 1)*h*float(weight)
        try:b=morph25_profile(a,delta,u,w)
        except ValueError as exc:raise ValueError(item['section']+' : '+str(exc)) from exc
        e=earthwork(a,b);out.append(dict(item,apres=b));rows.append({'Section':item['section'],'PK projeté (m)':float(k),'Amplitude prescrite au centre (m)':delta,'Fond précédent (m)':min(a.z),'Fond proposé (m)':min(b.z),'Déblai (m²)':e['cut'],'Remblai (m²)':e['fill']})
    out=validate_troncon(out);tab=pd.DataFrame(rows);dx=np.diff(pk)
    intervals=pd.DataFrame({'Amont':tab.Section.iloc[:-1].tolist(),'Aval':tab.Section.iloc[1:].tolist(),'Longueur (m)':dx})
    for name in ('Déblai','Remblai'):
        v=tab[name+' (m²)'].to_numpy();intervals[name+' (m³)']=dx*(v[:-1]+v[1:])/2
    return dict(sections=out,table=tab,intervals=intervals,params=cfg,axis_label=axis_label,affected=int(np.sum(weights>1e-8)),cut=float(intervals['Déblai (m³)'].sum()),fill=float(intervals['Remblai (m³)'].sum()))


def morph25_signature(tr,geo,design,params):
    return hashlib.sha256(json.dumps([reach_geometry_id(tr),geo,design,params],sort_keys=True,allow_nan=False).encode()).hexdigest()


def morph25_fig(tr,result):
    from plotly.subplots import make_subplots
    tab=result['table'];fig=make_subplots(rows=2,cols=1,shared_xaxes=True,subplot_titles=['Profil longitudinal du fond minimal','Aires de modification par section'],vertical_spacing=.16)
    for col,name,color in [('Fond précédent (m)','Projet avant intervention','#087BA5'),('Fond proposé (m)','Projet modifié','#648D3D')]:
        fig.add_trace(go.Scatter(x=tab['PK projeté (m)'],y=tab[col],name=name,mode='lines+markers',line=dict(color=color,width=3)),row=1,col=1)
    for col,color in [('Déblai (m²)','#087BA5'),('Remblai (m²)','#C5AB7A')]:fig.add_trace(go.Bar(x=tab['PK projeté (m)'],y=tab[col],name=col,marker_color=color),row=2,col=1)
    fig.update_yaxes(title_text='Cote (m)',row=1,col=1);fig.update_yaxes(title_text='Aire (m²)',row=2,col=1);fig.update_xaxes(title_text=result['axis_label']+' (m)',row=2,col=1)
    fig.update_layout(height=560,barmode='group',legend=dict(orientation='h',y=-.18),margin=dict(l=50,r=20,t=55,b=90));return fig


def morph25_commit(state,result):
    tr=state['troncon11'];new=validate_troncon(result['sections'])
    # The operation preserves section identifiers, x extent and absolute vertical datum.
    if [(s['section'],s['pk_m'],s['avant']) for s in new]!=[(s['section'],s['pk_m'],s['avant']) for s in validate_troncon(tr['sections'])]:raise ValueError('L’état initial ou le chaînage a changé.')
    prior=state.get('morph25journal');journal=list(prior[1]) if prior and prior[0]==reach_geometry_id(tr) else []
    if len(journal)>=50:raise ValueError('50 interventions journalisées maximum ; sauvegarder puis poursuivre dans un nouveau projet si nécessaire.')
    after=dict(tr,sections=new)
    entry=dict(result['params'],axe=result['axis_label'],sections=result['affected'],deblai_m3=result['cut'],remblai_m3=result['fill'])
    state['morph25undo']=(reach_geometry_id(after),tr,prior)
    state['troncon11']=after;state['morph25journal']=(reach_geometry_id(after),journal+[entry]);state['rev6']=int(state.get('rev6',0))+1
    morph25_invalidate(state)


def morph25_invalidate(state):
    for k in ('tr11result','gvf12result','hm13result','result17','result18','result19','hyd23result','mesh24result','mesh24download','report20','zip20','morph25preview','annex26result','result27','result28'):state.pop(k,None)


def morph25_undo(state):
    undo=state.get('morph25undo');tr=state.get('troncon11')
    if not undo or not tr or undo[0]!=reach_geometry_id(tr):raise ValueError('Annulation indisponible après une autre modification du tronçon.')
    state['troncon11']=undo[1]
    if undo[2] is None:state.pop('morph25journal',None)
    else:state['morph25journal']=undo[2]
    state.pop('morph25undo',None);state['rev6']=int(state.get('rev6',0))+1;morph25_invalidate(state)


def v25_tests():
    checks=[]
    def ck(n,v):checks.append({'Test':'V25 : '+n,'Réussi':bool(v)})
    p,st=territory22_example();tr=st['troncon11'];geo=st['gis15'];cfg=morph25_params('Mouille',150,240,.3,.5,.7)
    r=morph25_preview(tr,cfg,geo);ck('déblai positif seul',r['cut']>0 and r['fill']<1e-9);ck('sections réellement modifiées',r['affected']>=2 and any(a['apres']!=b['apres'] for a,b in zip(tr['sections'],r['sections'])));ck('état initial intact',all(a['avant']==b['avant'] for a,b in zip(tr['sections'],r['sections'])));ck('extrémités intactes',r['sections'][0]==tr['sections'][0] and r['sections'][-1]==tr['sections'][-1]);ck('berges et emprises conservées',all(np.allclose(np.interp([a['apres'].left,a['apres'].right],a['apres'].x,a['apres'].z),np.interp([b['apres'].left,b['apres'].right],b['apres'].x,b['apres'].z)) and a['apres'].x[0]==b['apres'].x[0] and a['apres'].x[-1]==b['apres'].x[-1] for a,b in zip(tr['sections'],r['sections'])));ck('radier remblai seul',morph25_preview(tr,dict(cfg,kind='Radier',height=.2),geo)['fill']>0);ck('banc latéral remblai',morph25_preview(tr,dict(cfg,kind='Banc alluvial',lateral=.2,width=.35,height=.2),geo)['fill']>0)
    for name,bad in [('hors tronçon',dict(cfg,center=0)),('intervention non échantillonnée',dict(cfg,center=25,length=5)),('emprise latérale invalide',dict(cfg,lateral=.1,width=.9))]:
        try:morph25_preview(tr,bad,geo);ck(name,False)
        except ValueError:ck(name,True)
    try:morph25_preview(dict(tr,aligned=False),cfg,geo);ck('repères obligatoires',False)
    except ValueError:ck('repères obligatoires',True)
    st['rev6']=0;st['mesh24result']='ancien';morph25_commit(st,r);ck('application conservant le repère',st['troncon11']['aligned'] and st['troncon11']['sections']==r['sections']);ck('invalidation 3D', 'mesh24result' not in st);ck('journal et sauvegarde',read_workspace(workspace_bytes(p,st))[1]['morph25journal']==st['morph25journal']);meshes,_=build24(st['troncon11'],geo,resolution=40);ck('maillage projet actualisé',all(len(m['faces'])>0 for m in meshes));morph25_undo(st);ck('annulation restaure le tronçon',st['troncon11']==tr)
    return pd.DataFrame(checks)


def all_tests25():return pd.concat([all_tests24(),v25_tests()],ignore_index=True)

# --- V26 : reconnexion latérale, diagnostic de seuils non couplé ---
LIMITS26=('Diagnostic de franchissement altimétrique des seuils de connexion à des annexes. '
          'Les seuils sont des cotes prescrites, pas un terrassement calculé. La présence d’eau au-dessus '
          'des deux seuils indique seulement une possibilité de connexion aux deux extrémités, pas un écoulement traversant. '
          'Le débit de surverse libre C L H^1.5 est un potentiel non couplé, non soustrait au débit du chenal ; '
          'il ne tient compte ni de la cote dans l’annexe, ni des pertes, ni de la submersion. '
          'Les fréquences sont estimées par interpolation linéaire entre débits simulés adjacents valides, '
          'sans extrapolation ; elles portent sur les jours communs exploitables et non sur la durée réelle de submersion. '
          'Pas de simulation de réseau, de stockage, de zone inondée, ni de continuité biologique démontrée.')


def annex26_config(tr,record):
    if not isinstance(record,dict):raise ValueError('Annexe : paramètres invalides.')
    sections=validate_troncon(tr['sections']); names=[s['section'] for s in sections]
    name=str(record.get('name','')).strip(); inlet=str(record.get('inlet','')); outlet=str(record.get('outlet',''))
    if not name or len(name)>100 or inlet not in names or (outlet and (outlet not in names or names.index(outlet)<=names.index(inlet))):raise ValueError('Nom requis et section de sortie obligatoirement en aval de l’entrée.')
    if record.get('side') not in ('Gauche','Droite'):raise ValueError('Rive invalide.')
    out=dict(name=name,inlet=inlet,outlet=outlet,side=record['side'])
    for key in ('crest0','crest1','width0','width1','coeff','exit0','exit1'):
        val=float(record.get(key,0.))
        if not np.isfinite(val) or abs(val)>1e5:raise ValueError('Cote ou paramètre non fini / hors limites.')
        out[key]=val
    if not .01<=out['width0']<=500 or not .01<=out['width1']<=500 or not .01<=out['coeff']<=3:raise ValueError('Largeur 0–500 m ; coefficient de surverse 0–3 m^0,5/s (SI).')
    return out


def annex26_settings(tr,geo,design,cfg):
    if not tr.get('aligned') or not str(tr.get('reference','')).strip():raise ValueError('Confirmer le référentiel vertical commun des profils et des seuils.')
    ss=validate_troncon(tr['sections']);cfg=config17(ss,cfg or {})
    if design is not None:
        _,_,m=geometry24_inputs(tr,geo,design);return m['before'],m['after'],cfg
    return ss,ss,cfg


def annex26_row(h,record,which):
    i=0 if which=='Avant' else 1
    a=h.loc[h.Section==record['inlet']];b=h.loc[h.Section==record['outlet']] if record['outlet'] else None
    if len(a)!=1 or a.iloc[0]['État']!='OK' or (b is not None and (len(b)!=1 or b.iloc[0]['État']!='OK')):return (np.nan,)*7
    za=float(a.iloc[0]['Cote eau (m)']);zb=float(b.iloc[0]['Cote eau (m)']) if b is not None else np.nan
    ha=za-record['crest'+str(i)];hb=zb-record['exit'+str(i)] if b is not None else np.nan
    # Free overflow potential only. Never use as a routed flow.
    return za,zb,ha,hb,float(ha>0),float(ha>0 and hb>0) if b is not None else np.nan,record['coeff']*record['width'+str(i)]*max(ha,0.)**1.5


def annex26_curve(tr,geo,design,record,qs,cfg=None,progress=None):
    record=annex26_config(tr,record);before,after,cfg=annex26_settings(tr,geo,design,cfg)
    qs=np.asarray(qs,dtype=float)
    if qs.ndim!=1 or not 2<=len(qs)<=20 or not np.isfinite(qs).all() or np.any(qs<=0) or np.any(np.diff(qs)<=0):raise ValueError('2 à 20 débits amont positifs, strictement croissants.')
    rows=[]
    for i,q in enumerate(qs):
        for label,ss,w in [('Avant',before,'avant'),('Après',after,'apres')]:
            h=profile17(ss,w,float(q),cfg);r=annex26_row(h,record,label)
            rows.append(dict(zip(['Q amont (m³/s)','Scénario','Cote entrée (m)','Cote sortie (m)','Charge entrée (m)','Charge sortie (m)','Entrée franchie','Deux seuils franchis','Surverse libre potentielle (m³/s)'],[float(q),label,*r])))
        if progress:progress((i+1)/len(qs))
    return pd.DataFrame(rows)


def annex26_interp(q,x,y):
    # Exact nodes accepted; only interpolate between consecutive valid samples.
    x=np.asarray(x,float);y=np.asarray(y,float);q=np.asarray(q,float);out=np.full(q.shape,np.nan)
    for j in range(len(x)):
        if np.isfinite(y[j]):out[q==x[j]]=y[j]
        if j and np.isfinite(y[j-1:j+1]).all():
            mask=(q>x[j-1])&(q<x[j]);out[mask]=y[j-1]+(q[mask]-x[j-1])*(y[j]-y[j-1])/(x[j]-x[j-1])
    return out


def annex26_daily(curve,record,d,start,end):
    d=clean_daily(d);start,end=study_bounds(d,start,end);d=d[d.date.between(start,end)].copy();d=d.reset_index(drop=True)
    cols=[]
    for w in ('Avant','Après'):
        s=curve[curve['Scénario']==w].sort_values('Q amont (m³/s)');x=s['Q amont (m³/s)'];a=annex26_interp(d.Q,x,s['Charge entrée (m)']);valid=np.isfinite(a);wet=a>0
        if record['outlet']:
            b=annex26_interp(d.Q,x,s['Charge sortie (m)']);valid&=np.isfinite(b);wet&=b>0
        col=w+' connecté';d[col]=np.where(valid,wet.astype(float),np.nan);cols.append(col)
    common=d[cols].notna().all(axis=1);d['Commun']=common
    n=int(common.sum());expected=(end-start).days+1;rows=[]
    for w,col in zip(('Avant','Après'),cols):
        days=d.loc[common & (d[col]==1),'date'];episodes=int((days.diff().dt.days.fillna(2)!=1).sum());count=len(days)
        rows.append({'Scénario':w,'Jours attendus':expected,'Jours observés':len(d),'Jours modélisés communs':n,'Couverture commune / période (%)':100*n/expected,'Jours seuil(s) franchi(s)':count if n else np.nan,'Fréquence sur jours communs (%)':100*count/n if n else np.nan,'Séquences de jours observés consécutifs':episodes if n else np.nan})
    return d,pd.DataFrame(rows)


def annex26_signature(tr,geo,design,record,qs,cfg,raw=None):
    hyd=None
    if raw is not None:
        d,source,start,end=raw;hyd=[str(source),str(start),str(end),hashlib.sha256(d[['date','Q']].to_csv(index=False).encode()).hexdigest()]
    return hashlib.sha256(json.dumps([reach_geometry_id(tr),tr.get('aligned'),tr.get('reference'),geo,design,record,list(map(float,qs)),cfg,hyd],sort_keys=True,allow_nan=False).encode()).hexdigest()


def annex26_fig(curve,record):
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,subplot_titles=('Charge au-dessus du seuil d’entrée','Potentiel de surverse libre à l’entrée (non couplé)'))
    for label,color in [('Avant','#087BA5'),('Après','#648D3D')]:
        s=curve[curve['Scénario']==label];x=s['Q amont (m³/s)']
        fig.add_trace(go.Scatter(x=x,y=s['Charge entrée (m)'],name=label+' · entrée',mode='lines+markers',line=dict(color=color),connectgaps=False),row=1,col=1)
        if record['outlet']:fig.add_trace(go.Scatter(x=x,y=s['Charge sortie (m)'],name=label+' · sortie',mode='lines+markers',line=dict(color=color,dash='dash'),connectgaps=False),row=1,col=1)
        fig.add_trace(go.Scatter(x=x,y=s['Surverse libre potentielle (m³/s)'],name=label+' · surverse',mode='lines+markers',line=dict(color=color),connectgaps=False),row=2,col=1)
    fig.add_hline(y=0,line_dash='dot',row=1,col=1);fig.update_yaxes(title_text='Charge (m)',row=1,col=1);fig.update_yaxes(title_text='Potentiel (m³/s)',row=2,col=1);fig.update_xaxes(title_text='Débit amont (m³/s)',row=2,col=1);fig.update_layout(height=600,template='plotly_white');return fig


def annex26_geojson(tr,geo,design,record):
    if geo is None:raise ValueError('Axe SIG non défini.')
    geo=gis_validate(geo,tr['sections']);record=annex26_config(tr,record);features=[]
    for label,axis,positions,i in [('Avant',geo['axis'],geo['positions'],0),('Après',design['axis'] if design else geo['axis'],gis_initial_positions(design['axis'],design23_metrics(geo,design,tr['sections'])['after']) if design else geo['positions'],1)]:
        for role,section,crest in [('entrée',record['inlet'],record['crest'+str(i)]),('sortie',record['outlet'],record['exit'+str(i)])]:
            if not section:continue
            p=next(x for x in positions if x['section']==section)
            features.append(dict(type='Feature',geometry=dict(type='Point',coordinates=[p['lon'],p['lat']]),properties=dict(annexe=record['name'],scenario=label,role=role,section=section,cote_seuil_m=crest,rive=record['side'],position='Repère de section, pas emplacement réel du seuil')))
    return json.dumps(dict(type='FeatureCollection',features=features),ensure_ascii=False,allow_nan=False).encode()


def annex26_map(tr,geo,design,record):
    import folium
    m=map23_leaflet(geo['axis'],design['axis'] if design else None,draw=False)
    for f in json.loads(annex26_geojson(tr,geo,design,record))['features']:
        p=f['properties'];color='#087BA5' if p['scenario']=='Avant' else '#648D3D'
        folium.CircleMarker(location=f['geometry']['coordinates'][::-1],radius=8 if p['scenario']=='Avant' else 5,color=color,fill=True,fill_opacity=.7,tooltip=f"{p['scenario']} — {p['role']} — {p['section']} — seuil {p['cote_seuil_m']:.2f} m").add_to(m)
    return m


def annex26_export(record,curve,daily,summary,meta=None):
    buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine='openpyxl') as w:
        pd.DataFrame([record]).to_excel(w,sheet_name='Paramètres',index=False);curve.to_excel(w,sheet_name='Débits simulés',index=False)
        if daily is not None:daily.to_excel(w,sheet_name='Chronique',index=False);summary.to_excel(w,sheet_name='Fréquences',index=False)
        pd.DataFrame([{'Hypothèses':LIMITS26,**(meta or {})}]).to_excel(w,sheet_name='Hypothèses',index=False)
    return buf.getvalue()


def v26_tests():
    checks=[]
    def ck(n,v):checks.append({'Test':'V26 : '+n,'Réussi':bool(v)})
    p,s=territory22_example();tr=s['troncon11'];geo=s['gis15'];r=annex26_config(tr,dict(name='Annexe fictive',side='Gauche',inlet='P02',outlet='P04',crest0=102.,crest1=100.8,exit0=102.,exit1=100.8,width0=2.,width1=3.,coeff=1.5));qs=[10.,20.,30.];cfg={}
    cv=annex26_curve(tr,geo,None,r,qs,cfg);ck('six états',len(cv)==6);ck('seuil abaissé franchi à Q20',cv.iloc[3]['Deux seuils franchis']==1 and cv.iloc[2]['Deux seuils franchis']==0);ck('surverse non négative',cv['Surverse libre potentielle (m³/s)'].dropna().ge(0).all());ck('surverse nulle sous seuil',cv.iloc[2]['Surverse libre potentielle (m³/s)']==0)
    ck('interpolation sans extrapolation ni pontage',np.allclose(annex26_interp([0,1,1.5,2,2.5,3,4],[1,2,3],[2,np.nan,4]),[np.nan,2,np.nan,np.nan,np.nan,4,np.nan],equal_nan=True));ck('interpolation valide',annex26_interp([15],[10,20],[0,2])[0]==1)
    d=pd.DataFrame({'date':pd.date_range('2026-01-01',periods=4),'Q':[20,20,20,100]});day,stats=annex26_daily(cv,r,d,'2026-01-01','2026-01-05');ck('couverture partielle',stats.iloc[0]['Jours modélisés communs']==3 and stats.iloc[0]['Jours attendus']==5);ck('comparaison jours communs',stats.iloc[0]['Fréquence sur jours communs (%)']==0 and stats.iloc[1]['Fréquence sur jours communs (%)']==100);ck('épisode continu',stats.iloc[1]['Séquences de jours observés consécutifs']==1)
    for name,bad in [('sortie amont',dict(r,outlet='P01')),('largeur négative',dict(r,width0=-1)),('seuil non fini',dict(r,crest1=np.nan))]:
        try:annex26_config(tr,bad);ck(name,False)
        except ValueError:ck(name,True)
    try:annex26_curve(dict(tr,aligned=False),geo,None,r,qs);ck('repère obligatoire',False)
    except ValueError:ck('repère obligatoire',True)
    ck('géoréférencement des connexions',len(json.loads(annex26_geojson(tr,geo,None,r))['features'])==4);ck('Excel généré',annex26_export(r,cv,day,stats)[:2]==b'PK');s['annex26saved']=(reach_geometry_id(tr),r);ck('sauvegarde JSON',read_workspace(workspace_bytes(p,s))[1]['annex26saved'][1]==r);ck('signature modifiée',annex26_signature(tr,geo,None,r,qs,cfg)!=annex26_signature(tr,geo,None,dict(r,crest1=101),qs,cfg))
    r1=dict(r,outlet='');cv1=annex26_curve(tr,geo,None,r1,[10,20],{});ck('annexe à entrée unique',cv1['Deux seuils franchis'].isna().all() and cv1['Entrée franchie'].notna().all())
    ds=dict(base=geo['axis'],axis=design23_generate(geo['axis'],20,2),name='Essai');cd=annex26_curve(tr,geo,ds,r,[10,20],{});ck('calcul avec reméandrage',len(cd)==4 and cd['Charge entrée (m)'].notna().all())
    s['annex26result']=(annex26_signature(tr,geo,None,r,qs,cfg),r,qs,cfg,False,cv,None,None);s.pop('config17saved',None);ck('résultat compatible',annex26_current(s) is not None);s['annex26saved']=(reach_geometry_id(tr),dict(r,crest1=101));ck('résultat périmé exclu',annex26_current(s) is None)
    return pd.DataFrame(checks)


def all_tests26():return pd.concat([all_tests25(),v26_tests()],ignore_index=True)


def annex26_current(state):
    tr=state.get('troncon11');result=state.get('annex26result');saved=state.get('annex26saved')
    if not tr or not result or not saved:return None
    try:
        sig,record,qs,cfg,uses_raw,*_=result;gid=reach_geometry_id(tr)
        if saved[0]!=gid or saved[1]!=record:return None
        config=state.get('config17saved')
        if config and config[0]!=gid:return None
        current=config[1] if config else {}
        if current!=cfg:return None
        raw=state.get('rawhyd10') if uses_raw else None
        if uses_raw and raw is None:return None
        if state.get('design23') and design23_current(state) is None:return None
        expected=annex26_signature(tr,state.get('gis15'),design23_current(state),record,qs,cfg,raw)
        return result if expected==sig else None
    except (ValueError,TypeError,KeyError):return None

# V27 — bilan de masse sédimentaire à hydraulique figée, par bief.
LIMITS27 = ('Scénario exploratoire de charriage monodisperse, hydraulique permanente figée pendant un événement. '
            'Capacité à la section aval du bief (MPM ou Wong-Parker), ajustement instantané du flux, '
            'épaisseur équivalente sur la largeur mouillée moyenne du lit mineur. '
            'Aucune rétroaction hydraulique, granulométrie évolutive, cohésion, transport en suspension, '
            'érosion latérale, échange avec les annexes ou calcul morphodynamique 2D. '
            'Les variations de fond ne sont pas appliquées au projet. Ne pas extrapoler à plusieurs événements.')
SED27_COLS=['Scénario','Amont','Aval','D50_mm','Fraction_grains','Porosite','Epaisseur_erodable_m','Apport_lateral_kg_s']

def defaults27(tr,d50=20.):
    ss=validate_troncon(tr['sections']);return pd.DataFrame([[w,a['section'],b['section'],float(np.clip(d50,2,64)),1.,.35,.2,0.] for w in ('Avant','Après') for a,b in zip(ss,ss[1:])],columns=SED27_COLS)

def config27(tr,record):
    q,dt,rho,load=map(float,(record['q'],record['hours'],record['rho'],record['upstream']))
    law=str(record['law']);confirmed=record.get('confirmed',False)
    if not np.isfinite([q,dt,rho,load]).all() or not (0<q<=10000 and .001<=dt<=720 and 1000<rho<=5000 and 0<=load<=1e5):raise ValueError('Débit, durée (0,001–720 h), densité ou apport amont hors limites.')
    if law not in ('MPM','MPM-WP') or not isinstance(confirmed,(bool,np.bool_)):raise ValueError('Loi de charriage ou confirmation invalide.')
    d=pd.DataFrame(record['cells']);ref=defaults27(tr)
    if not set(SED27_COLS)<=set(d.columns) or len(d)!=len(ref):raise ValueError('Un réglage par bief et scénario est requis.')
    ids=SED27_COLS[:3];d=d[SED27_COLS].copy()
    if d.duplicated(ids).any() or set(map(tuple,d[ids].to_numpy()))!=set(map(tuple,ref[ids].to_numpy())):raise ValueError('Identifiants des biefs invalides.')
    nums=SED27_COLS[3:];d[nums]=d[nums].apply(pd.to_numeric,errors='raise');v=d[nums].to_numpy(float)
    if not np.isfinite(v).all() or not(d.D50_mm.between(2,64).all() and d.Fraction_grains.between(0,1).all() and d.Porosite.between(0,.8).all() and d.Epaisseur_erodable_m.between(0,10).all() and d.Apport_lateral_kg_s.between(0,1e5).all()):raise ValueError('D50 2–64 mm, fraction 0–1, porosité 0–0,8, épaisseur 0–10 m, apport positif ou nul.')
    d=ref[ids].merge(d,on=ids,validate='one_to_one')
    return dict(q=q,hours=dt,rho=rho,upstream=load,law=law,confirmed=bool(confirmed),cells=d.to_dict('records'))

def mass27(inflow,lateral,capacity,dt,area,porosity,rho,thickness):
    vals=np.asarray([inflow,lateral,capacity,dt,area,porosity,rho,thickness],float)
    if not np.isfinite(vals).all() or min(inflow,lateral,capacity,thickness)<0 or min(dt,area,rho)<=0 or not 0<=porosity<1:raise ValueError('Bilan de masse : paramètres invalides.')
    supply=inflow+lateral;bulk_density=rho*(1-porosity);available=area*thickness*bulk_density
    out=min(capacity,supply+available/dt);storage=(supply-out)*dt;vol=storage/bulk_density;dz=vol/area
    return out,storage,vol,dz,available

def run27(tr,geo,design,record,cfg=None,progress=None):
    r=config27(tr,record)
    if not r['confirmed']:raise ValueError('Confirmer un fond non cohésif compatible avec la loi de charriage et le D50 représentatif.')
    before,after,cfg=annex26_settings(tr,geo,design,cfg);dt=r['hours']*3600;cells=pd.DataFrame(r['cells']);rows=[];summaries=[];hyds=[]
    for i,(label,ss,w) in enumerate([('Avant',before,'avant'),('Après',after,'apres')]):
        h=profile17(ss,w,r['q'],cfg);hyds.append(h)
        if not h['État'].eq('OK').all():raise ValueError(label+' : hydraulique non résolue sur toutes les sections. Aucun bilan partiel n’est calculé.')
        h=h.set_index('Section');incoming=r['upstream'];rr=[]
        for a,b in zip(ss,ss[1:]):
            c=cells[(cells.Scénario==label)&(cells.Amont==a['section'])&(cells.Aval==b['section'])].iloc[0];grain={'D16 (mm)':c.D50_mm,'D50 (mm)':c.D50_mm,'D84 (mm)':c.D50_mm,'rho_s':r['rho'],'theta_c':.047 if r['law']=='MPM' else .0495,'fraction_grains':c.Fraction_grains,'loi':r['law'],'non_cohesif':True}
            mm=[];dep=[]
            for s in (a,b):
                hr=h.loc[s['section']];m,parts=sed18_section(s[w],float(hr['Cote eau (m)']),float(hr['Débit (m³/s)']),cfg['zones'].get(s['section']+'|'+w,()),cfg['factor'],cfg['weighted'],grain,(.2,1.5,.2,1.))
                if m['État transport']!='OK' or not np.isfinite(m['Capacité (kg/s)']):raise ValueError('Capacité non calculable : '+s['section'])
                mm.append(m);dep.append(sum(x['Section active (m²)'] for x in parts if x['Zone']=='Lit mineur')/m['Largeur mineure active (m)'])
            L=b['pk_m']-a['pk_m'];B=(mm[0]['Largeur mineure active (m)']+mm[1]['Largeur mineure active (m)'])/2;A=L*B;capacity=mm[1]['Capacité (kg/s)'];lateral=float(c.Apport_lateral_kg_s)
            out,storage,volume,dz,available=mass27(incoming,lateral,capacity,dt,A,c.Porosite,r['rho'],c.Epaisseur_erodable_m);relative=abs(dz)/min(dep)
            rr.append(dict(Scénario=label,Amont=a['section'],Aval=b['section'],**{'PK amont (m)':a['pk_m'],'PK aval (m)':b['pk_m'],'Longueur (m)':L,'Largeur active moyenne (m)':B,'Surface équivalente (m²)':A,'Fond amont (m)':min(a[w].z),'Fond aval (m)':min(b[w].z),'Capacité aval (kg/s)':capacity,'Flux entrant (kg/s)':incoming,'Apport latéral (kg/s)':lateral,'Flux sortant (kg/s)':out,'Stock disponible (kg)':available,'Stock net (kg)':storage,'Volume net (m³)':volume,'Épaisseur équivalente (m)':dz,'Profondeur moyenne mineure min. (m)':min(dep),'Variation / profondeur':relative,'Alerte': 'Variation > 20 % de la profondeur : hydraulique figée peu crédible' if relative>.2 else '—','Érosion limitée':bool(out<capacity-1e-10*max(1,capacity)),'Résidu masse (kg)':(incoming+lateral-out)*dt-storage}))
            incoming=out
        d=pd.DataFrame(rr);up=r['upstream']*dt;lat=d['Apport latéral (kg/s)'].sum()*dt;end=incoming*dt;stock=d['Stock net (kg)'].sum();res=up+lat-end-stock
        if abs(res)>1e-8*max(1,abs(up)+abs(lat)+abs(end)+abs(stock)):raise RuntimeError('Bilan de masse non conservatif.')
        summaries.append({'Scénario':label,'Entrée amont (kg)':up,'Apports latéraux (kg)':lat,'Sortie aval (kg)':end,'Masse érodée (kg)':-d['Stock net (kg)'].clip(upper=0).sum(),'Masse déposée (kg)':d['Stock net (kg)'].clip(lower=0).sum(),'Stock net (kg)':stock,'Déblai potentiel (m³)':-d['Volume net (m³)'].clip(upper=0).sum(),'Dépôt potentiel (m³)':d['Volume net (m³)'].clip(lower=0).sum(),'Résidu global (kg)':res,'Biefs en alerte':int((d['Variation / profondeur']>.2).sum())});rows.extend(rr)
        if progress:progress((i+1)/2)
    return pd.DataFrame(rows),pd.DataFrame(summaries),pd.concat(hyds,ignore_index=True)

def signature27(tr,geo,design,r,cfg):
    return hashlib.sha256(json.dumps([reach_geometry_id(tr),geo,design,config27(tr,r),config17(tr['sections'],cfg or {})],sort_keys=True,allow_nan=False).encode()).hexdigest()

def current27(state):
    tr=state.get('troncon11');v=state.get('result27');s=state.get('config27saved')
    if not tr or not v or not s:return None
    try:
        gid=reach_geometry_id(tr);cfg=state.get('config17saved');design=design23_current(state)
        if s[0]!=gid or (cfg and cfg[0]!=gid) or (state.get('design23') and not design):return None
        return v if v[0]==signature27(tr,state.get('gis15'),design,s[1],cfg[1] if cfg else {}) else None
    except (ValueError,TypeError,KeyError):return None

def fig27(rows):
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,subplot_titles=('Flux de charriage sortant','Épaisseur équivalente du lit (dépôt + / érosion −)'))
    for w,col in [('Avant','#087BA5'),('Après','#648D3D')]:
        d=rows[rows.Scénario==w];x=(d['PK amont (m)']+d['PK aval (m)'])/2;span=d['Longueur (m)'];fig.add_trace(go.Scatter(x=d['PK aval (m)'],y=d['Flux sortant (kg/s)'],name=w,line=dict(color=col),mode='lines+markers'),row=1,col=1);fig.add_trace(go.Scatter(x=d['PK aval (m)'],y=d['Capacité aval (kg/s)'],name='Capacité '+w,line=dict(color=col,dash='dot'),mode='lines+markers'),row=1,col=1);fig.add_trace(go.Bar(x=x,y=d['Épaisseur équivalente (m)'],width=span*.93,name=w,marker_color=col,opacity=.65,showlegend=False),row=2,col=1)
    fig.update_yaxes(title_text='kg/s',row=1,col=1);fig.update_yaxes(title_text='m',row=2,col=1);fig.update_xaxes(title_text='Chaînage propre au scénario (m)',row=2,col=1);fig.update_layout(height=620,barmode='overlay');return fig

def view27(tr,geo,design,rows,terrain=False,ex=5.):
    # 3D lines show equivalent cell change, not a deformed terrain. Optional actual V24 corridor for context.
    fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'},{'type':'scene'}]],subplot_titles=['Avant restauration','Après restauration'])
    axes=None;meshes=None
    if geo:
        geo,r,m=geometry24_inputs(tr,geo,design);_,_,fwd,_=gis_projection(geo['axis']);axes=[]
        for axis in (r['base'],r['axis']):
            xy=np.column_stack(fwd.transform(*np.asarray(axis).T));axes.append((xy,np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]))
        if terrain:meshes,_=build24(tr,geo,design,resolution=45)
    maxdz=max(.001,rows['Épaisseur équivalente (m)'].abs().max())
    for i,w in enumerate(('Avant','Après'),1):
        d=rows[rows.Scénario==w];p0=d['PK amont (m)'].min();p1=d['PK aval (m)'].max()
        if meshes:
            me=meshes[i-1];v=me['vertices'];f=me['faces'];fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],color='#a5afa0',opacity=.28,name='Terrain interpolé V24',showlegend=i==1,hoverinfo='skip'),row=1,col=i)
        for _,r in d.iterrows():
            pk=np.linspace(r['PK amont (m)'],r['PK aval (m)'],24);z=np.linspace(r['Fond amont (m)'],r['Fond aval (m)'],24);dz=r['Épaisseur équivalente (m)']
            if axes:
                xy,cum=axes[i-1];k=(pk-p0)/(p1-p0)*cum[-1];x,y=[np.interp(k,cum,xy[:,j]) for j in (0,1)]
            else:x,y=pk,np.zeros_like(pk)
            fig.add_trace(go.Scatter3d(x=x,y=y,z=z,mode='lines',line=dict(color='#74868a',width=4,dash='dash'),showlegend=False,name='Fond de référence',hoverinfo='skip'),row=1,col=i)
            fig.add_trace(go.Scatter3d(x=x,y=y,z=z+dz,mode='lines',line=dict(color='#ac4f35' if dz< -1e-9 else '#16877c' if dz>1e-9 else '#809196',width=8),name=r.Amont+' → '+r.Aval,showlegend=False,hovertemplate=f'{r.Amont} → {r.Aval}<br>Δz équivalent : {dz:+.3f} m<extra></extra>'),row=1,col=i)
        scene=dict(xaxis_title='X (m)' if axes else 'PK (m)',yaxis_title='Y (m)',zaxis_title='Cote (m)',aspectmode='manual',aspectratio=dict(x=1,y=.55 if axes else .15,z=min(1.,.045*ex)),camera=dict(eye=dict(x=1.5,y=1.5,z=.9)))
        fig.update_layout(**{('scene' if i==1 else 'scene2'):scene})
    # Same ranges and aspect for both scenes; visual magnification only.
    pts=np.concatenate([np.column_stack([np.asarray(t.x,float),np.asarray(t.y,float),np.asarray(t.z,float)]) for t in fig.data]);lo=pts.min(axis=0);hi=pts.max(axis=0);span=np.maximum(hi-lo,[1.,1.,.05]);pad=span*.06;aspect=span.copy();aspect[2]*=float(ex);aspect/=aspect.max()
    for key in ('scene','scene2'):
        fig.layout[key].update(xaxis_range=[lo[0]-pad[0],hi[0]+pad[0]],yaxis_range=[lo[1]-pad[1],hi[1]+pad[1]],zaxis_range=[lo[2]-pad[2],hi[2]+pad[2]],aspectmode='manual',aspectratio=dict(x=aspect[0],y=aspect[1],z=aspect[2]))
    fig.update_layout(height=600,title='Évolution équivalente du fond par bief · rouge : érosion / vert : dépôt',margin=dict(l=0,r=0,b=0,t=90));return fig

def export27(record,rows,summary,hyd,cfg=None):
    buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine='openpyxl') as w:
        pd.DataFrame([ {k:v for k,v in record.items() if k!='cells'} ]).to_excel(w,sheet_name='Événement',index=False);pd.DataFrame(record['cells']).to_excel(w,sheet_name='Réglages biefs',index=False);rows.to_excel(w,sheet_name='Bilan biefs',index=False);summary.to_excel(w,sheet_name='Bilan global',index=False);hyd.to_excel(w,sheet_name='Hydraulique',index=False);pd.DataFrame([{'Limites':LIMITS27,'Référence':'https://www.hec.usace.army.mil/confluence/rasdocs/rassed1d/1d-sediment-transport-technical-reference-manual/sediment-continuity','Réglages hydrauliques':json.dumps(cfg or {},ensure_ascii=False)}]).to_excel(w,sheet_name='Hypothèses',index=False)
    return buf.getvalue()

def v27_tests():
    checks=[]
    def ck(n,v):checks.append({'Test':'V27 : '+n,'Réussi':bool(v)})
    a=mass27(1,0,2,100,10,.5,2000,1);ck('érosion et unités',np.allclose(a[:4],[2,-100,-.1,-.01]));b=mass27(2,1,1,100,10,.5,2000,1);ck('dépôt et apport',np.allclose(b[:4],[1,200,.2,.02]));c=mass27(0,0,2,100,10,.5,2000,.001);ck('stock érodable limité',np.isclose(c[3],-.001));ck('fond non érodable',mass27(0,0,2,100,10,.5,2000,0)[0]==0);ck('équilibre',mass27(2,0,2,100,10,.5,2000,1)[1]==0)
    p,s=territory22_example();tr=s['troncon11'];g=s['gis15'];r=config27(tr,dict(q=30,hours=1,rho=2650,upstream=.05,law='MPM-WP',confirmed=True,cells=defaults27(tr,5).to_dict('records')));d,t,h=run27(tr,g,None,r);ck('huit biefs',len(d)==8);ck('hydraulique complète',len(h)==10 and h['État'].eq('OK').all());ck('masse globale',np.allclose(t['Résidu global (kg)'],0,atol=1e-7));ck('masse locale',np.allclose(d['Résidu masse (kg)'],0));ck('continuité des flux',all(np.allclose(x['Flux entrant (kg/s)'].iloc[1:],x['Flux sortant (kg/s)'].iloc[:-1]) for _,x in d.groupby('Scénario',sort=False)));ck('limite du stock',(-d['Épaisseur équivalente (m)']<=.2+1e-10).all());ck('Excel',export27(r,d,t,h)[:2]==b'PK');ck('graphique',len(fig27(d).data)==6);ck('3D',len(view27(tr,g,None,d).data)==16)
    s.pop('config17saved',None);s['config27saved']=(reach_geometry_id(tr),r);s['result27']=(signature27(tr,g,None,r,{}),r,d,t,h,{})
    ck('résultat valide',current27(s) is not None);ck('JSON',read_workspace(workspace_bytes(p,s))[1]['config27saved'][1]==r);s['config27saved']=(reach_geometry_id(tr),dict(r,hours=2));ck('résultat périmé',current27(s) is None)
    for name,bad in [('confirmation requise',dict(r,confirmed=False)),('durée invalide',dict(r,hours=0)),('stock négatif',dict(r,cells=[dict(x,Epaisseur_erodable_m=-1) for x in r['cells']]))]:
        try:run27(tr,g,None,bad);ck(name,False)
        except ValueError:ck(name,True)
    return pd.DataFrame(checks)

def all_tests27():return pd.concat([all_tests26(),v27_tests()],ignore_index=True)


def report_sediment27(pdf,state):
    v=current27(state)
    if not v:return
    from matplotlib.figure import Figure
    import textwrap
    _,r,rows,summary,hyd,cfg=v
    f=Figure(figsize=(8.27,11.69));f.text(.09,.95,'Bilan sédimentaire exploratoire | V27',fontsize=17,weight='bold',color='#06464B');f.text(.09,.91,f"Q amont = {r['q']:g} m³/s · durée = {r['hours']:g} h · loi {r['law']} · apport amont = {r['upstream']:g} kg/s",fontsize=9)
    a=f.add_axes([.09,.69,.82,.16]);a.axis('off');names=['Déblai potentiel (m³)','Dépôt potentiel (m³)','Stock net (kg)','Résidu global (kg)'];t=a.table(cellText=[[n,*[f'{x:.4g}' for x in summary[n]]] for n in names],colLabels=['Indicateur','Avant','Après'],cellLoc='left',colWidths=[.6,.2,.2],bbox=[0,0,1,1]);t.auto_set_font_size(False);t.set_fontsize(9)
    for (i,j),cell in t.get_celld().items():
        cell.set_edgecolor('#dbe3e5');cell.set_facecolor('#06464B' if i==0 else '#f5f7f6');cell.get_text().set_color('white' if i==0 else '#17343b')
    ax=f.add_axes([.15,.42,.71,.21]);
    for w,col in [('Avant','#087BA5'),('Après','#648D3D')]:
        d=rows[rows.Scénario==w];ax.plot((d['PK amont (m)']+d['PK aval (m)'])/2,d['Épaisseur équivalente (m)'],marker='o',label=w,color=col)
    ax.axhline(0,color='#879397',lw=1);ax.set(xlabel='Chaînage du scénario (m)',ylabel='Épaisseur équivalente (m)');ax.legend(fontsize=8);ax.grid(alpha=.2)
    f.text(.09,.34,'Hypothèses et limites',fontsize=11,weight='bold');f.text(.09,.31,'\n'.join(textwrap.wrap(LIMITS27,100)),fontsize=9,va='top',linespacing=1.5)
    f.text(.09,.12,'Alerte : '+str(int(summary['Biefs en alerte'].sum()))+' bief(s)-scénario(s) avec variation > 20 % de la profondeur locale.',fontsize=9);pdf.savefig(f)

# V28 — tableau de bord multicritère : objectifs explicites, pas de note écologique.
LIMITS28 = ('Prédiagnostic physique, non note de qualité écologique. Les moyennes longitudinales sont pondérées par les longueurs de biefs de chaque scénario. '
            'La proportion de section mouillée dans les plages profondeur-vitesse est pondérée par le volume actif interpolé ; ce n’est ni une surface d’habitat en plan ni une mesure biologique. '
            'Les écarts de cotes sont appariés par identifiant de section ; avec reméandrage les positions peuvent différer. Aucun calcul de risque d’inondation des biens. '
            'Les seuils d’objectifs sont choisis par l’utilisateur, sans valeur réglementaire ou écologique par défaut. Les données manquantes ne valent jamais zéro.')
METRICS28 = [
 ('length','Morphologie','Longueur de l’axe / chaînage','m'),('sinu','Morphologie','Sinuosité','—'),
 ('depth','Hydraulique','Profondeur maximale moyenne','m'),('velocity','Hydraulique','Vitesse moyenne longitudinale','m/s'),
 ('rise','Hydraulique','Hausse maximale de cote appariée','m'),('habitat','Diversité hydraulique','Volume actif dans les plages choisies','%'),
 ('cv','Diversité hydraulique','CV des vitesses par panneau (moyenne)','—'),('major','Connectivité','Part moyenne du débit en lit majeur','%'),
 ('entry','Connectivité','Charge au seuil d’entrée de l’annexe','m'),('connected','Connectivité','Seuil(s) franchi(s) sur jours communs','%'),
 ('cut','Travaux','Déblai géométrique indicatif','m³'),('fill','Travaux','Remblai géométrique indicatif','m³'),
 ('erosion','Sédiments','Volume potentiellement érodé','m³'),('deposit','Sédiments','Volume potentiellement déposé','m³'),('dz','Sédiments','Variation absolue maximale du fond','m')]
MODES28=['Sans objectif','Minimum après','Maximum après','Variation minimale','Variation maximale']

def config28(record):
    q=float(record.get('q',20.));r=tuple(map(float,record.get('ranges',(.2,1.5,.2,1.))));cover=float(record.get('coverage',80.))
    if len(r)!=4 or not np.isfinite([q,cover,*r]).all() or not .001<=q<=10000 or not 0<=cover<=100 or not 0<=r[0]<r[1]<=100 or not 0<=r[2]<r[3]<=100:raise ValueError('Débit, plages hydrauliques ou couverture invalides.')
    targets=record.get('targets',{});out={}
    if set(targets)-{x[0] for x in METRICS28}:raise ValueError('Indicateur inconnu.')
    for key,v in targets.items():
        mode=str(v['mode']);value=float(v['value'])
        if mode not in MODES28 or not np.isfinite(value):raise ValueError('Objectif invalide.')
        if mode!='Sans objectif':out[key]={'mode':mode,'value':value}
    return dict(q=q,ranges=list(r),coverage=cover,targets=out)


def inputs28(state):
    tr=state.get('troncon11')
    if not tr:raise ValueError('Définir un tronçon.')
    geo=state.get('gis15');design=design23_current(state);gid=reach_geometry_id(tr);saved=state.get('config17saved')
    if state.get('design23') and design is None:raise ValueError('Tracé restauré incompatible : vérifier le reméandrage.')
    if saved and saved[0]!=gid:raise ValueError('Réglages V17 périmés : les actualiser avant l’évaluation.')
    cfg=saved[1] if saved else {};before,after,cfg=annex26_settings(tr,geo,design,cfg)
    return tr,geo,design,cfg,before,after


def signature28(state,record):
    tr,geo,design,cfg,*_=inputs28(state)
    ann=annex26_current(state);sed=current27(state);a=state.get('annex26saved')
    return hashlib.sha256(json.dumps([reach_geometry_id(tr),geo,design,cfg,config28(record),a[1] if a and a[0]==reach_geometry_id(tr) else None,ann[0] if ann else None,sed[0] if sed else None],sort_keys=True,allow_nan=False).encode()).hexdigest()


def _average28(pk,v):
    pk=np.asarray(pk,float);v=np.asarray(v,float)
    if len(pk)<2 or not np.isfinite(v).all() or not np.isfinite(pk).all() or (np.diff(pk)<=0).any():return np.nan
    return float(np.sum(np.diff(pk)*(v[:-1]+v[1:])/2)/(pk[-1]-pk[0]))


def _objective28(a,b,key,record,eligible=True):
    target=record['targets'].get(key);delta=b-a if np.isfinite([a,b]).all() else np.nan
    if not target:return 'Sans objectif',np.nan,'—'
    mode=target['mode'];value=target['value'];measure=delta if mode.startswith('Variation') else b
    if not eligible or not np.isfinite(measure):return 'Non évaluable',value,mode
    return ('Atteint' if (measure>=value if mode in ('Minimum après','Variation minimale') else measure<=value) else 'Non atteint'),value,mode


def run28(state,record):
    r=config28(record);tr,geo,design,cfg,before,after=inputs28(state);q=r['q'];rows=[];details=[];notes=[];hs=[]
    def add(key,a=np.nan,b=np.nan,source='',eligible=True):
        _,group,label,unit=next(x for x in METRICS28 if x[0]==key);a=float(a);b=float(b);status,value,mode=_objective28(a,b,key,r,eligible)
        rows.append({'ID':key,'Domaine':group,'Indicateur':label,'Unité':unit,'Avant':a,'Après':b,'Écart':b-a if np.isfinite([a,b]).all() else np.nan,'Objectif':mode,'Seuil':value,'État objectif':status,'Source / limites':source})
    for ss,w,label in [(before,'avant','Avant'),(after,'apres','Après')]:
        h=profile17(ss,w,q,cfg);hs.append(h)
        for item,(_,hr) in zip(ss,h.iterrows()):
            d={'Section':item['section'],'PK (m)':item['pk_m'],'Scénario':label,'État':hr['État'],'Cote eau (m)':hr['Cote eau (m)'],'Profondeur max (m)':hr['Profondeur max (m)'],'Vitesse (m/s)':hr['Vitesse (m/s)'],'Section active (m²)':hr['Section active (m²)'],'Surface plage (m²)':np.nan,'CV vitesse':np.nan,'Débit majeur (%)':np.nan}
            if hr['État']=='OK':
                try:
                    s=item[w];grain={'D16 (mm)':20.,'D50 (mm)':20.,'D84 (mm)':20.,'rho_s':2650.,'theta_c':.045,'fraction_grains':1.,'loi':'Aucune','non_cohesif':False}
                    m,parts=sed18_section(s,float(hr['Cote eau (m)']),float(hr['Débit (m³/s)']),cfg['zones'].get(item['section']+'|'+w,()),cfg['factor'],cfg['weighted'],grain,r['ranges'])
                    d.update({'Surface plage (m²)':sum(x['Surface dans les plages (m²)'] for x in parts),'CV vitesse':m['CV vitesse panneaux'],'Débit majeur (%)':m['Débit majeur (%)']})
                except (ValueError,TypeError,KeyError) as e:notes.append('Panneaux '+label+' '+item['section']+' : '+str(e))
            details.append(d)
    tab=pd.DataFrame(details);hyd=pd.concat(hs,ignore_index=True);aa,bb=[tab[tab.Scénario==w].reset_index(drop=True) for w in ('Avant','Après')]
    complete=hyd['État'].eq('OK').all();notes.append(f"Hydraulique : {hyd['État'].eq('OK').sum()}/{len(hyd)} sections-scénarios résolues, Q amont = {q:g} m³/s, condition aval {cfg['mode']}.")
    if design:
        m=design23_metrics(geo,design,tr['sections']);add('length',m['length0'],m['length1'],'Axes SIG V23');add('sinu',m['sinu0'],m['sinu1'],'Axes SIG V23');notes.append('Reméandrage : profils appariés par identifiant, positions spatiales potentiellement différentes.')
    elif geo:
        valid=gis_validate(geo,tr['sections']);l,_,s=gis_metrics(valid['axis']);add('length',l,l,'Axe SIG commun (pas de tracé restauré distinct)');add('sinu',s,s,'Axe SIG commun')
    else:
        l=before[-1]['pk_m']-before[0]['pk_m'];add('length',l,l,'Chaînage du tronçon commun');add('sinu',source='Aucun axe SIG')
    def mean(d,k):return _average28(d['PK (m)'],d[k]) if complete else np.nan
    def pct(d):
        a=mean(d,'Surface plage (m²)');b=mean(d,'Section active (m²)');return 100*a/b if np.isfinite([a,b]).all() and b>0 else np.nan
    add('depth',mean(aa,'Profondeur max (m)'),mean(bb,'Profondeur max (m)'),'V17 · moyenne pondérée par longueur')
    add('velocity',mean(aa,'Vitesse (m/s)'),mean(bb,'Vitesse (m/s)'),'V17 · moyenne pondérée par longueur')
    add('rise',0 if complete else np.nan,float(max(0,(bb['Cote eau (m)']-aa['Cote eau (m)']).max())) if complete else np.nan,'Hausse positive maximale aux sections appariées ; pas une carte d’inondation')
    add('habitat',pct(aa),pct(bb),'V17 · intégration des sections mouillées dans les plages ; proxy volumique')
    add('cv',mean(aa,'CV vitesse'),mean(bb,'CV vitesse'),'V17 · moyenne pondérée par longueur')
    add('major',mean(aa,'Débit majeur (%)'),mean(bb,'Débit majeur (%)'),'V17 · débit par panneau ; pas une preuve de connexion longitudinale')
    ann=state.get('annex26saved');ann_record=ann[1] if ann and ann[0]==reach_geometry_id(tr) else None
    if ann_record and complete:
        rr=annex26_config(tr,ann_record);av=annex26_row(hs[0],rr,'Avant');ap=annex26_row(hs[1],rr,'Après');add('entry',av[2],ap[2],'Seuil V26 · recalcul au débit V28')
    else:add('entry',source='Annexe non définie / incompatible ou hydraulique incomplète')
    current=annex26_current(state);stats=current[7] if current else None
    if stats is not None and len(stats)==2:
        d=stats.set_index('Scénario');coverage=float(d['Couverture commune / période (%)'].min());f=d['Fréquence sur jours communs (%)'];raw=state['rawhyd10'];add('connected',f['Avant'],f['Après'],f"V26 · {raw[2]} à {raw[3]} · couverture commune {coverage:.1f} %",coverage>=r['coverage']);notes.append(f'Fréquence V26 : couverture {coverage:.1f} %, minimum choisi {r["coverage"]:g} %.')
    else:add('connected',source='Chronique et calcul V26 compatible nécessaires')
    if design and design['axis']!=design['base']:
        for key in ('cut','fill'):add(key,source='Non estimable : axes distincts, pas de terrain commun pour le terrassement global')
    else:
        try:
            areas=[earthwork(x['avant'],x['apres']) for x in before];pk=[x['pk_m'] for x in before];L=pk[-1]-pk[0];ok=all(x['same_extent'] for x in areas)
        except ValueError:ok=False
        for key,field in [('cut','cut'),('fill','fill')]:add(key,0 if ok else np.nan,_average28(pk,[x[field] for x in areas])*L if ok else np.nan,'Moyenne des aires extrêmes, emprises communes déclarées' if ok else 'Emprises transversales incompatibles')
    sed=current27(state)
    if sed and np.isclose(sed[1]['q'],q,rtol=0,atol=1e-8):
        _,sr,biefs,sums,*_=sed;sums=sums.set_index('Scénario');warn=bool(sums['Biefs en alerte'].sum());src=f"V27 · {sr['hours']:g} h · {sr['law']} · hydraulique figée"+(' · alerte >20 % profondeur' if warn else '')
        for key,field in [('erosion','Déblai potentiel (m³)'),('deposit','Dépôt potentiel (m³)')]:add(key,sums.loc['Avant',field],sums.loc['Après',field],src,not warn)
        dz=biefs.groupby('Scénario')['Épaisseur équivalente (m)'].apply(lambda x:x.abs().max());add('dz',dz['Avant'],dz['Après'],src,not warn)
    else:
        for key in ('erosion','deposit','dz'):add(key,source='Bilan V27 compatible au même débit requis')
    if not complete:notes.append('Hydraulique incomplète : aucun agrégat hydraulique global, ni évaluation de seuil d’annexe instantanée.')
    return pd.DataFrame(rows),tab,hyd,notes


def current28(state):
    v=state.get('result28');r=state.get('config28saved');tr=state.get('troncon11')
    try:return v if v and r and tr and r[0]==reach_geometry_id(tr) and (not state.get('project6') or np.isclose(float(r[1]['q']),float(state['project6']['Q']),rtol=0,atol=1e-10)) and v[0]==signature28(state,r[1]) else None
    except (ValueError,KeyError,TypeError):return None


def fig28(result):
    rows=result[0];f=make_subplots(rows=2,cols=2,subplot_titles=('Profondeur maximale (m)','Vitesse moyenne (m/s)','Volume actif dans les plages (%)','Débit en lit majeur (%)'))
    for i,key in enumerate(('depth','velocity','habitat','major')):
        r=rows[rows.ID==key].iloc[0]
        for label,color in [('Avant','#087BA5'),('Après','#648D3D')]:
            f.add_trace(go.Bar(x=[label],y=[r[label]],name=label,marker_color=color,legendgroup=label,showlegend=i==0,hovertemplate='%{y:.3g}<extra></extra>'),row=i//2+1,col=i%2+1)
    f.update_layout(height=470,legend=dict(orientation='h'),margin=dict(l=40,r=20,t=70,b=30));return f


def export28(record,result,state=None):
    buf=io.BytesIO();rows,details,hyd,notes=result
    with pd.ExcelWriter(buf,engine='openpyxl') as w:
        if state is not None:
            rows=annotated28_32(rows,state,record);details=annotated28_32(details,state,record);hyd=annotated28_32(hyd,state,record)
            pd.DataFrame([{'Champ':k,'Valeur':json.dumps(v,ensure_ascii=False)} for k,v in provenance28_32(state,record).items()]).to_excel(w,sheet_name='Provenance',index=False)
        rows.to_excel(w,sheet_name='Indicateurs',index=False);details.to_excel(w,sheet_name='Sections',index=False);hyd.to_excel(w,sheet_name='Hydraulique',index=False);pd.DataFrame({'Hypothèses':[LIMITS28,*notes],'Paramètres':[json.dumps(record,ensure_ascii=False)]+['']*len(notes)}).to_excel(w,sheet_name='Hypothèses',index=False)
    return buf.getvalue()


def report28(pdf,state):
    v=current28(state)
    if not v:return
    from matplotlib.figure import Figure
    import textwrap
    _,record,result=v;rows,_,_,notes=result
    for start in range(0,len(rows),8):
        f=Figure(figsize=(8.27,11.69));f.text(.08,.95,'Évaluation multicritère | V28',fontsize=17,weight='bold',color='#06464B');f.text(.08,.91,f"Q amont = {record['q']:g} m³/s · objectifs utilisateur, sans note globale",fontsize=10)
        a=f.add_axes([.08,.40,.84,.46]);a.axis('off');d=rows.iloc[start:start+8]
        def fmt(x):return f'{x:.3g}' if np.isfinite(x) else '—'
        cells=[[ '\n'.join(textwrap.wrap(x['Indicateur'],32))+'\n('+x['Unité']+')',fmt(x['Avant']),fmt(x['Après']),x['État objectif']+('\n'+x['Objectif']+'\n'+fmt(x['Seuil']) if x['Objectif']!='Sans objectif' else '')] for _,x in d.iterrows()]
        t=a.table(cellText=cells,colLabels=['Indicateur','Avant','Après','Objectif'],colWidths=[.49,.14,.14,.23],cellLoc='left',bbox=[0,0,1,1]);t.auto_set_font_size(False);t.set_fontsize(9)
        for (i,j),c in t.get_celld().items():c.set_edgecolor('#dbe3e5');c.set_facecolor('#06464B' if i==0 else '#f5f7f6');c.get_text().set_color('white' if i==0 else '#17343b')
        f.text(.08,.35,'Hypothèses et limites',fontsize=11,weight='bold');f.text(.08,.32,'\n'.join(textwrap.wrap(LIMITS28,102)),fontsize=8,va='top',linespacing=1.4);f.text(.08,.14,'\n'.join(textwrap.wrap(notes[0],100)),fontsize=9,va='top');pdf.savefig(f)


def v28_tests():
    checks=[]
    def ck(n,v):checks.append({'Test':'V28 : '+n,'Réussi':bool(v)})
    p,s=territory22_example();tr=s['troncon11'];geo=s['gis15'];gid=reach_geometry_id(tr)
    r=config28(dict(q=20,targets={'rise':{'mode':'Maximum après','value':.1},'habitat':{'mode':'Variation minimale','value':0},'connected':{'mode':'Minimum après','value':50},'erosion':{'mode':'Maximum après','value':100}}))
    res=run28(s,r);d=res[0].set_index('ID');ck('quinze indicateurs',len(d)==15 and d.index.is_unique);ck('dix états hydrauliques',res[2]['État'].eq('OK').all() and len(res[2])==10);ck('plages bornées',d.loc['habitat',['Avant','Après']].between(0,100).all());ck('pondération trapézoïdale',np.isclose(_average28([0,2,10],[0,2,10]),5));ck('objectif atteint',d.loc['rise','État objectif']=='Atteint');ck('objectif non atteint',_objective28(1,2,'rise',r)[0]=='Non atteint');ck('données manquantes non assimilées à zéro',np.isnan(d.loc['erosion','Après']) and d.loc['erosion','État objectif']=='Non évaluable');ck('sans objectif par défaut',d.loc['depth','État objectif']=='Sans objectif');ck('terrassement connu',d.loc['cut','Après']>0);ck('graphique',len(fig28(res).data)==8);ck('Excel',export28(r,res)[:2]==b'PK')
    s['config28saved']=(gid,r);s['result28']=(signature28(s,r),r,res);ck('résultat valide',current28(s) is not None);ck('JSON objectifs',read_workspace(workspace_bytes(p,s))[1]['config28saved'][1]==r)
    s['config28saved']=(gid,dict(r,q=30));ck('changement du débit invalide résultat',current28(s) is None);s['config28saved']=(gid,r)
    a=annex26_config(tr,dict(name='Annexe fictive',side='Gauche',inlet='P02',outlet='P04',crest0=102.,crest1=100.8,exit0=102.,exit1=100.8,width0=2.,width1=3.,coeff=1.5));qs=[10.,20.,30.];cfg=s.get('config17saved',(None,{}))[1];curve=annex26_curve(tr,geo,None,a,qs,cfg);raw=(pd.DataFrame({'date':pd.date_range('2026-01-01',periods=4),'Q':[20,20,20,100]}),'Fictif',pd.Timestamp('2026-01-01').date(),pd.Timestamp('2026-01-05').date());day,stats=annex26_daily(curve,a,raw[0],raw[2],raw[3]);s['rawhyd10']=raw;s['annex26saved']=(gid,a);s['annex26result']=(annex26_signature(tr,geo,None,a,qs,cfg,raw),a,qs,cfg,True,curve,day,stats)
    ck('nouvelle source invalide tableau',current28(s) is None);v=run28(s,r)[0].set_index('ID');ck('connexion calculée au débit choisi',v.loc['entry','Avant']<0<v.loc['entry','Après']);ck('couverture insuffisante : objectif non évaluable',v.loc['connected','État objectif']=='Non évaluable' and v.loc['connected','Après']==100)
    v=run28(s,dict(r,coverage=50))[0].set_index('ID');ck('objectif connexion sur couverture choisie',v.loc['connected','État objectif']=='Atteint')
    sr=config27(tr,dict(q=20,hours=1,rho=2650,upstream=.05,law='MPM-WP',confirmed=True,cells=defaults27(tr,5).to_dict('records')));b,t,h=run27(tr,geo,None,sr,cfg);s['config27saved']=(gid,sr);s['result27']=(signature27(tr,geo,None,sr,cfg),sr,b,t,h,cfg);v=run28(s,r)[0].set_index('ID');ck('bilan sédimentaire même débit',np.isclose(v.loc['erosion','Après'],t.iloc[1]['Déblai potentiel (m³)']));v=run28(s,dict(r,q=30))[0].set_index('ID');ck('bilan autre débit exclu',np.isnan(v.loc['erosion','Après']))
    s['design23']=dict(base=geo['axis'],axis=design23_generate(geo['axis'],20,2),name='Essai');v=run28(s,r)[0].set_index('ID');ck('reméandrage pris en compte',v.loc['length','Après']>v.loc['length','Avant']);ck('terrassement global non extrapolé',np.isnan(v.loc['cut','Après']));ck('ancien bilan sédimentaire exclu',np.isnan(v.loc['erosion','Après']))
    s.pop('design23');s['config17saved']=(gid,dict(cfg,mode='cote',stage=10000));v=run28(s,r)[0].set_index('ID');ck('hydraulique incomplète exclue',np.isnan(v.loc['depth','Après']) and v.loc['rise','État objectif']=='Non évaluable')
    s['config17saved']=('obsolete',cfg)
    try:run28(s,r);ck('réglages hydrauliques périmés refusés',False)
    except ValueError:ck('réglages hydrauliques périmés refusés',True)
    try:config28(dict(r,ranges=[1,0,1,2]));ck('plages invalides refusées',False)
    except ValueError:ck('plages invalides refusées',True)
    return pd.DataFrame(checks)


def all_tests28():return pd.concat([all_tests27(),v28_tests()],ignore_index=True)

# V29 : graphe fluvial orienté, géométrie et profils par arête. Pas de solveur de réseau.
LIMITS29 = ('Réseau topologique préparatoire, sans répartition hydraulique des débits. '
            'Chaque chenal est orienté amont → aval. Les croisements doivent être scindés en nœuds. '
            'Un seul réseau géographique avec profils avant/après par chenal ; changement de topologie entre scénarios non géré. '
            'Les modèles historiques sur axe unique restent indépendants. Aucun débit de réseau n’est calculé en V29.')

def empty29():
    return {'nodes':{},'edges':{},'fictif':False,'source':''}


def _id29(value):
    import re
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,39}',value):
        raise ValueError('Identifiant : 1 à 40 lettres ASCII, chiffres, tirets ou underscores.')
    return value


def _coord29(pt):
    a=np.asarray(pt,dtype=float)
    if a.shape!=(2,) or not np.isfinite(a).all() or abs(a[0])>180 or abs(a[1])>85:
        raise ValueError('Coordonnées WGS84 [longitude, latitude] invalides.')
    return a.tolist()


def _projection29(nodes):
    from pyproj import CRS, Transformer
    a=np.asarray(list(nodes.values()),float)
    lon,lat=a.mean(axis=0)
    if np.ptp(a[:,0])>180:raise ValueError('Passage de l’antiméridien non pris en charge.')
    crs=CRS.from_proj4(f'+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs')
    return Transformer.from_crs('EPSG:4326',crs,always_xy=True),Transformer.from_crs(crs,'EPSG:4326',always_xy=True)


def _length29(axis):
    # Même convention de distance que le module SIG existant (projection locale métrique).
    return float(gis_metrics(axis)[0])


def _distance29(a,b):
    from pyproj import Geod
    return float(Geod(ellps='WGS84').inv(*a,*b)[2])


def _profile29(raw,length):
    if raw is None:return None
    tr=troncon_unpack(raw)
    s=tr['sections']; span=s[-1]['pk_m']-s[0]['pk_m']
    if abs(s[0]['pk_m'])>.001 or abs(span-length)>max(.1,.001*length):
        raise ValueError('Les profils doivent commencer au PK 0 et couvrir la longueur du chenal (tolérance 0,1 m ou 0,1 %).')
    return json.loads(json.dumps(troncon_pack(tr),allow_nan=False))


def validate29(net):
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union
    if not isinstance(net,dict) or not isinstance(net.get('nodes'),dict) or not isinstance(net.get('edges'),dict):raise ValueError('Format de réseau invalide.')
    if len(net['nodes'])>100 or len(net['edges'])>60:raise ValueError('60 chenaux et 100 nœuds maximum.')
    nodes={_id29(k):_coord29(v) for k,v in net['nodes'].items()}
    edges={}; npts=0; total_profiles=0
    for k,e in net['edges'].items():
        _id29(k); u,v=e['u'],e['v']
        if u not in nodes or v not in nodes or u==v:raise ValueError('Extrémités de chenal invalides ou boucle sur un seul nœud.')
        a=axis23_checked(e['axis']); npts+=len(a)
        if npts>20000:raise ValueError('20 000 sommets cartographiques maximum.')
        if _distance29(a[0],nodes[u])>.01 or _distance29(a[-1],nodes[v])>.01:raise ValueError('Extrémités non raccordées exactement aux nœuds.')
        a[0]=nodes[u];a[-1]=nodes[v]
        a=axis23_checked(a); length=_length29(a)
        if length<1:raise ValueError('Longueur de chenal minimale : 1 m.')
        prof=_profile29(e.get('profiles'),length)
        if prof:
            total_profiles+=sum(len(s['avant']['x'])+len(s['apres']['x']) for s in prof['sections'])
        if total_profiles>100000:raise ValueError('100 000 points topographiques maximum sur le réseau.')
        edges[k]={'u':u,'v':v,'axis':a,'profiles':prof,'source':str(e.get('source',''))[:200]}
    used={e[q] for e in edges.values() for q in ('u','v')}
    if set(nodes)!=used:raise ValueError('Nœud isolé : chaque nœud doit appartenir à un chenal.')
    if nodes:
        fwd,_=_projection29(nodes)
        xy={k:Point(*fwd.transform(*p)) for k,p in nodes.items()}
        ids=list(nodes)
        for i,k in enumerate(ids):
            for j in ids[:i]:
                if xy[k].distance(xy[j])<.01:raise ValueError('Deux nœuds sont confondus.')
        lines={k:LineString(np.column_stack(fwd.transform(*np.asarray(e['axis']).T))) for k,e in edges.items()}
        if any(not l.is_simple for l in lines.values()):raise ValueError('Chenaux auto-intersectés.')
        if sum(l.length for l in lines.values())>300000:raise ValueError('Longueur cumulée maximale : 300 km.')
        for i,k in enumerate(edges):
            e=edges[k]
            for j in list(edges)[:i]:
                o=edges[j]; inter=lines[k].intersection(lines[j])
                if inter.is_empty:continue
                common={e['u'],e['v']}&{o['u'],o['v']}
                if not common or inter.length>1e-6 or not unary_union([xy[n].buffer(.03) for n in common]).covers(inter):
                    raise ValueError(f'Croisement ou recouvrement non raccordé : {j} / {k}. Scinder les chenaux au nœud avant de les relier.')
    # Tri topologique (les cycles orientés sont exclus de ce premier modèle).
    ins={n:0 for n in nodes}; outgoing={n:[] for n in nodes}
    for e in edges.values():ins[e['v']]+=1;outgoing[e['u']].append(e['v'])
    queue=[n for n in nodes if ins[n]==0]; visited=[]
    while queue:
        n=queue.pop(0);visited.append(n)
        for v in outgoing[n]:
            ins[v]-=1
            if ins[v]==0:queue.append(v)
    if len(visited)!=len(nodes):raise ValueError('Cycle orienté détecté : vérifier les sens amont → aval.')
    return {'nodes':nodes,'edges':edges,'fictif':net.get('fictif') is True,'source':str(net.get('source',''))[:200]}


def _next29(keys,prefix):
    i=1
    while f'{prefix}{i:02d}' in keys:i+=1
    return f'{prefix}{i:02d}'


def add29(net,axis,name=None,tolerance=5.,source='Dessin manuel'):
    import copy
    net=copy.deepcopy(validate29(net));a=axis23_checked(axis); tol=float(tolerance)
    if not np.isfinite(tol) or not 0<=tol<=100:raise ValueError('Tolérance de raccordement entre 0 et 100 m.')
    k=_id29(name or _next29(net['edges'],'C'))
    if k in net['edges']:raise ValueError('Identifiant de chenal déjà utilisé.')
    endpoints=[]
    for pos in (0,-1):
        distances=sorted((_distance29(a[pos],p),n) for n,p in net['nodes'].items())
        near=[(d,n) for d,n in distances if d<=tol+1e-7]
        if len(near)>1:raise ValueError('Plusieurs nœuds dans la tolérance : réduire la tolérance ou préciser le dessin.')
        if near:n=near[0][1];a[pos]=net['nodes'][n]
        else:n=_next29(net['nodes'],'N');net['nodes'][n]=a[pos]
        endpoints.append(n)
    net['edges'][k]={'u':endpoints[0],'v':endpoints[1],'axis':a,'profiles':None,'source':source}
    return validate29(net)


def delete29(net,name):
    net=validate29(net)
    if name not in net['edges']:raise ValueError('Chenal introuvable.')
    del net['edges'][name];used={e[q] for e in net['edges'].values() for q in ('u','v')};net['nodes']={n:p for n,p in net['nodes'].items() if n in used}
    return validate29(net)


def split29(net,name,pk):
    from shapely.geometry import LineString
    net=validate29(net);e=net['edges'][name]
    if e['profiles']:raise ValueError('Retirer les profils avant de scinder ce chenal ; leurs PK changeraient.')
    xy,d,fwd,back=gis_projection(e['axis']); c=np.r_[0,np.cumsum(d)];pk=float(pk)
    if not np.isfinite(pk) or not 1<=pk<=c[-1]-1:raise ValueError('Le nœud doit être à au moins 1 m des extrémités.')
    i=int(np.searchsorted(c,pk,side='right')-1);q=xy[i]+(xy[i+1]-xy[i])*(pk-c[i])/d[i];pt=list(map(float,back.transform(*q)))
    first=[p for p,t in zip(e['axis'],c) if t<pk-.01]+[pt];second=[pt]+[p for p,t in zip(e['axis'],c) if t>pk+.01]
    # Raccordement exactement sur le nouveau nœud, sans supprimer les nœuds existants.
    n=_next29(net['nodes'],'N');net['nodes'][n]=pt;new=_next29(net['edges'],'C')
    net['edges'][name]=dict(e,v=n,axis=first);net['edges'][new]=dict(e,u=n,axis=second)
    return validate29(net)


def attach29(net,name,sections,reference,source,aligned=False):
    net=validate29(net);e=net['edges'][name]
    if not str(reference).strip():raise ValueError('Renseigner le référentiel vertical, y compris pour un exemple fictif.')
    e['profiles']=_profile29(troncon_pack(dict(sections=sections,reference=reference,source=source,aligned=aligned)),_length29(e['axis']))
    return validate29(net)


def network29_tables(net):
    net=validate29(net);edges=net['edges'];nodes=net['nodes'];inc={n:[] for n in nodes};out={n:[] for n in nodes}
    for k,e in edges.items():out[e['u']].append(k);inc[e['v']].append(k)
    seen=set();components=0
    for n in nodes:
        if n in seen:continue
        components+=1;todo=[n];seen.add(n)
        while todo:
            cur=todo.pop()
            for k in inc[cur]+out[cur]:
                for v in (edges[k]['u'],edges[k]['v']):
                    if v not in seen:seen.add(v);todo.append(v)
    nr=[];er=[]
    for n,p in nodes.items():
        i,o=len(inc[n]),len(out[n]);kind='Bifurcation / confluence' if i>1 and o>1 else 'Bifurcation' if o>1 and i else 'Confluence' if i>1 and o else 'Entrée' if not i else 'Sortie' if not o else 'Jonction'
        nr.append([n,kind,i,o,', '.join(inc[n]),', '.join(out[n]),*p])
    for k,e in edges.items():
        length,_,sinu=gis_metrics(e['axis']);p=e['profiles'];er.append([k,e['u'],e['v'],length,sinu,len(p['sections']) if p else 0,p['reference'] if p else '',p['source'] if p else '',e['source']])
    return pd.DataFrame(nr,columns=['Nœud','Type','Entrants','Sortants','Chenaux entrants','Chenaux sortants','lon','lat']),pd.DataFrame(er,columns=['Chenal','Amont','Aval','Longueur (m)','Sinuosité','Sections','Référentiel','Source profils','Source axe']),components


def geojson29(net):
    net=validate29(net); features=[]
    for n,p in net['nodes'].items():features.append({'type':'Feature','geometry':{'type':'Point','coordinates':p},'properties':{'id':n,'type':'noeud','fictif':net['fictif']}})
    for k,e in net['edges'].items():features.append({'type':'Feature','geometry':{'type':'LineString','coordinates':e['axis']},'properties':{'id':k,'type':'chenal','amont':e['u'],'aval':e['v'],'longueur_m':_length29(e['axis']),'fictif':net['fictif']}})
    return json.dumps({'type':'FeatureCollection','features':features},ensure_ascii=False,allow_nan=False).encode()


def import29(raw,tolerance=5.):
    if len(raw)>2_000_000:raise ValueError('GeoJSON limité à 2 Mo.')
    d=json.loads(raw)
    if 'crs' in d:raise ValueError('GeoJSON WGS84 uniquement, sans CRS personnalisé.')
    fs=d['features'] if d.get('type')=='FeatureCollection' else [d]
    net=empty29(); net['source']='Import GeoJSON : provenance à documenter'
    for f in fs:
        g=f.get('geometry',f);t=g.get('type');props=f.get('properties') or {}
        if t=='Point':continue
        if t!='LineString':raise ValueError('Import : LineString uniquement (les points sont ignorés). Scinder préalablement aux jonctions.')
        name=props.get('id');net=add29(net,[p[:2] for p in g['coordinates']],name,tolerance,'GeoJSON')
        if props.get('fictif') is True:net['fictif']=True
    if not net['edges']:raise ValueError('Aucun chenal importé.')
    return validate29(net)


def example29():
    from pyproj import CRS, Transformer
    inv=Transformer.from_crs(CRS.from_proj4('+proj=aeqd +lat_0=43.36 +lon_0=-1.4 +datum=WGS84 +units=m'), 'EPSG:4326', always_xy=True)
    def axis(p):return [list(map(float,inv.transform(*q))) for q in p]
    net=empty29();net['fictif']=True;net['source']='Réseau fictif : aucune rivière réelle représentée.'
    for name,p in [('Amont',[(0,0),(0,100)]),('Bras_G',[(0,100),(-35,180),(0,260)]),('Bras_D',[(0,100),(40,180),(0,260)]),('Aval',[(0,260),(0,380)])]:net=add29(net,axis(p),name,.05,'Démonstration fictive')
    return net


def map29(net,style='OpenStreetMap',draw=True,selected=None):
    import folium,html
    net=validate29(net);pts=list(net['nodes'].values());base=next(iter(net['edges'].values()))['axis'] if pts else None
    m=map23_leaflet(None,None,style,draw=draw)
    for k,e in net['edges'].items():
        folium.PolyLine([p[::-1] for p in e['axis']],color='#648D3D' if k==selected else '#087BA5',weight=6 if k==selected else 4,tooltip=html.escape(f'{k} : {e["u"]} → {e["v"]}')).add_to(m)
        # Flèche au milieu du dernier segment : marqueur de sens par texte, sans extension JS additionnelle.
        folium.PolyLine([p[::-1] for p in e['axis']],color='#ffffff',weight=1,dash_array='4 8',interactive=False).add_to(m)
    for n,p in net['nodes'].items():folium.CircleMarker(p[::-1],radius=6,color='#06464B',fill=True,fill_opacity=1,tooltip=n).add_to(m)
    if pts:m.fit_bounds([p[::-1] for e in net['edges'].values() for p in e['axis']],padding=(35,35))
    return m


def export29(net):
    net=validate29(net);n,e,c=network29_tables(net);buf=io.BytesIO()
    import zipfile
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('reseau.geojson',geojson29(net));z.writestr('reseau.json',json.dumps(net,ensure_ascii=False,allow_nan=False));z.writestr('noeuds.csv',n.to_csv(index=False));z.writestr('chenaux.csv',e.to_csv(index=False));z.writestr('LIRE.txt',LIMITS29+'\nSource : '+net['source'])
        for k,r in net['edges'].items():
            if r['profiles']:z.writestr('profils/'+k+'.csv',troncon_frame(troncon_unpack(r['profiles'])['sections']).to_csv(index=False))
    return buf.getvalue()


def report29(pdf,state):
    if not state.get('network29',{}).get('edges'):return
    from matplotlib.figure import Figure
    import textwrap
    net=validate29(state['network29']);n,e,c=network29_tables(net);f=Figure(figsize=(8.27,11.69));f.text(.09,.94,'Réseau fluvial | V29',fontsize=20,weight='bold',color='#06464B');f.text(.09,.89,f'{len(n)} nœuds · {len(e)} chenaux · {c} composante(s) · {e["Longueur (m)"].sum():.1f} m cumulés',fontsize=11)
    ax=f.add_axes([.12,.33,.76,.49]);fwd,_=_projection29(net['nodes'])
    for k,r in net['edges'].items():
        x,y=fwd.transform(*np.asarray(r['axis']).T);ax.plot(x,y,color='#087BA5',lw=2);ax.text(x[len(x)//2],y[len(y)//2],k,fontsize=7)
    for k,p in net['nodes'].items():
        x,y=fwd.transform(*p);ax.scatter(x,y,color='#06464B',s=14);ax.annotate(k,(x,y),xytext=(4,4),textcoords='offset points',fontsize=7)
    ax.set_aspect('equal');ax.set(xlabel='Est local (m)',ylabel='Nord local (m)');ax.grid(alpha=.2)
    f.text(.09,.26,'Source : '+net['source'][:140],fontsize=9);f.text(.09,.22,'\n'.join(textwrap.wrap(LIMITS29,96)),fontsize=9,va='top');pdf.savefig(f)


def v29_tests():
    out=[]
    def ck(name,v):out.append({'Test':'V29 : '+name,'Réussi':bool(v)})
    def refuses(fn):
        try:fn();return False
        except (ValueError,TypeError,KeyError):return True
    net=example29();n,e,c=network29_tables(net)
    ck('4 chenaux, 4 nœuds',len(e)==len(n)==4);ck('bifurcation identifiée',sum(n.Type=='Bifurcation')==1);ck('confluence identifiée',sum(n.Type=='Confluence')==1);ck('réseau connexe',c==1)
    ck('aucune donnée de débit fabriquée',not any('Débit' in col for col in e.columns));ck('longueurs positives',e['Longueur (m)'].gt(0).all());ck('sinuosités >= 1',e.Sinuosité.ge(1-1e-10).all());ck('exemple fictif identifié',net['fictif'])
    a=net['edges']['Amont']['axis'];L=_length29(a);single=add29(empty29(),a,'A',0.);split=split29(single,'A',L/2);ns,es,cs=network29_tables(split)
    ck('scission crée une jonction',len(ns)==3 and len(es)==2 and sum(ns.Type=='Jonction')==1);ck('longueur conservée lors de la scission',abs(es['Longueur (m)'].sum()-L)<.001);ck('mutation absente',len(single['edges'])==1)
    ck('recouvrement refusé',refuses(lambda:add29(single,a,'B',0.)))
    ck('cycle orienté refusé',refuses(lambda:add29(net,[net['nodes']['N04'],[-1.402,43.362],net['nodes']['N01']],'Retour',.01)))
    ck('scission près de l’extrémité refusée',refuses(lambda:split29(single,'A',.1)))
    g=generate_troncon(default_profile(),default_profile(True),3,0.,L,100.,100.,.001,.001);withp=attach29(single,'A',g,'Fictif','Fictif',True)
    ck('profils appariés par chenal',len(withp['edges']['A']['profiles']['sections'])==3);ck('scission avec profils refusée',refuses(lambda:split29(withp,'A',L/2)))
    ck('référentiel vide refusé',refuses(lambda:attach29(single,'A',g,'','test')));ck('longueur de profils incohérente refusée',refuses(lambda:attach29(single,'A',generate_troncon(default_profile(),default_profile(True),3,0.,L*2,100.,100.,.001,.001),'Fictif','test')))
    ck('suppression nettoie nœuds orphelins',delete29(single,'A')==empty29());ck('import GeoJSON conserve 4 axes',len(import29(geojson29(net),.01)['edges'])==4)
    p,s=territory22_example();s['network29']=withp;raw=workspace_bytes(p,s);pp,ss=read_workspace(raw)
    ck('JSON conserve le réseau et profils',ss['network29']==withp and pp==p);ck('ancien JSON sans réseau compatible','network29' not in read_workspace(workspace_bytes(p,{}))[1]);ck('clé export dépend du réseau',export_key20(p,s)!=export_key20(p,{}))
    import zipfile
    with zipfile.ZipFile(io.BytesIO(export29(withp))) as z:ck('ZIP réseau et profils',set(['reseau.geojson','reseau.json','noeuds.csv','chenaux.csv','profils/A.csv']).issubset(z.namelist()))
    from pyproj import CRS,Transformer
    back=Transformer.from_crs(CRS.from_proj4('+proj=aeqd +lat_0=43.36 +lon_0=-1.4 +datum=WGS84 +units=m'),'EPSG:4326',always_xy=True)
    def coords(ls):return [list(back.transform(*pt)) for pt in ls]
    plain=add29(empty29(),coords([(0,0),(0,100)]),'A',0.)
    ck('croisement intérieur non raccordé refusé',refuses(lambda:add29(plain,coords([(-50,50),(50,50)]),'B',.01)))
    fork=split29(plain,'A',50.);fork=add29(fork,coords([(0,50),(50,75)]),'B',.1);ck('raccordement sur nœud créé',len(fork['nodes'])==4 and network29_tables(fork)[0].Sortants.max()==2)
    ck('carte Folium générable','Amont' in map29(net,'Sans fond').get_root().render())
    return pd.DataFrame(out)


def all_tests29():return pd.concat([all_tests28(),v29_tests()],ignore_index=True)


# V29.1 : démarrage explicite et simulation sur le tronçon commun.
def new_reach291(name='Exemple fictif – 400 m',length=400.,count=5,width=8.,depth=2.,slope=.001,n=.035,Q=5.,z=100.,talus=1.5):
    length,width,depth,slope,n,Q,z,talus=map(float,(length,width,depth,slope,n,Q,z,talus))
    if not np.isfinite([length,width,depth,slope,n,Q,z,talus]).all() or min(length,width,depth,talus)<=0:raise ValueError('Dimensions positives et finies requises.')
    b=width/2;bank=b+talus*depth;margin=max(2.,width);outer=depth+max(1.,depth)
    a=make_profile([-bank-margin,-bank,-b,b,bank,bank+margin],[outer,depth,0.,0.,depth,outer],-bank,bank,n,.06,.06,slope,'Géométrie synthétique estimée (non mesurée)')
    ss=generate_troncon(a,a,count,0.,length,z,z,slope,slope)
    return imported_reach291(name,ss,'Géométrie synthétique estimée (non mesurée)','Repère local fictif commun (m)',True,Q)

def imported_reach291(name,sections,source,reference,aligned,Q=5.):
    ss=validate_troncon(sections);name=str(name).strip();reference=str(reference).strip();source=str(source).strip()
    if not name or not source or not reference or not aligned:raise ValueError('Nom, origine et confirmation du référentiel commun requis.')
    p={'nom':'Projet sans titre','Q':5.,'d50':20.,'tc':.045,'avant':ss[0]['avant'],'apres':ss[0]['apres']}
    set_project_parameter(p,'nom',name);set_project_parameter(p,'Q',Q)
    tr=dict(sections=ss,reference=reference[:200],source=source[:200],aligned=True)
    return p,{'troncon11':tr,'metadata10':{'Origine et date des levés':source[:200],'Référentiel vertical':reference[:200]},'config17saved':(reach_geometry_id(tr),config17(ss,{'mode':'normal'}))}

def quick291(state):
    p=state['project6'];tr,geo,design,cfg,*_=inputs28(state);gid=reach_geometry_id(tr)
    saved=state.get('config28saved');r=config28(dict(saved[1],q=p['Q']) if saved and saved[0]==gid else {'q':p['Q']})
    sig=signature28(state,r);result=run28(state,r)
    state['config28saved']=(gid,r);state['result28']=(sig,r,result)
    # V17/V18 sur axe commun seulement. Ne pas attribuer une solution reméandrée à l'ancien axe.
    if design is None or design['axis']==design['base']:
        state['config17saved']=(gid,cfg);state['result17']=(signature17(tr,p,cfg),cfg,result[2].assign(Q_amont=float(p['Q'])))
    state.pop('report20',None);state.pop('zip20',None)
    return result

def v291_tests():
    rows=[]
    def ck(n,v):rows.append({'Test':'V29.1 : '+n,'Réussi':bool(v)})
    p,extra=new_reach291();state={'project6':p,'rev6':0,**extra};tr=state['troncon11'];ss=tr['sections']
    ck('état initial sans aménagement imposé',all(i['avant']==i['apres'] for i in ss));ck('SIG facultatif','gis15' not in state)
    r=quick291(state);ck('simulation de départ complète',r[2]['État'].eq('OK').all());ck('résultat V17 partagé',current17(tr,p,state) is not None);ck('évaluation V28 partagée',current28(state) is not None)
    # Réglages par défaut explicitement conservés pour une intervention géométrique compatible.
    preview=morph25_preview(tr,morph25_params('Mouille',200,320,.15,.5,.8));morph25_commit(state,preview)
    ck('intervention conserve état initial',all(i['avant']==j['avant'] for i,j in zip(ss,state['troncon11']['sections'])))
    ck('résultats invalidés',current28(state) is None and current17(state['troncon11'],p,state) is None)
    try:quick291(state);ck('réglages périmés non utilisés',False)
    except ValueError:ck('réglages périmés non utilisés',True)
    state.pop('config17saved');r=quick291(state);ck('recalcul après choix explicite des réglages standards',r[2]['État'].eq('OK').all())
    ck('profils modifiés réellement calculés',not np.allclose(r[2].loc[r[2].Scénario=='Avant','Profondeur max (m)'],r[2].loc[r[2].Scénario=='Après','Profondeur max (m)']))
    restored,extras=read_workspace(workspace_bytes(p,state));ck('réouverture JSON',restored==p and extras['troncon11']==state['troncon11']);ck('export multicritère',len(export28(state['config28saved'][1],r))>1000)
    morph25_undo(state);ck('annulation',state['troncon11']==tr)
    return pd.DataFrame(rows)

def all_tests291():return pd.concat([all_tests29(),v291_tests()],ignore_index=True)


# V29.2 — un clic pour recalculer une simulation après restauration.
def simple_config292(cfg):
    """Only geometry-independent settings may be carried forward automatically."""
    return (cfg.get('mode')=='normal'
            and not any(float(v[0])!=0 for v in cfg.get('inflows',{}).values())
            and not any(len(v) for v in cfg.get('zones',{}).values()))


def refresh_simple292(state):
    tr=state.get('troncon11');saved=state.get('config17saved')
    if not tr:return False
    gid=reach_geometry_id(tr)
    obj=state.get('config28saved')
    if obj and obj[0]!=gid:state['config28saved']=(gid,config28(obj[1]))
    if not saved or saved[0]==gid:return False
    try:
        if not simple_config292(saved[1]):return False
        # Zero lateral inputs need no section bindings. Dormant rating has no effect.
        cfg=config17(tr['sections'],dict(saved[1],inflows={},zones={}))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError):return False
    state['config17saved']=(gid,cfg)
    morph25_invalidate(state)
    return True


def calculate292(state,choice='current'):
    """Validate settings, run and commit results together; never silently drop advanced settings."""
    if choice not in ('current','normal','reuse'):raise ValueError('Choix hydraulique inconnu.')
    tr=state.get('troncon11')
    if not tr:raise ValueError('Créer ou importer un tronçon avant le calcul.')
    draft=dict(state);gid=reach_geometry_id(tr);saved=draft.get('config17saved')
    if choice=='normal':
        draft['config17saved']=(gid,config17(tr['sections'],{'mode':'normal'}))
    elif choice=='reuse':
        if not saved:raise ValueError('Aucun réglage précédent à réutiliser.')
        draft['config17saved']=(gid,config17(tr['sections'],saved[1]))
    else:
        refresh_simple292(draft)
    if choice in ('normal','reuse') and draft.get('config17saved')!=saved:
        morph25_invalidate(draft)
    # The evaluation targets are independent of topography and remain explicitly editable.
    old=draft.get('config28saved')
    if old:draft['config28saved']=(gid,config28(dict(old[1],q=draft['project6']['Q'])))
    result=quick291(draft)
    # Discard dependent results only if their hydraulic signature no longer matches.
    for key in ('result18','result19','annex26result','result27','report20','zip20','mesh24result','mesh24download','hyd23result'):
        if key not in draft:state.pop(key,None)
    for key in ('config17saved','result17','config28saved','result28'):
        if key in draft:state[key]=draft[key]
        else:state.pop(key,None)
    state.pop('report20',None);state.pop('zip20',None)
    return result


def v292_tests():
    rows=[]
    def ck(n,v):rows.append({'Test':'V29.2 : '+n,'Réussi':bool(v)})
    p,e=new_reach291();state=dict(project6=p,rev6=0,**e);tr=state['troncon11']
    first=calculate292(state);ck('calcul initial complet',first[2]['État'].eq('OK').all())
    old=state['config28saved'][1];old=dict(old,targets={'rise':{'mode':'Maximum après','value':.1}});state['config28saved']=(reach_geometry_id(tr),old)
    morph25_commit(state,morph25_preview(tr,morph25_params('Mouille',200,320,.15,.5,.8)))
    ck('ancien résultat non réutilisé',current28(state) is None)
    ck('hauteur normale reconduite',refresh_simple292(state) and state['config17saved'][0]==reach_geometry_id(state['troncon11']))
    after=calculate292(state);ck('recalcul direct après mouille',after[2]['État'].eq('OK').all() and current28(state) is not None)
    ck('objectifs conservés',state['config28saved'][1]['targets']==old['targets'])
    ck('nouvelle géométrie effectivement simulée',not np.allclose(after[2]['Profondeur max (m)'],first[2]['Profondeur max (m)']))
    morph25_undo(state);ck('annulation puis recalcul',calculate292(state)[2]['État'].eq('OK').all())
    cfg=config17(tr['sections'],{'mode':'cote','stage':100.5});state['config17saved']=('obsolete',cfg)
    ck('cote imposée non reconduite automatiquement',not refresh_simple292(state))
    try:calculate292(state);ck('réglages avancés périmés non utilisés',False)
    except ValueError:ck('réglages avancés périmés non utilisés',state['config17saved'][0]=='obsolete')
    res=calculate292(state,'reuse');ck('réutilisation explicite cote',state['config17saved'][1]['mode']=='cote' and len(res[2])==10)
    state['config17saved']=('obsolete',dict(cfg,inflows={'section inconnue':(1.,100.,0.)}))
    try:calculate292(state,'reuse');ck('apport invalide refusé',False)
    except ValueError:ck('apport invalide refusé',state['config17saved'][0]=='obsolete')
    ck('retour explicite au standard',calculate292(state,'normal')[2]['État'].eq('OK').all() and state['config17saved'][1]['mode']=='normal')
    p['Q']=6.;r=calculate292(state);ck('débit modifié propagé',state['config28saved'][1]['q']==6. and state['result17'][2].Q_amont.eq(6.).all())
    _,ex=read_workspace(workspace_bytes(p,state));ck('réglage sauvegardé',ex['config17saved'][1]['mode']=='normal')
    return pd.DataFrame(rows)


def all_tests292():return pd.concat([all_tests291(),v292_tests()],ignore_index=True)

# V31 : provenance explicite des périmètres et non-régression issue de l'audit Work.
def provenance31(p,state):
    tr=state.get('troncon11');geo=state.get('gis15');net=state.get('network29');design=design23_current(state) if tr else None
    result={'version':VERSION,'build':build_id31(),'nom':p['nom'],'debit_global_m3s':float(p['Q']), 'section_locale':{'perimetre':'indépendante','moteur':'hauteur normale','avant':p['avant'].source,'apres':p['apres'].source},'scenarios':['Avant','Après'],'validation':'outil exploratoire ; provenance déclarée, validation terrain indépendante nécessaire'}
    if tr:
        gid=reach_geometry_id(tr);ss=tr['sections'];saved=state.get('config17saved');fresh=current28(state)
        result['troncon']={'empreinte':gid,'source':tr.get('source'),'referentiel':tr.get('reference'),'referentiel_confirme':bool(tr.get('aligned')),'pk_modele_m':[float(s['pk_m']) for s in ss],'sections':[s['section'] for s in ss],'condition_aval_v17':saved[1].get('mode') if saved and saved[0]==gid else 'à revalider' if saved else 'normal (par défaut)','moteur':'V17 sur PK modèle ; V28 sur axes distincts si reméandrage actif','bilan_compatible':bool(fresh)}
        if geo:
            try:
                g=gis_validate(geo,ss);result['troncon']['longueur_axe_sig_m']=float(gis_metrics(g['axis'])[0])
                if design:
                    m=design23_metrics(g,design,ss);result['troncon']['pk_sig_avant_m']=[float(s['pk_m']) for s in m['before']];result['troncon']['pk_sig_apres_m']=[float(s['pk_m']) for s in m['after']]
            except (ValueError,TypeError,KeyError):result['troncon']['sig']='à vérifier'
    if net and net.get('edges'):result['reseau']={'chenaux':len(net['edges']),'noeuds':len(net['nodes']),'perimetre':'géométrie uniquement, aucun résultat hydraulique couplé'}
    return result


def report_provenance31(pdf,p,state):
    from matplotlib.figure import Figure
    import textwrap
    meta=provenance31(p,state);f=Figure(figsize=(8.27,11.69));f.text(.09,.94,'Périmètres et provenance des calculs',fontsize=18,weight='bold',color='#06464B');y=.88
    lines=[('Version / débit',f'{VERSION} · Q global {p["Q"]:g} m³/s'),('Section locale','Indépendante des profils du tronçon ; diagnostic de hauteur normale.' )]
    if 'troncon' in meta:
        tr=meta['troncon'];pk=tr['pk_modele_m'];lines += [('Tronçon longitudinal',f'{len(pk)} profils · PK {pk[0]:.1f} à {pk[-1]:.1f} m · '+str(tr['source'])),('Référentiel',str(tr['referentiel'])+' · '+('confirmé' if tr['referentiel_confirme'] else 'non confirmé')),('Hydraulique',str(tr['condition_aval_v17'])+' · '+tr['moteur']),('Empreinte géométrique',tr['empreinte'])]
        if 'longueur_axe_sig_m' in tr:lines.append(('Chaînage SIG',f"Axe initial {tr['longueur_axe_sig_m']:.2f} m ; longueur PK modèle {pk[-1]-pk[0]:.2f} m. Aucun transfert implicite."))
        if 'pk_sig_apres_m' in tr:lines.append(('Axes distincts',f"Longueur avant {tr['pk_sig_avant_m'][-1]-tr['pk_sig_avant_m'][0]:.2f} m ; après {tr['pk_sig_apres_m'][-1]-tr['pk_sig_apres_m'][0]:.2f} m. V28 utilise ces axes."))
    if 'reseau' in meta:lines.append(('Réseau',f"{meta['reseau']['chenaux']} chenaux · géométrie uniquement"))
    lines.append(('Limites',meta['validation']))
    for label,value in lines:
        f.text(.09,y,label,fontsize=11,weight='bold',color='#123c43');y-=.027
        wrapped=textwrap.wrap(str(value),93);f.text(.09,y,'\n'.join(wrapped),fontsize=9,va='top');y-=.019*len(wrapped)+.031
    pdf.savefig(f)


def v31_tests():
    rows=[]
    def ck(name,v):rows.append({'Test':'V31 : '+name,'Réussi':bool(v)})
    p,e=new_reach291();s=dict(project6=p,rev6=0,**e);tr=s['troncon11'];gid=reach_geometry_id(tr)
    cfg=config17(tr['sections'],{'mode':'cote','stage':101.8,'inflows':{'P03':(0.5,102.,0.1)},'factor':1.15})
    s['config17saved']=(gid,cfg);s['config28saved']=(gid,config28({'q':p['Q'],'targets':{'velocity':{'mode':'Maximum après','value':1.2}}}))
    morph25_commit(s,morph25_preview(tr,morph25_params('Mouille',200,320,.3,.5,.8)))
    raw=workspace_bytes(p,s);pp,ex=read_workspace(raw)
    ck('FR01 cote et apports conservés en attente',ex['config17saved'][0]==gid and ex['config17saved'][1]['stage']==101.8 and tuple(ex['config17saved'][1]['inflows']['P03'])==(.5,102.,.1))
    ck('FR01 objectif conservé',ex['config28saved'][1]['targets']['velocity']['value']==1.2)
    ck('FR01 pas de réutilisation implicite',not refresh_simple292(ex) and ex['config17saved'][0]!=reach_geometry_id(ex['troncon11']))
    ck('FR06 historique présent après réouverture','morph25undo' in ex)
    morph25_undo(ex);ck('FR06 annulation restaure le tronçon initial',ex['troncon11']==tr)
    p,e=new_reach291();s=dict(project6=p,rev6=0,**e);calculate292(s);ck('calcul courant',current28(s) is not None)
    p['Q']=8.;ck('bilan obsolète après changement de débit',current28(s) is None)
    ck('provenance ne présente pas le bilan obsolète',not provenance31(p,s)['troncon']['bilan_compatible'])
    p,e=new_reach291();s=dict(project6=p,rev6=0,**e);draws=monte_carlo(p,n=200,seed=42);s['mcreport10']=(scientific_signature(p),(20,10,20,200,42),draws)
    df=compare(p['avant'],p['apres'],p['Q'],p['d50'],p['tc']);pdf=report_pdf(p,df,science=current_science(p,s),state=s)
    ck('FR02 PDF après 200 tirages',pdf.startswith(b'%PDF'))
    with zipfile.ZipFile(io.BytesIO(export_zip10(p,s,df))) as z:
        ck('FR02 ZIP intègre et tirages présents',z.testzip() is None and 'incertitudes/tirages.csv' in z.namelist() and 'provenance.json' in z.namelist())
    p,e=territory22_example();tr=e['troncon11'];geo=e['gis15'];cfg=config17(tr['sections'],{'mode':'normal'})
    m,h=build24(tr,geo,Q=p['Q'],settings=cfg,resolution=20,use_boundary=True)
    ck('FR04 hauteur normale sans cote zéro',h['État'].eq('OK').all() and (h['Cote eau (m)']>0).all() and all(len(x['waterfaces']) for x in m))
    ck('FR04 signature terrain/eau distincte',mesh24_signature(tr,geo,None,p['Q'],None,cfg,20,True)!=mesh24_signature(tr,geo,None,p['Q'],None,cfg,20,False))
    with zipfile.ZipFile(io.BytesIO(mesh24_export(m,h,geo,None,p['Q'],None,cfg,20,True))) as z:
        ck('FR04 provenance condition aval',json.loads(z.read('metadata.json'))['condition_aval']=='normal')
    p,e=territory22_example();tr=e['troncon11'];geo=e['gis15'];q=p['Q'];design=dict(base=geo['axis'],axis=design23_generate(geo['axis'],12.,2),name='Test distinct')
    for mode,cfg in [('cote',{'mode':'cote','stage':101.8}),('tarage',{'mode':'tarage','rating':[[1.,101.8],[100.,101.8]]})]:
        cfg=config17(tr['sections'],cfg);m,h=build24(tr,geo,design,q,settings=cfg,resolution=20,use_boundary=True)
        ck('FR04 '+mode+' sur axes distincts',h['État'].eq('OK').all() and np.allclose(h.groupby('Scénario').tail(1)['Cote eau (m)'],101.8))
    try:build24(tr,geo,Q=q,settings={'mode':'cote','stage':0.},resolution=20,use_boundary=True);ck('FR04 cote inadmissible refusée',False)
    except ValueError:ck('FR04 cote inadmissible refusée',True)
    p,e=new_reach291();s=dict(project6=p,rev6=0,**e);calculate292(s);tr=s['troncon11'];ck('V17 résultat compatible',current17(tr,p,s) is not None)
    s['config17saved']=(reach_geometry_id(tr),config17(tr['sections'],{'mode':'cote','stage':101.8}));ck('V17 ancien résultat écarté après changement de condition',current17(tr,p,s) is None)
    return pd.DataFrame(rows)


def all_tests31():return pd.concat([all_tests292(),v31_tests()],ignore_index=True)


@lru_cache(maxsize=1)
def build_id31():
    import os, re, subprocess
    from pathlib import Path
    sha=os.environ.get('GITHUB_SHA','')
    if re.fullmatch(r'[0-9a-f]{40}',sha):return sha
    try:
        sha=subprocess.run(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parent,capture_output=True,text=True,timeout=2,check=True).stdout.strip()
        return sha if re.fullmatch(r'[0-9a-f]{40}',sha) else 'non disponible'
    except (OSError,subprocess.SubprocessError):return 'non disponible'

# --- V32 : état, traçabilité et restitution ; solveurs inchangés ---
def bilan_status32(state):
    tr=state.get('troncon11');saved=state.get('config17saved')
    if tr and saved and saved[0]!=reach_geometry_id(tr):return 'Réglages hydrauliques à revalider'
    fresh=current28(state)
    if fresh is None:return 'À calculer ou recalculer'
    return 'Bilan compatible avec les entrées actuelles' if fresh[2][2]['État'].eq('OK').all() else 'Bilan partiellement résolu'


def objective_counts32(rows):
    defined=rows[rows['État objectif']!='Sans objectif']
    return dict(available=int(rows[['Avant','Après']].notna().all(axis=1).sum()),defined=len(defined),met=int(defined['État objectif'].eq('Atteint').sum()),unmet=int(defined['État objectif'].eq('Non atteint').sum()),unknown=int(defined['État objectif'].eq('Non évaluable').sum()))


def active_boundary32(settings,stage=None,use_boundary=False):
    cfg=dict(settings or {})
    if not use_boundary and stage is None:return {'mode':'terrain seul','stage':None,'rating':None}
    mode=cfg.get('mode','normal') if use_boundary else 'cote'
    return dict(cfg,mode=mode,stage=(float(cfg['stage']) if use_boundary else float(stage)) if mode=='cote' else None,rating=cfg.get('rating',[]) if mode=='tarage' else None)


def replace_reach32(state,sections,source,reference='',aligned=False):
    checked=validate_troncon(sections)
    if aligned and not str(reference).strip():raise ValueError('Référentiel obligatoire.')
    state['troncon11']=dict(sections=checked,source=str(source),reference=str(reference),aligned=bool(aligned))
    morph25_invalidate(state)
    for key in ('gis15','design23','morph25journal','morph25undo','axisdraft31','axisDraft31','gisDraft31'):
        state.pop(key,None)
    state['rev6']=int(state.get('rev6',0))+1


def provenance28_32(state,record):
    tr,geo,design,cfg,before,after=inputs28(state)
    return dict(version=VERSION,build=build_id31(),perimetre='Tronçon longitudinal',moteur='V28 / V17',source=tr.get('source'),referentiel=tr.get('reference'),empreinte=reach_geometry_id(tr),signature_bilan=signature28(state,record),Q_amont_m3s=float(record['q']),condition_aval=active_boundary32(cfg,use_boundary=True),chainage='Axes SIG avant/après du reméandrage' if design is not None else 'PK du modèle hydraulique',PK_avant_m=[float(i['pk_m']) for i in before],PK_apres_m=[float(i['pk_m']) for i in after],sections=[i['section'] for i in before])


def annotated28_32(frame,state,record):
    meta=provenance28_32(state,record)
    return frame.assign(**{'Périmètre':meta['perimetre'],'Moteur':meta['moteur'],'Chaînage':meta['chainage'],'Q amont comparaison (m³/s)':meta['Q_amont_m3s'],'Référentiel':meta['referentiel'],'Origine géométrie':meta['source'],'Condition aval':meta['condition_aval']['mode'],'Signature bilan':meta['signature_bilan']})


def v32_tests():
    rows=[]
    def ck(name,v):rows.append({'Test':'V32 : '+name,'Réussi':bool(v)})
    p,e=new_reach291();s=dict(project6=p,rev6=0,**e)
    ck('état initial sans résultat',bilan_status32(s)=='À calculer ou recalculer')
    result=calculate292(s);ck('état compatible après calcul',bilan_status32(s)=='Bilan compatible avec les entrées actuelles')
    ck('dix états résolus',len(result[2])==10 and result[2]['État'].eq('OK').all())
    ck('aucun objectif défini',objective_counts32(result[0])['defined']==0)
    record=s['config28saved'][1];meta=provenance28_32(s,record)
    ck('PK modèle avant et après identifiés',meta['PK_avant_m']==meta['PK_apres_m'] and meta['chainage']=='PK du modèle hydraulique')
    ck('Q et signature ajoutés au CSV',annotated28_32(result[0],s,record)['Q amont comparaison (m³/s)'].eq(p['Q']).all() and len(meta['signature_bilan'])==64)
    with pd.ExcelFile(io.BytesIO(export28(record,result,s))) as x:
        ck('classeur V28 avec provenance',set(x.sheet_names)=={'Indicateurs','Sections','Hydraulique','Hypothèses','Provenance'})
    p['Q']=6.;ck('changement Q invalide résultat',bilan_status32(s)=='À calculer ou recalculer');calculate292(s);ck('recalcul Q rétablit cohérence',bilan_status32(s)=='Bilan compatible avec les entrées actuelles' and s['config28saved'][1]['q']==6.)
    tr=s['troncon11'];cfg=config17(tr['sections'],{'mode':'normal','stage':101.8,'rating':[(1,100.5),(10,102.)]})
    ck('normal : cote et tarage inactifs',active_boundary32(cfg,use_boundary=True)['stage'] is None and active_boundary32(cfg,use_boundary=True)['rating'] is None)
    ck('cote imposée exportée',active_boundary32(dict(cfg,mode='cote'),use_boundary=True)['stage']==101.8)
    ck('surcharge 3D explicite',active_boundary32(cfg,101.4,False)['stage']==101.4 and active_boundary32(cfg,101.4,False)['mode']=='cote')
    ck('terrain sans condition hydraulique',active_boundary32(cfg)['mode']=='terrain seul' and active_boundary32(cfg)['stage'] is None)
    ck('tarage actif sans cote mémorisée',active_boundary32(dict(cfg,mode='tarage'),use_boundary=True)['rating']==cfg['rating'] and active_boundary32(dict(cfg,mode='tarage'),use_boundary=True)['stage'] is None)
    p,e=territory22_example();s=dict(project6=p,rev6=0,**e);tr=s['troncon11'];geo=s['gis15']
    meshes,hyd=build24(tr,geo,Q=p['Q'],settings=cfg,resolution=20,use_boundary=True)
    with zipfile.ZipFile(io.BytesIO(mesh24_export(meshes,hyd,geo,None,p['Q'],None,cfg,20,True))) as z:
        m=json.loads(z.read('metadata.json'));ck('ZIP normal : cote inactive séparée',m['cote_aval_m'] is None and m['reglages']['stage'] is None and m['reglages_memorises']['stage']==101.8)
        ck('ZIP hydraulique présent et intact','hydraulique.csv' in z.namelist() and z.testzip() is None)
    original=s['troncon11'];s['network29']=example29();net=s['network29']
    try:replace_reach32(s,[],'invalide');ck('import invalide atomique',False)
    except ValueError:ck('import invalide atomique',s['troncon11']==original and s['gis15']==geo)
    replace_reach32(s,demo_troncon(),'Fictif · fichier renommé.csv')
    ck('import retire SIG sans effacer réseau ni section locale','gis15' not in s and s['network29']==net and s['project6']==p)
    ck('import conserve nature déclarée et repère à confirmer',s['troncon11']['source'].startswith('Fictif') and not s['troncon11']['aligned'])
    raw=workspace_bytes(p,dict(project6=p));exact=raw+b' '*(12_000_000-len(raw))
    ck('JSON sous la limite',read_workspace(exact[:-1])[0]==p)
    ck('JSON à la limite exacte',read_workspace(exact)[0]==p)
    try:read_workspace(exact+b' ');ck('JSON au-dessus de la limite refusé',False)
    except ValueError:ck('JSON au-dessus de la limite refusé',True)
    p,e=new_reach291();s=dict(project6=p,rev6=0,**e);tr=s['troncon11'];gid=reach_geometry_id(tr)
    s['config17saved']=(gid,config17(tr['sections'],{'mode':'cote','stage':101.8,'factor':1.15}))
    s['config28saved']=(gid,config28({'q':p['Q'],'targets':{'velocity':{'mode':'Maximum après','value':1.2}}}))
    morph25_commit(s,morph25_preview(tr,morph25_params('Mouille',200,320,.3,.5,.8)))
    pp,ex=read_workspace(workspace_bytes(p,s));ss=dict(project6=pp,rev6=0,**ex)
    rr=calculate292(ss,'reuse');cc=ss['config17saved'][1];oo=ss['config28saved'][1]
    ck('FR01 objectif cote et Manning après réouverture et recalcul',cc['stage']==101.8 and cc['factor']==1.15 and oo['targets']['velocity']['value']==1.2 and rr[2]['État'].eq('OK').all())
    counts=objective_counts32(rr[0]);ck('un objectif défini effectivement compté',counts['defined']==1 and counts['met']+counts['unmet']+counts['unknown']==1)
    p,e=territory22_example();s=dict(project6=p,rev6=0,**e);geo=s['gis15'];s['design23']=dict(base=geo['axis'],axis=design23_generate(geo['axis'],12.,2),name='Test distinct')
    record=config28({'q':p['Q']});meta=provenance28_32(s,record);_,_,mm=geometry24_inputs(s['troncon11'],geo,s['design23'])
    ck('PK avant et après distincts dans provenance V28',meta['chainage'].startswith('Axes SIG') and np.isclose(meta['PK_avant_m'][-1],mm['length0']) and np.isclose(meta['PK_apres_m'][-1],mm['length1']) and not np.isclose(mm['length0'],mm['length1']))
    return pd.DataFrame(rows)


def all_tests32():return pd.concat([all_tests31(),v32_tests()],ignore_index=True)
