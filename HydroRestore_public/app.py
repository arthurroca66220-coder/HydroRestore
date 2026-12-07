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
    st.set_page_config(page_title='HydroRestore V5.2',layout='wide')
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

if __name__=='__main__':
    application()
