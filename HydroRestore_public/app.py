"""FluvioRestore V30 — interface simplifiée, sans SIG obligatoire."""
import streamlit as st
import pandas as pd
import numpy as np
import hydrorestore_core as h

st.set_page_config(page_title='FluvioRestore | Atelier de restauration fluviale',page_icon=h.brand_image21('icon'),layout='wide')
st.markdown('''<style>
.block-container {max-width:1280px;padding-top:2rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {background:#f3f7f5;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {color:#06464B;}
[data-testid="stMetric"] {border:1px solid #dfe8e4;border-radius:8px;padding:12px;}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"] {background:#06464B;color:white;border:1px solid #06464B;}
.stButton>button,.stDownloadButton>button {border-radius:8px;}
</style>''',unsafe_allow_html=True)

S=st.session_state
for key,value in {'fr30_project':None,'fr30_history':[],'fr30_redo':[],'fr30_result':None,'fr30_export':None,'fr30_rev':0,'fr30_page':'Projet'}.items():
    if key not in S:S[key]=value
PAGES=['Projet','Atelier','Résultats']
if S.get('fr30_next') in PAGES:S['fr30_page']=S.pop('fr30_next')

def move(page):
    S['fr30_next']=page;st.rerun()

def save(p,*,new=False,page=None,message='Projet mis à jour.'):
    p=h.check30(p)
    if new:S['fr30_history']=[]
    elif S.fr30_project is not None:S['fr30_history']=(S.fr30_history+[S.fr30_project])[-10:]
    S['fr30_redo']=[];S['fr30_project']=p;S['fr30_result']=None;S['fr30_export']=None;S['fr30_rev']+=1
    S['fr30_message']=message
    if page:S['fr30_next']=page
    st.rerun()

def history(redo=False):
    src='fr30_redo' if redo else 'fr30_history';dest='fr30_history' if redo else 'fr30_redo'
    if not S[src]:return
    S[dest]=(S[dest]+[S.fr30_project])[-10:];S['fr30_project']=S[src][-1];S[src]=S[src][:-1]
    S['fr30_result']=None;S['fr30_export']=None;S['fr30_rev']+=1;st.rerun()

def chart(fig,key):st.plotly_chart(fig,use_container_width=True,theme=None,key=key,config={'displaylogo':False,'scrollZoom':False})

def format_metric(v,unit='',digits=2):return 'Non estimé' if not np.isfinite(v) else f'{v:,.{digits}f}'.replace(',',' ').replace('.',',')+(' '+unit if unit else '')

def handle(fn):
    try:fn()
    except (ValueError,TypeError,KeyError,OverflowError,pd.errors.ParserError) as exc:st.error(str(exc))

p=S.fr30_project
with st.sidebar:
    st.image(h.brand_image21('logo'),use_container_width=True)
    st.caption('V30 · Atelier simplifié')
    page=st.radio('Navigation',PAGES,key='fr30_page',label_visibility='collapsed',format_func=lambda x:{'Projet':'1. Projet','Atelier':'2. Atelier de restauration','Résultats':'3. Simulation et résultats'}[x])
    st.divider()
    if p:
        st.write('**Projet actif**');st.write(p['name']);st.caption(f"{len(p['sections'])} sections · {p['sections'][-1]['pk_m']-p['sections'][0]['pk_m']:.0f} m · {p['quality']}")
        st.download_button('Télécharger le projet',h.bytes30(p),'fluviorestore_projet.json','application/json',use_container_width=True,on_click='ignore')
        st.caption('Le fichier JSON permet de retrouver le projet. La session du navigateur seule ne constitue pas une sauvegarde.')
    else:st.caption('Aucun projet actif.')
    with st.expander('Aide et limites'):
        st.write('1. Créez ou ouvrez un projet.\n\n2. Modifiez le scénario restauré.\n\n3. Choisissez un débit et lancez la simulation.')
        st.caption(h.LIMITS30)

if S.get('fr30_message'):st.success(S.pop('fr30_message'))

if page=='Projet':
    st.title('Votre projet de restauration')
    if p:
        st.subheader(p['name']);st.caption(p['source']+' · '+p['reference'])
        c=st.columns(3);c[0].metric('Sections',len(p['sections']));c[1].metric('Longueur',f"{p['sections'][-1]['pk_m']-p['sections'][0]['pk_m']:.0f} m");c[2].metric('Interventions / éditions',len(p['journal']))
        if st.button('Continuer dans l’atelier',type='primary'):move('Atelier')
        replace=st.checkbox('Remplacer le projet actif (téléchargez-le avant si nécessaire)',key='fr30_replace')
    else:
        st.write('Créez un tronçon de rivière, modifiez sa géométrie et comparez les effets hydrauliques de votre restauration. Aucun logiciel SIG nécessaire.')
        replace=True
    st.divider()
    c1,c2=st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader('Essayer avec un exemple')
            st.write('Tronçon fictif de 400 m, cinq sections. Aucun aménagement imposé.')
            if st.button('Ouvrir l’exemple',type='primary',disabled=not replace,use_container_width=True):save(h.example30(),new=True,page='Atelier',message='Exemple fictif ouvert. Choisissez une intervention.')
    with c2:
        with st.container(border=True):
            st.subheader('Ouvrir un projet enregistré')
            f=st.file_uploader('Fichier JSON',type='json',key='fr30_upload')
            legacy=st.checkbox('Ancien projet : récupérer seulement le tronçon avant/après',key='fr30_legacy')
            if legacy:st.caption('Les réglages avancés, le SIG, les chroniques et les anciens résultats ne sont pas repris. Les projets multichenaux ou reméandrés sont refusés. Conservez l’original.')
            if st.button('Ouvrir le fichier',disabled=f is None or not replace,use_container_width=True):handle(lambda:save((h.migrate30 if legacy else h.read30)(f.getvalue()),new=True,page='Atelier',message='Projet ouvert. Les résultats doivent être recalculés.'))
    st.subheader('Créer un nouveau projet')
    typ=st.radio('Données disponibles',['Dimensions estimées','Profils topographiques (CSV)'],horizontal=True,key='fr30_type')
    if typ=='Dimensions estimées':
        st.caption('La géométrie trapézoïdale est une hypothèse de départ, pas une mesure de terrain.')
        with st.form('fr30_new'):
            name=st.text_input('Nom du projet','Ma rivière',max_chars=120)
            c=st.columns(3);length=c[0].number_input('Longueur du tronçon (m)',1.,100000.,400.);width=c[1].number_input('Largeur du fond (m)',.2,1000.,8.);depth=c[2].number_input('Hauteur des berges (m)',.1,30.,2.)
            c=st.columns(3);slope_pct=c[0].number_input('Pente du fond (%)',.001,10.,.1,format='%.3f');n=c[1].number_input('Rugosité de Manning',.01,.3,.035,step=.005,format='%.3f',help='Coefficient de frottement du lit ; 0,035 est seulement une hypothèse de départ.');count=c[2].number_input('Nombre de sections',2,30,5,help='Ajouter des sections pour mieux représenter les petits aménagements.')
            with st.expander('Géométrie avancée'):
                c=st.columns(2);z=c[0].number_input('Cote initiale du fond (m)',value=100.);talus=c[1].number_input('Talus H/V',.1,10.,1.5)
            create=st.form_submit_button('Créer et ouvrir l’atelier',type='primary',disabled=not replace)
        if create:handle(lambda:save(h.new30(name,length,count,width,depth,slope_pct/100,n,z,talus),new=True,page='Atelier',message='Projet créé avec des géométries estimées.'))
    else:
        st.write('Téléchargez le modèle et remplacez les coordonnées par vos relevés. Un seul état initial est nécessaire.')
        st.download_button('Télécharger le modèle CSV',h.initial_csv30(h.example30()),'modele_profils.csv','text/csv',on_click='ignore')
        with st.form('fr30_csv'):
            name=st.text_input('Nom du projet',max_chars=120);source=st.text_input('Origine / date des levés',max_chars=200);ref=st.text_input('Référentiel vertical commun (ex. NGF-IGN69)',max_chars=200)
            f=st.file_uploader('Profils en travers',type='csv');confirmed=st.checkbox('Les sections sont ordonnées de l’amont vers l’aval et les repères transversaux et verticaux sont cohérents.')
            submit=st.form_submit_button('Importer les profils',type='primary',disabled=not replace)
        if submit:
            if not f or not confirmed:st.error('Choisissez un CSV et confirmez les repères avant l’import.')
            else:handle(lambda:save(h.csv30(f.getvalue(),name,source,ref),new=True,page='Atelier',message='Profils importés ; vérifiez leur géométrie dans l’atelier.'))
    st.caption('Les anciens projets de tronçon compatibles peuvent être convertis explicitement. Les réseaux multichenaux et les reméandrages SIG ne sont pas simulés dans cette interface.')

elif page=='Atelier':
    st.title('Atelier de restauration')
    if not p:
        st.info('Créez ou ouvrez un projet avant de modifier sa géométrie.')
        if st.button('Créer un projet',type='primary'):move('Projet')
        st.stop()
    st.caption(p['name']+' · '+p['source'])
    if p['quality']=='estimé':st.info('Géométrie estimée : les résultats sont exploratoires.')
    ss=p['sections'];names=[i['section'] for i in ss];pk=[float(i['pk_m']) for i in ss];rev=S.fr30_rev
    c=st.columns([1,1,1,2]);
    if c[0].button('Annuler',disabled=not S.fr30_history,use_container_width=True):history()
    if c[1].button('Rétablir',disabled=not S.fr30_redo,use_container_width=True):history(True)
    if c[3].button('Simuler le projet →',type='primary',use_container_width=True):move('Résultats')
    left,right=st.columns([3,2],gap='large')
    with right:
        st.subheader('Modifier le scénario restauré')
        kind=st.selectbox('Intervention',['Élargir le lit','Abaisser les berges','Creuser le lit','Rehausser le fond','Augmenter la rugosité'],key='fr30_kind')
        percent=kind in ('Élargir le lit','Augmenter la rugosité')
        with st.form('fr30_action'+str(rev)+kind):
            amount=st.number_input('Variation (%)' if percent else 'Amplitude (m)',.1 if percent else .01,100. if percent else 10.,20. if percent else .2,step=5. if percent else .05)
            interval=st.select_slider('Appliquer aux sections comprises entre',options=pk,value=(pk[0],pk[-1]),format_func=lambda x:f'{x:g} m')
            apply=st.form_submit_button('Appliquer l’intervention',type='primary',use_container_width=True)
        if apply:handle(lambda:save(h.intervention30(p,kind,amount,*interval),message='Intervention appliquée. Les résultats précédents ont été invalidés.'))
        st.caption('La modification agit sur les sections sélectionnées. Une petite intervention entre deux sections nécessite un levé plus fin.')
        with st.expander('Historique / réinitialisation'):
            if p['journal']:
                for line in p['journal']:st.write(line)
            else:st.caption('Aucune intervention.')
            confirm=st.checkbox('Supprimer toutes les différences avant/après',key='fr30_reset_check'+str(rev))
            if st.button('Réinitialiser le scénario',disabled=not confirm):save(h.reset30(p),message='Scénario restauré identique à l’état initial.')
    with left:
        st.subheader('Géométrie du tronçon')
        selected=st.selectbox('Section à visualiser',names,format_func=lambda x:f'{x} · PK {ss[names.index(x)]["pk_m"]:g} m',key='fr30_section'+str(rev));item=ss[names.index(selected)]
        chart(h.profile_fig30(item),'fr30_preview'+str(rev))
        df=pd.DataFrame({'PK (m)':pk,'Fond initial (m)':[min(i['avant'].z) for i in ss],'Fond restauré (m)':[min(i['apres'].z) for i in ss]})
        fig=h.go.Figure()
        for col,color in [('Fond initial (m)','#087BA5'),('Fond restauré (m)','#648D3D')]:fig.add_scatter(x=df['PK (m)'],y=df[col],mode='lines+markers',name=col,line=dict(color=color,width=3))
        fig.update_layout(height=250,xaxis_title='Distance amont → aval (m)',yaxis_title='Cote du fond (m)',margin=dict(l=20,r=15,t=15,b=20),legend=dict(orientation='h'))
        chart(h.chart_style21(fig),'fr30_bed'+str(rev))
    with st.expander('Modifier précisément une section (coordonnées, chaînage, rugosité)'):
        which=st.radio('État à modifier',['apres','avant'],format_func=lambda x:'Restauré' if x=='apres' else 'Initial',horizontal=True,key='fr30_editwhich'+str(rev));s=item[which]
        if which=='avant':st.warning('Corriger l’état initial réinitialise également l’état restauré de cette section. Les autres sections sont conservées.')
        with st.form('fr30_edit'+str(rev)+selected+which):
            points=st.data_editor(pd.DataFrame({'x (m)':s.x,'z (m)':s.z}),num_rows='dynamic',hide_index=True,use_container_width=True,key='fr30_points'+str(rev)+selected+which)
            c=st.columns(3);newpk=c[0].number_input('Chaînage (m)',0.,1e7,float(item['pk_m']));liml=c[1].number_input('Limite gauche (x, m)',value=float(s.left));limr=c[2].number_input('Limite droite (x, m)',value=float(s.right));
            c=st.columns(4);n=c[0].number_input('Manning du lit',.01,.3,float(s.n),format='%.3f');nf=c[1].number_input('Manning rive gauche',.01,.3,float(s.nf),format='%.3f');nr=c[2].number_input('Manning rive droite',.01,.3,float(s.nright),format='%.3f');sl=c[3].number_input('Pente (%)',.001,10.,float(s.I)*100,format='%.3f')
            confirm=st.checkbox('Je confirme la modification de la section et la cohérence des repères')
            edit=st.form_submit_button('Enregistrer la section')
        if edit:
            if not confirm:st.error('Confirmez la modification.')
            else:handle(lambda:save(h.edit30(p,selected,which,newpk,points['x (m)'].to_numpy(),points['z (m)'].to_numpy(),liml,limr,n,nf,nr,sl/100),message='Section mise à jour.'))
    if st.button('Passer à la simulation →',type='primary'):move('Résultats')

else:
    st.title('Simulation et résultats')
    if not p:
        st.info('Créez ou ouvrez un projet avant de lancer un calcul.')
        if st.button('Créer un projet',type='primary'):move('Projet')
        st.stop()
    st.caption(p['name']+' · '+p['source'])
    cfg=p['hydraulic'];rev=S.fr30_rev
    with st.container(border=True):
        st.subheader('Conditions de calcul')
        with st.form('fr30_run'+str(rev)):
            c=st.columns(2);Q=c[0].number_input('Débit (m³/s)',.01,10000.,float(cfg['Q']),help='Débit constant dans le tronçon.');mode=c[1].selectbox('Condition aval',['normal','cote'],index=0 if cfg['mode']=='normal' else 1,format_func=lambda x:'Hauteur normale (pente locale)' if x=='normal' else 'Cote d’eau imposée')
            with st.expander('Cote aval et sédiments (facultatif)'):
                c=st.columns(3);stage=c[0].number_input('Cote aval (m) · utilisée uniquement si imposée',value=float(cfg['stage']) if cfg['mode']=='cote' else min(p['sections'][-1]['avant'].z)+1.);d50=c[1].number_input('D50 (mm)',.1,500.,float(cfg['d50']));tc=c[2].number_input('Seuil de Shields',.01,.2,float(cfg['tc']),format='%.3f')
            run=st.form_submit_button('Calculer avant / après',type='primary',use_container_width=True)
        if run:
            def compute():
                updated=h.hydraulic30(p,Q,mode,stage,d50,tc)
                with st.spinner('Calcul des deux lignes d’eau…'):result=h.calculate30(updated)
                S['fr30_project']=updated;S['fr30_result']=result;S['fr30_export']=None;st.rerun()
            handle(compute)
    result=S.fr30_result
    if not result or result['signature']!=h.signature30(p):
        st.info('Cliquez sur « Calculer avant / après ». Aucun résultat périmé n’est affiché.')
        if st.button('Retour à l’atelier'):move('Atelier')
        st.stop()
    rows=result['rows'];vol=result['volumes'];valid=rows['État'].eq('OK');c=st.columns(3)
    c[0].metric('Sections résolues',f'{int(valid.sum())}/{len(rows)}')
    c[1].metric('Déblai estimé',format_metric(vol['Déblai (m³)'].sum() if vol['Déblai (m³)'].notna().all() else np.nan,'m³',1))
    c[2].metric('Remblai estimé',format_metric(vol['Remblai (m³)'].sum() if vol['Remblai (m³)'].notna().all() else np.nan,'m³',1))
    if not result['complete']:
        st.error('Calcul incomplet : certaines sections sont hors domaine. Ne pas interpréter le résultat comme une simulation complète.')
        st.dataframe(rows.loc[~valid,['Section','Scénario','État']],hide_index=True,use_container_width=True)
    else:
        a,b=[rows[rows['Scénario']==k].set_index('Section') for k in ('Avant','Après')];delta=b['Cote eau (m)']-a['Cote eau (m)'];st.write(f"**Écart maximal de cote (restauré − initial) :** {format_metric(delta.max(),'m',3)} · **Écart minimal :** {format_metric(delta.min(),'m',3)}")
    st.subheader('Ligne d’eau longitudinale');chart(h.long_fig30(rows),'fr30_water')
    l,r=st.columns(2)
    with l:
        st.subheader('Profil en travers');names=[i['section'] for i in p['sections']];selected=st.selectbox('Section',names,key='fr30_result_section');chart(h.profile_fig30(p['sections'][names.index(selected)],rows),'fr30_watersection')
    with r:
        st.subheader('Indicateurs physiques');field=st.selectbox('Indicateur',['Vitesse (m/s)','Profondeur max (m)','Largeur active (m)','Contrainte mineure indicative (Pa)','Shields / seuil','Puissance spécifique (W/m²)']);chart(h.long_fig30(rows,field),'fr30_physical')
    st.caption('Shields / seuil supérieur à 1 indique une mobilité potentielle selon les hypothèses choisies, pas une quantité de sédiments réellement transportée.')
    with st.expander('Résultats détaillés'):
        st.dataframe(rows,hide_index=True,use_container_width=True);st.dataframe(vol,hide_index=True,use_container_width=True)
        st.download_button('Télécharger les résultats CSV',rows.to_csv(index=False).encode(),'resultats.csv','text/csv',on_click='ignore')
    st.subheader('Exporter l’étude')
    if st.button('Préparer le ZIP (projet, profils, résultats et graphique)'):
        handle(lambda:S.update(fr30_export=h.export30(p,result)))
    if S.fr30_export:st.download_button('Télécharger le ZIP',S.fr30_export,'fluviorestore_etude.zip','application/zip',on_click='ignore')
    if st.button('Modifier la restauration'):move('Atelier')
    st.caption(h.LIMITS30)
