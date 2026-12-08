import hydrorestore_core as _core
from hydrorestore_core import *
EXPECTED_VERSION = "32.0"

NAV16=[
 ('Projet','folder_open',[('Accueil','Tableau de bord','home',True),('Guide V20','Guide de démarrage','menu_book',True),('Assistant V16','Nouveau projet','add',True),('Projet et topographie','Section locale · topographie','terrain',True),('Territoire V22','Carte du projet','map',True),('Réseau V29','Réseau multichenal','route',True),('Cartographie V15','Réglages SIG avancés','map',False)]),
 ('Restauration','edit',[('Restauration V22','Sections du tronçon','edit',True),('Reméandrage V23','Reméandrage cartographique','map',True),('Morphologie V25','Mouilles, radiers et bancs','landscape',True),('Annexes V26','Reconnexion des annexes','water',True),('Bilan sédimentaire V27','Évolution du lit','layers',True),('Vue 3D V24','Vue 3D avant / après','view_in_ar',True),('Éditeur de restauration','Atelier transversal indépendant','edit',True)]),
 ('Modélisation','water',[('Diagnostic hydraulique','Hydraulique locale','water',True),('Tronçon V11','Tronçon fluvial','route',True),('Lignes eau V12','Lignes d’eau','show_chart',False),('Hydraulique V17','Hydraulique avancée','water',False),('Hydrologie','Hydrologie','monitoring',True),('Hydromorphologie V13','Hydromorphologie','landscape',False),('Sédiments V18','Transport sédimentaire','layers',False),('Sédiments et sensibilité','Sédiments & sensibilité','layers',False)]),
 ('Validation','science',[('Mesures de terrain','Mesures de terrain','straighten',False),('Science V9','Analyse scientifique','science',False),('Validation V19','Validation scientifique','science',False),('Évaluation V28','Évaluation multicritère','assessment',True),('Contrôle qualité V14','Contrôle qualité','fact_check',True)]),
 ('Restitution','description',[('Exports et sauvegarde','Rapports & sauvegarde','download',True),('Documentation','Documentation','menu_book',True),('Mode historique V5.2','Mode historique V5.2','history',False)])]


EN20={'Réseau multichenal':'Multi-channel network','Projet':'Project','Restauration':'Restoration','Modélisation':'Modelling','Validation':'Validation','Restitution':'Reports & help','Tableau de bord':'Dashboard','Guide de démarrage':'Getting started','Nouveau projet':'New project','Données & topographie':'Data & topography','Cartographie SIG':'GIS mapping','Atelier de restauration':'Restoration editor','Hydraulique locale':'Local hydraulics','Tronçon fluvial':'River reach','Lignes d’eau':'Water surface profiles','Hydraulique avancée':'Advanced hydraulics','Hydrologie':'Hydrology','Hydromorphologie':'Hydromorphology','Transport sédimentaire':'Sediment transport','Sédiments & sensibilité':'Sediment & sensitivity','Mesures de terrain':'Field observations','Analyse scientifique':'Scientific analysis','Validation scientifique':'Scientific validation','Contrôle qualité':'Quality checks','Rapports & sauvegarde':'Reports & save','Documentation':'Documentation','Mode historique':'Legacy mode'}


def navigation16(st,page,go_to):
    language=st.sidebar.radio('Langue / Language',['Français','English'],horizontal=True,key='fr20_language')
    en=language=='English'
    st.sidebar.caption('PROJECT WORKFLOW' if en else 'PARCOURS DU PROJET')
    for i,(target,label,label_en,icon) in enumerate(STEPS22,1):
        st.sidebar.button(f'{i:02d} · '+(label_en if en else label),key='flow22'+target,icon=':material/'+icon+':',width='stretch',type='primary' if target==page else 'tertiary',on_click=go_to,args=(target,))
    st.sidebar.caption('ALL TOOLS' if en else 'TOUS LES OUTILS')
    mode=st.sidebar.radio('Mode' if en else 'Mode d’utilisation',['Débutant','Expert'],format_func=lambda x:'Beginner' if en and x=='Débutant' else x,horizontal=True,key='hr16_mode',index=0)
    st.sidebar.caption('English navigation; scientific tools in French.' if en else 'Débutant : parcours guidé. Expert : 30 outils. Le moteur scientifique est identique.')
    for title,icon,items in NAV16:
        active=any(x[0]==page for x in items)
        with st.sidebar.expander(EN20.get(title,title) if en else title,expanded=active,icon=':material/'+icon+':'):
            for target,label,symbol,basic in items:
                if mode=='Expert' or basic or target==page:
                    st.button(EN20.get(label,label) if en else label,key='hr16nav'+target,icon=':material/'+symbol+':',width='stretch',type='primary' if target==page else 'tertiary',on_click=go_to,args=(target,))


def wizard16(st,p):
    st.header('Assistant de création de projet')
    st.info('Créez une base de travail fictive, puis remplacez les profils par vos levés. Les paramètres restent modifiables ensuite.')
    st.download_button('Sauvegarder le projet actuel avant de le remplacer',workspace_bytes(p,st.session_state),'fluviorestore_projet_precedent.json','application/json',on_click='ignore')
    mode=st.radio('Échelle du projet',['Section unique','Tronçon multi-sections'],horizontal=True,key='wizardmode16')
    name=st.text_input('Nom du nouveau projet',value='Mon projet de restauration',max_chars=120,key='wizname16')
    cols=st.columns(3);Q=cols[0].number_input('Q (m³/s)',.01,10000.,20.,key='wizq16');d50=cols[1].number_input('D50 (mm)',.1,500.,20.,key='wizd16');tc=cols[2].number_input('Shields',.01,.2,.045,step=.005,format='%.3f',key='wiztc16')
    count=5;length=400.
    if mode=='Tronçon multi-sections':
        c1,c2=st.columns(2);count=c1.number_input('Nombre de sections',2,30,5,key='wizcount16');length=c2.number_input('Longueur (m)',1.,1e7,400.,key='wizlength16')
    confirm=st.checkbox('Je confirme le remplacement du projet actuel dans cette session',key='wizconfirm16')
    def create():
        try:
            new,extra=create_project16(name,Q,d50,tc,'section' if mode=='Section unique' else 'troncon',count,length)
            reset_project16(st.session_state,new,extra)
            st.session_state.hr_page='Territoire V22' if mode=='Tronçon multi-sections' else 'Projet et topographie'
        except (ValueError,TypeError) as e:st.session_state['wizerror16']=str(e)
    st.button('Créer le projet',type='primary',disabled=not confirm,on_click=create,key='wizcreate16')
    if st.session_state.get('wizerror16'):st.error(st.session_state['wizerror16'])
    st.caption('Les géométries générées ne sont pas des données de terrain. Le projet transversal et le tronçon sont indépendants jusqu’à un transfert explicite.')


def stale_notice16(st,p,page):
    state=st.session_state;tr=state.get('troncon11');messages=[]
    hyd=state.get('hydreport9')
    if page in ('Hydrologie','Exports et sauvegarde','Contrôle qualité V14') and hyd and hyd[0]!=hydro_signature(p):messages.append('Bilan hydrologique')
    if page in ('Science V9','Exports et sauvegarde','Contrôle qualité V14'):
        for key,label in [('calreport10','Calage'),('mcreport10','Monte-Carlo')]:
            v=state.get(key)
            if v and v[0]!=scientific_signature(p):messages.append(label)
    if tr and page in ('Tronçon V11','Lignes eau V12','Hydromorphologie V13','Exports et sauvegarde','Contrôle qualité V14'):
        v=state.get('tr11result');g=state.get('gvf12result')
        if v and v[0]!=troncon_signature(tr,p):messages.append('Diagnostic du tronçon')
        if g and g[0]!=gvf_signature(tr,p,g[1]):messages.append('Lignes d’eau')
        if state.get('hm13result') and not hm_current(tr,p,state):messages.append('Hydromorphologie')
    if page in ('Sédiments V18','Exports et sauvegarde','Contrôle qualité V14') and state.get('result18') and not sed18_current(tr,p,state):messages.append('Transport sédimentaire V18')
    if page in ('Bilan sédimentaire V27','Exports et sauvegarde','Contrôle qualité V14') and state.get('result27') and not current27(state):messages.append('Bilan sédimentaire V27')
    if page in ('Annexes V26','Exports et sauvegarde','Contrôle qualité V14') and state.get('annex26result') and not annex26_current(state):messages.append('Reconnexion V26')
    if page in ('Évaluation V28','Exports et sauvegarde','Contrôle qualité V14') and state.get('result28') and not current28(state):messages.append('Évaluation multicritère V28')
    if messages:st.warning('À recalculer : '+', '.join(messages)+'. Les paramètres du projet ont changé.')

def workspace():
    import streamlit as st
    if getattr(_core,'VERSION','inconnue') != EXPECTED_VERSION:
        st.set_page_config(page_title="FluvioRestore – mise à jour",layout="wide")
        st.error(f"Mise à jour incomplète : interface {EXPECTED_VERSION}, moteur {getattr(_core,'VERSION','inconnue')}. Remplacez les deux fichiers Python ensemble puis redémarrez l’application si nécessaire.")
        return
    st.set_page_config(page_title='FluvioRestore – Restauration écologique des cours d’eau',page_icon=brand_image21('icon'),layout='wide',menu_items={'About':'FluvioRestore V32.0 | Arthur ROCA | Outil exploratoire de restauration écologique des cours d’eau. Validation terrain nécessaire.'})
    st.logo(brand_image21('white'),icon_image=brand_image21('icon'),size='large')
    st.markdown(CSS21+CSS22+CSS23+'<style>.block-container{padding-top:4rem!important;}@media(max-width:700px){.block-container{padding-top:4rem!important;}}</style>',unsafe_allow_html=True)
    if 'hr_page' not in st.session_state:st.session_state.hr_page='Accueil'
    def go_to(target):
        if target=='Documentation' and page in FICHES31 and page!='Documentation':st.session_state['fiche32preferred']=page
        st.session_state.hr_page=target
    page=st.session_state.hr_page
    known={item[0] for _,_,items in NAV16 for item in items}
    if page not in known:
        page='Accueil';st.session_state.hr_page=page
    if page!='Territoire V22':
        for k in list(st.session_state.keys()):
            if k.startswith('axisbase31'):st.session_state.pop(k,None)
    if page!='Évaluation V28':
        for k in list(st.session_state.keys()):
            if k.startswith('baseline28'):st.session_state.pop(k,None)
    if page!='Bilan sédimentaire V27':
        for k in list(st.session_state.keys()):
            if k.startswith('baseline27'):st.session_state.pop(k,None)
    if page!='Sédiments V18':
        for k in list(st.session_state.keys()):
            if k.startswith('baseline18'):st.session_state.pop(k,None)
    if page!='Hydraulique V17':
        for k in list(st.session_state.keys()):
            if k.startswith('baseline17'):st.session_state.pop(k,None)
    if page!='Hydromorphologie V13':
        for k in list(st.session_state.keys()):
            if k.startswith('hm14base'):st.session_state.pop(k,None)
    navigation16(st,page,go_to)
    if page=='Mode historique V5.2':
        with st.expander('Fiche pratique · mode historique'):
            st.markdown(fiche31(page));st.download_button('Télécharger la fiche',fiche31(page),'fiche_historique.md','text/markdown',key='historic31help',on_click='ignore')
        st.caption('Version historique conservée ; les réglages de ce mode restent indépendants du projet courant.')
        application(); return
    if 'project6' not in st.session_state:
        st.session_state.project6={'nom':'Projet sans titre','Q':5.,'d50':20.,'tc':.045,'avant':default_profile(),'apres':default_profile()}
        st.session_state.rev6=0
    try:
        restore_session_profiles(st.session_state)
    except ValueError as exc:
        st.error('Impossible de restaurer les profils conservés : '+str(exc))
        st.info('Ouvrir une nouvelle session ou réimporter une sauvegarde JSON si disponible. Les données existantes ne sont pas effacées automatiquement.')
        return
    refresh_simple292(st.session_state)
    global_sidebar(st)
    p=st.session_state.project6; a,b=p['avant'],p['apres']; Q,d50,tc=p['Q'],p['d50'],p['tc']; rev=st.session_state.rev6
    if page!='Accueil' or st.session_state.get('troncon11') or st.session_state.get('network29'):context31(st,p,page,go_to)
    if st.session_state.get('notice32'):st.success(st.session_state.pop('notice32'))
    if page not in ('Accueil','Assistant V16','Guide V20'):
        context291(st,p,page,go_to)
        stale_notice16(st,p,page)
    if page in (REACH_HELP291-{'Validation V19','Restauration V22'}) and not st.session_state.get('troncon11'):
        st.header('Préparer le tronçon de votre étude')
        st.info('Aucun tronçon défini. Utilisez Créer / ouvrir pour saisir des dimensions, charger un exemple sans SIG ou importer un CSV. La carte est facultative.')
        st.button('Créer un tronçon ou ouvrir un exemple (sans carte)',key='guard22wiz',type='primary',on_click=go_to,args=('Assistant V16',))
        st.button('Ouvrir la carte du projet (facultatif)',key='guard22map',on_click=go_to,args=('Territoire V22',))
        return
    if page=='Territoire V22':
        territory_page22(st,p,rev,go_to)
    elif page=='Réseau V29':
        network29_page(st,p,rev,go_to)
    elif page=='Reméandrage V23':
        remap_page23(st,p,rev,go_to)
    elif page=='Morphologie V25':
        morph25_page(st,p,rev,go_to)
    elif page=='Annexes V26':
        annex26_page(st,p,rev,go_to)
    elif page=='Bilan sédimentaire V27':
        sediment_page27(st,p,rev,go_to)
    elif page=='Vue 3D V24':
        view24_page(st,p,rev,go_to)
    elif page=='Restauration V22':
        restore_page22(st,p,rev,go_to)
    elif page=='Guide V20':
        guide20(st,go_to)
    elif page=='Assistant V16':
        start291(st,p,go_to)
    elif page=='Accueil':
        landing22(st,p,go_to)
    elif page=='Projet et topographie':
        st.header('Configurer la section locale indépendante')
        st.caption('Le nom du projet, Q, D50 et le seuil de Shields sont modifiables dans la barre latérale, rubrique Paramètres du projet.')
        for col,k,after in zip(st.columns(2),['avant','apres'],[False,True]):
            with col:
                st.subheader('Après restauration' if after else 'Avant restauration'); s=p[k]
                chart21(st,reach_fig(s),width='stretch',key='current'+k);st.caption(s.source)
                mode=st.selectbox('Source',['Profil actuel','Synthétique simple','Irrégulier fictif','Importer CSV'],key='source6'+k)
                candidate=s
                if mode=='Synthétique simple':candidate=default_profile(after)
                elif mode=='Irrégulier fictif':candidate=default_profile(after,True)
                elif mode=='Importer CSV':
                    import_guide(st,'topo','six'+k)
                    f=guarded_upload16(st,'Profil x,z',type='csv',key='file6'+k)
                    if not f: continue
                    try:
                        frame=pd.read_csv(f,sep=None,engine='python');x=frame.x.to_numpy(float);z=frame.z.to_numpy(float)
                        if len(x)<3 or len(x)>2000 or not np.isfinite(x).all() or not np.isfinite(z).all() or not (np.diff(x)>0).all():raise ValueError('Coordonnées invalides ou plus de 2000 points.')
                        candidate=replace(s,x=tuple(x),z=tuple(z),left=float(np.quantile(x,.35)),right=float(np.quantile(x,.65)),source=f.name[:100]+' (import non authentifié)')
                    except Exception as e:st.error(str(e));continue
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
                    st.subheader(name); fig=reach_fig(s,res['Cote eau (m)']);fig.update_xaxes(range=[min(a.x[0],b.x[0]),max(a.x[-1],b.x[-1])]);fig.update_yaxes(range=[min(min(a.z),min(b.z)),max(max(a.z),max(b.z))]); chart21(st,fig,width='stretch',key='diag'+name)
            st.dataframe(d.round(3),width='stretch');st.caption('Échelles communes. Une cote est comparable uniquement si le référentiel vertical est commun. Dans les exports généraux, l’écart de cote absolue est masqué par précaution. Puissance spécifique = ρgQI / largeur active.')
        except ValueError as e:st.warning(str(e))
        if st.checkbox('Visualiser la relation cote / débit et les transitions',value=False):
            fig=go.Figure()
            for sec,name in [(a,'Avant'),(b,'Après')]:
                exact,segments=stage_brackets(sec);xx=[];yy=[]
                for l,r,ql,qr in segments:xx.extend([ql,qr,None]);yy.extend([l,r,None])
                fig.add_scatter(x=xx,y=yy,name=name,mode='lines',line=dict(color=COLORS[name]))
            fig.update_layout(xaxis_title='Q (m³/s)',yaxis_title='Cote (m)',height=370);chart21(st,fig,width='stretch');st.caption('Courbe théorique en régime uniforme, branches tracées séparément aux transitions. Plusieurs solutions détectées : calcul refusé.')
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
            fig.update_layout(height=650);fig.update_xaxes(title_text='Débit (m³/s)');chart21(st,fig,width='stretch')
    elif page=='Tronçon V11':
        troncon_page(st,p,rev)
    elif page=='Cartographie V15':
        gis_page(st,p,rev)
    elif page=='Hydromorphologie V13':
        hm_page(st,p,rev)
    elif page=='Validation V19':
        validation_page19(st,p,rev)
    elif page=='Sédiments V18':
        sediment_page18(st,p,rev)
    elif page=='Hydraulique V17':
        advanced_page17(st,p,rev)
    elif page=='Lignes eau V12':
        gvf_page(st,p,rev)
    elif page=='Hydrologie':
        st.header('Hydrologie et sollicitation du lit majeur')
        st.caption('Comparaison sur les mêmes jours modélisables. Les moyennes journalières masquent les pointes de crue. Jours absents ≠ jours secs.')
        src=st.radio('Source',['CSV personnel','Hub’Eau','Chronique sauvegardée'],horizontal=True,key='hyd6source'); d=None; source=''; start=end=None
        if src=='CSV personnel':
            import_guide(st,'debit','sixhyd'); f=guarded_upload16(st,'Chronique date,Q',type='csv',key='hyd6file')
            if f:
                try:
                    raw_frame=pd.read_csv(f,sep=None,engine='python');audit=daily_audit16(raw_frame)
                    with st.expander('Contrôle qualité du CSV',expanded=True):
                        st.dataframe(pd.DataFrame(list(audit.items()),columns=['Contrôle','Effectif']),hide_index=True,width='stretch')
                        st.caption('Motifs exclusifs : date, puis débit invalide, puis débit négatif ; les doublons identiques sont dédupliqués. Les dates contradictoires bloquent l’import.')
                    d=clean_daily(raw_frame);source='CSV utilisateur — '+f.name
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
            fig=go.Figure(go.Scatter(x=d.date,y=d.Q,name='Débit',line=dict(color='#087f85')));fig.update_layout(yaxis_title='Q (m³/s)',height=300);chart21(st,fig,width='stretch')
            qs=np.sort(d.Q.to_numpy())[::-1];fig=go.Figure(go.Scatter(x=100*np.arange(1,len(qs)+1)/(len(qs)+1),y=qs,line=dict(color='#087f85')));fig.update_layout(xaxis_title='Fréquence de dépassement empirique (%)',yaxis_title='Débit (m³/s)',height=300);chart21(st,fig,width='stretch')
            key=hashlib.sha256(json.dumps({'avant':asdict(a),'apres':asdict(b),'d50':d50,'tc':tc},sort_keys=True).encode()+d.to_csv(index=False).encode()+str((start,end,source)).encode()).hexdigest()
            if st.button('Calculer la comparaison hydrologique',type='primary'):
                with st.spinner('Calcul des jours modélisables…'):
                    bar=st.progress(0.,text='Calcul des débits distincts');out=common_daily(d,a,b,d50,tc,progress=bar.progress);bar.empty();out.attrs.update(start=str(start.date()),end=str(end.date()));st.session_state.hydresult6=(key,out)
                    st.session_state.hydreport9=(hydro_signature(p),out,source)
            saved=st.session_state.get('hydresult6')
            if saved and saved[0]==key:
                out=saved[1];cv=coverage(out);cols=st.columns(3);cols[0].metric('Couverture observations',f'{cv["Couverture observations (%)"]:.1f} %');cols[1].metric('Domaine commun / observés',f'{cv["Couverture commune (%)"]:.1f} %');cols[2].metric('Domaine commun / période',f'{cv["Couverture totale modèle (%)"]:.1f} %')
                freq=st.radio('Regroupement',['Annuel','Mensuel'],horizontal=True);stats=period_stats(out,freq=='Mensuel');st.dataframe(stats.round(2),width='stretch')
                fig=go.Figure()
                for name in ['Avant','Après']:fig.add_bar(x=stats.Période,y=stats[name+' majeur (%)'],name=name,marker_color=COLORS[name])
                fig.update_layout(barmode='group',yaxis_title='Jours de sollicitation (%) — domaine commun',height=350);chart21(st,fig,width='stretch')
                fig=go.Figure()
                for name in ['Avant','Après']:fig.add_bar(x=stats.Période,y=stats[name+' mobilité (%)'],name=name,marker_color=COLORS[name])
                fig.update_layout(barmode='group',yaxis_title='Mobilité indicative (%) — domaine commun',height=320);chart21(st,fig,width='stretch')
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
        f=guarded_upload16(st,'Mesures hydrauliques CSV',type='csv')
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
                    fig.update_layout(xaxis_title='Q (m³/s)',yaxis_title='Cote (m)',height=380);chart21(st,fig,width='stretch')
                st.dataframe(res.round(3),width='stretch');st.download_button('Exporter les résidus',res.to_csv(index=False,sep=';'),'mesures_comparaison.csv')
            except Exception as e:st.error(str(e))
    elif page=='Science V9':
        science9(st,p)
    elif page=='Exports et sauvegarde':
        st.header('Enregistrer et partager un projet')
        if st.session_state.get('troncon11'):st.info('Le rapport général contient aussi le diagnostic de la section locale, indépendante du tronçon. Pour un bilan exclusivement longitudinal, utilisez le fichier Excel de Simulation et bilan.')
        with st.expander('Métadonnées du projet'):
            meta=st.session_state.setdefault('metadata10',{})
            for label in ['Cours d’eau / tronçon','Origine et date des levés','Référentiel vertical','Hypothèses et remarques']:
                meta[label]=st.text_area(label,value=meta.get(label,''),max_chars=1000,key='meta10'+label+str(rev))
        archive=workspace_bytes(p,st.session_state)
        if len(archive)>12_000_000:st.warning('Archive supérieure à la limite de réimportation de 12 Mo. Conservez cette copie de secours ; il faudra réduire la taille du projet pour le rouvrir dans le logiciel.')
        st.download_button('Sauvegarder le projet JSON complet',archive,'fluviorestore_projet.json','application/json');st.caption('Profils, paramètres, variantes, brouillon et journal, métadonnées, tronçon multi-sections, réglages longitudinaux V14 et dernière chronique chargée. Les analyses doivent être recalculées après ouverture. Ne pas partager de données confidentielles.')
        f=guarded_upload16(st,'Ouvrir un projet JSON',type='json')
        if f and st.checkbox('Je confirme le remplacement du projet actuel',key='report31confirm') and st.button('Charger le projet'):
            try:
                loaded,state=read_workspace(f.getvalue())
                reset_project16(st.session_state,loaded,state);st.rerun()
            except Exception as e:st.error('Projet invalide : '+str(e))
        st.divider();st.subheader('Restituer les résultats du projet courant')
        st.caption('Les fichiers JSON servent à reprendre le travail ; les rapports et tableaux servent à restituer les calculs compatibles.')
        with st.expander('Bilan géométrique des terrassements'):
            earthwork_panel(st,a,b,'report')
        for col,s,name in zip(st.columns(2),[a,b],['avant','apres']):col.download_button('Profil '+name+' CSV',section_frame(s).to_csv(index=False),'profil_'+name+'.csv')
        if st.button('Préparer le graphique PNG',key='pngprepare16'):
            st.session_state['png16']=(scientific_signature(p),png_profile(a,b))
        png=st.session_state.get('png16')
        if png and png[0]==scientific_signature(p):st.download_button('Graphique des profils PNG',png[1],'profils.png','image/png',on_click='ignore')
        try:
            df=compare(a,b,Q,d50,tc);st.download_button('Comparaison CSV',df.to_csv(sep=';'),'diagnostic.csv')
            if st.button('Préparer PDF et Excel du diagnostic local',key='localexports16'):
                with st.spinner('Préparation des fichiers…'):st.session_state['localexports16_data']=(scientific_signature(p),report_pdf(p,df),excel_export(p,df))
            local=st.session_state.get('localexports16_data')
            if local and local[0]==scientific_signature(p):
                st.download_button('Diagnostic PDF',local[1],'diagnostic_fluviorestore.pdf','application/pdf',on_click='ignore');st.download_button('Classeur Excel',local[2],'diagnostic_fluviorestore.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',on_click='ignore')
            st.subheader('Rapport scientifique étendu')
            st.info('Le diagnostic de section locale est indépendant. Le rapport étendu ajoute les résultats longitudinaux et réseau compatibles dans des chapitres distincts ; vérifiez le périmètre de chaque tableau.')
            saved=st.session_state.get('hydreport9');valid=bool(saved and saved[0]==hydro_signature(p));aligned=st.checkbox('Inclure les terrassements : je confirme les mêmes repères x et z',key='reportaligned9');include=st.checkbox('Inclure le dernier bilan hydrologique calculé',value=valid,disabled=not valid,key='reporthyd9')
            if not valid:st.caption('Aucun bilan hydrologique compatible : recalculer dans Hydrologie pour l’inclure.')
            if valid:st.caption('Dernier bilan compatible : '+saved[2]+f' · {saved[1].date.min():%d/%m/%Y} – {saved[1].date.max():%d/%m/%Y}')
            hyd=saved[1] if valid and include else None;source=saved[2] if valid and include else '';science=current_science(p,st.session_state)
            if hm_current(st.session_state.get('troncon11'),p,st.session_state):st.caption('Le ZIP inclut également le dernier diagnostic hydromorphologique V13 calculé et compatible avec le tronçon. Le PDF étendu comprend également les résultats longitudinaux compatibles ; les réglages V14 sont sauvegardés dans le JSON.')
            st.caption('Dernières analyses compatibles incluses : '+(', '.join({'cal':'calage','mc':'Monte-Carlo'}[k] for k in science) if science else 'aucun calage ou Monte-Carlo calculé pour ces paramètres.'))
            key20=export_key20(p,st.session_state,hyd,source,aligned)
            if st.button('Préparer le rapport scientifique PDF',key='reportprepare16'):
                with st.spinner('Préparation du rapport scientifique…'):
                    st.session_state['report20']=(key20,report_pdf(p,df,hyd,source,aligned,science,st.session_state))
            if st.session_state.get('report20',(None,))[0]==key20:
                st.download_button('Télécharger le rapport scientifique PDF',st.session_state['report20'][1],'rapport_fluviorestore.pdf','application/pdf',key='report9',on_click='ignore')
            if st.button('Préparer le ZIP complet',key='zip10'):
                with st.spinner('Génération des exports…'):
                    st.session_state['zip20']=(key20,export_zip10(p,st.session_state,df,hyd,source,aligned))
            if st.session_state.get('zip20',(None,))[0]==key20:
                st.download_button('Télécharger le ZIP complet',st.session_state['zip20'][1],'fluviorestore_diagnostic.zip','application/zip',on_click='ignore')
            if any(st.session_state.get(k,(None,))[0] not in (None,key20) for k in ('report20','zip20')):
                st.caption('Projet modifié : préparer de nouveau les exports étendus.')
                for k in ('report20','zip20'):
                    if st.session_state.get(k,(None,))[0]!=key20:st.session_state.pop(k,None)

        except ValueError as e:st.warning(str(e))
    elif page=='Évaluation V28':
        if quick_panel291(st,p,go_to):
            assessment28_page(st,p,rev,go_to)
    elif page=='Contrôle qualité V14':
        quality_page14(st,p)
    elif page=='Documentation':
        st.header('Méthodes, validation et guide utilisateur');resources31(st,go_to);st.divider();st.write(LIMITS)
        st.markdown('**V20 :** nouvelle identité FluvioRestore, accueil public, navigation et guide français/anglais, exemples, confidentialité et téléchargements persistants dans la session. Les modules scientifiques détaillés restent en français. Anciennes sauvegardes HydroRestore compatibles.')
        st.button('Ouvrir le guide de démarrage',key='docguide20',on_click=go_to,args=('Guide V20',))
        st.markdown('**V29 :** '+LIMITS29)
        st.markdown('**V28 :** évaluation multicritère à objectifs explicites, sans note écologique. '+LIMITS28)
        st.markdown('**V27 :** bilan sédimentaire conservatif par bief, hydraulique figée. '+LIMITS27)
        st.markdown('**V26 :** diagnostic des seuils de connexion latérale, surverse libre potentielle et fréquence sur chronique, sans réseau hydraulique couplé.')
        st.markdown('**V25 :** interventions géométriques longitudinales, mouilles, radiers et bancs, avec volumes indicatifs et modification des profils projetés.')
        st.markdown('**V24 :** maillage 3D du corridor, profils et surfaces d’eau géométriques avant / après. Aucun MNT ni simulation 2D.')
        st.markdown('**V23 :** dessin des axes sur carte Leaflet, tracé restauré distinct, comparaison de chaînages et simulation exploratoire par axe. Le déplacement des profils est une hypothèse géométrique et non un levé du terrain.')
        st.markdown('**V22 :** parcours orienté projet, carte centrale, création explicite du tronçon depuis un axe, lecture des profils liés aux sections, contrôle des chaînages.')
        st.markdown('**V21 :** nouvelle identité graphique, accueil illustré, cartes de navigation, comparaisons relatives côte à côte, schémas de principe et logo dans le PDF. Aucun changement de modèle physique.')
        st.markdown('**V19 :** vérification numérique indépendante et comparaison aux références externes. '+VALID19_LIMITS+' [Référence USACE]('+VALID19_REF+').')
        st.markdown('**V18 :** transport potentiel et diversité hydraulique à partir des états V17, seuils échantillonnés et gradients de capacité. '+SED18_LIMITS+' [MPM]('+SED18_REF_MPM+') · [Engelund-Hansen]('+SED18_REF_EH+').')
        st.markdown('**V17 :** module indépendant de pas standards avec alpha variable, rugosités par zone, apports, courbe de tarage et calage exploratoire. '+LIMITS17)
        st.markdown('**V16 :** navigation en cinq espaces, modes débutant/expert, assistant de création, annulation/rétablissement dans l’atelier, contrôle CSV, progression des calculs et exports principaux à la demande. Les profils du projet courant et ceux du tronçon restent des objets distincts ; les transferts passent par l’atelier.')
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
            tests=all_tests292();st.metric('Tests réussis',f'{tests.Réussi.sum()}/{len(tests)}');st.dataframe(tests,width='stretch',hide_index=True)
        st.warning('Tests analytiques et numériques, non validation par mesures de terrain. Ne pas importer de données confidentielles sur un hébergement public.')


def table17(text,columns,maxrows=100):
    if not text.strip():return pd.DataFrame(columns=columns)
    d=pd.read_csv(io.StringIO(text),sep=';')
    if list(d.columns)!=columns or len(d)>maxrows:raise ValueError('Colonnes attendues : '+ ';'.join(columns))
    return d


def advanced_page17(st,p,rev):
    st.header('Hydraulique avancée · V17')
    st.caption('Pas standards avec énergie cinétique pondérée, débit variable et conditions aval personnalisables.')
    state=st.session_state
    if 'troncon11' not in state:state.troncon11=dict(sections=demo_troncon(),source='Tronçon fictif de démonstration',reference='Repère fictif commun (m)',aligned=True)
    data=state.troncon11;ss=validate_troncon(data['sections']);gid=reach_geometry_id(data);key=gid[:12]+str(rev)
    st.caption('Source : '+data['source']+' · Référentiel : '+data['reference'])
    if st.button('Configurer le tronçon',key='open17'):
        state.hr_page='Tronçon V11';st.rerun()
    if not data.get('aligned') or not str(data.get('reference','')).strip():st.warning('Confirmer le référentiel vertical commun dans Tronçon fluvial.');return
    a,b=ss[-1]['avant'],ss[-1]['apres'];lo=max(min(a.z),min(b.z));hi=min(a.z[0],a.z[-1],b.z[0],b.z[-1]);suggest=(lo+hi)/2
    if data['source']=='Tronçon fictif de démonstration' and lo<101.7<hi:suggest=101.7
    saved=state.get('config17saved')
    cfg=config17(ss,{'mode':'normal'})
    if saved:
        try:
            cfg=config17(ss,saved[1])
            if saved[0]!=gid:st.info('Anciens réglages préremplis : vérifiez-les puis cliquez sur Calculer pour les confirmer sur la nouvelle géométrie.')
        except (ValueError,TypeError,KeyError):
            st.warning('Certains anciens réglages (apports ou zones de rugosité) ne correspondent plus aux sections. Ils restent conservés jusqu’à votre prochaine validation. Le formulaire propose une base standard.')
            st.download_button('Récupérer tous les réglages précédents',json.dumps(saved[1],ensure_ascii=False,indent=2),'hydraulique_precedente.json','application/json',key='saved17old31',on_click='ignore')
    # Keep a stable editor baseline within one page visit; avoid applying dynamic-row edits twice.
    baseline_key='baseline17'+key
    if baseline_key not in state:state[baseline_key]=cfg
    cfg=state[baseline_key]
    ratings=pd.DataFrame(cfg['rating'] or [(max(.01,p['Q']/2),suggest-.1),(p['Q']*2,suggest+.2)],columns=['Q','cote'])
    inflows=pd.DataFrame([{'section':i['section'],'Q_apport':cfg['inflows'].get(i['section'],(0.,suggest,0.))[0],'charge_apport':cfg['inflows'].get(i['section'],(0.,suggest,0.))[1],'perte_melange':cfg['inflows'].get(i['section'],(0.,suggest,0.))[2]} for i in ss[1:]])
    zones=pd.DataFrame([{'section':k.rsplit('|',1)[0],'scenario':k.rsplit('|',1)[1],'x_debut':a,'x_fin':b,'n':n} for k,v in cfg['zones'].items() for a,b,n in v],columns=['section','scenario','x_debut','x_fin','n']).astype({'section':'string','scenario':'string','x_debut':'float64','x_fin':'float64','n':'float64'})
    with st.form('form17'+key):
        st.subheader('Conditions aux limites et énergie')
        labels={'cote':'Cote aval commune','normal':'Hauteur normale aval','tarage':'Courbe de tarage Q/cote'};m=st.selectbox('Condition aval',list(labels),index=list(labels).index(cfg['mode']),format_func=labels.get)
        cols=st.columns(3);h=cols[0].number_input('Cote aval (m) · mode cote',value=float(cfg['stage']),format='%.3f');cc=cols[1].number_input('Contraction',0.,1.,float(cfg['cc']),step=.05);ce=cols[2].number_input('Expansion',0.,1.,float(cfg['ce']),step=.05)
        weighted=st.checkbox('Corriger la charge cinétique par α',value=cfg['weighted'],help='Coefficient de pondération de la charge cinétique : H = z + y + α V²/(2g). Si désactivé, α = 1.');factor=st.number_input('Multiplicateur commun de Manning',.2,3.,float(cfg['factor']),step=.05)
        st.caption('Q amont = débit global de la barre latérale. Pour comparer les scénarios, les apports et la condition aval sont communs.')
        qs=st.text_input('Débits amont supplémentaires (m³/s), séparés par des ;',value='',help='Optionnel, au maximum quatre valeurs en plus du débit global.')
        with st.expander('Courbe de tarage aval'):
            st.caption('Q en m³/s, cote absolue en m. Interpolation linéaire uniquement dans le domaine renseigné. Les valeurs d’exemple sont fictives et non mesurées.')
            rt=st.data_editor(ratings,num_rows='dynamic',key='rating17'+key,hide_index=True,width='stretch')
        with st.expander('Apports latéraux par bief'):
            st.caption('Chaque ligne représente le bief qui se termine à la section indiquée. Q_apport en m³/s, charge_apport = charge totale de l’apport dans le référentiel commun (m), perte_melange en m. Valeurs nulles pour aucun apport. Pas de prélèvement.')
            it=st.data_editor(inflows,disabled=['section'],key='in17'+key,hide_index=True,width='stretch')
        with st.expander('Zones de rugosité personnalisées'):
            st.caption('Ajouter des lignes : nom de section, avant/apres, bornes x en m et Manning n. Les zones ne doivent pas se chevaucher ; ailleurs, les rugosités du profil sont conservées. Les zones personnalisées sont propres au solveur V17.')
            st.dataframe(pd.DataFrame([{'section':i['section'],'scenario':w,'x min':i[w].x[0],'x max':i[w].x[-1]} for i in ss for w in ('avant','apres')]),hide_index=True,width='stretch')
            zt=st.data_editor(zones,num_rows='dynamic',key='zones17'+key,hide_index=True,width='stretch',column_config={'section':st.column_config.SelectboxColumn(options=[i['section'] for i in ss]),'scenario':st.column_config.SelectboxColumn(options=['avant','apres']),'x_debut':st.column_config.NumberColumn(),'x_fin':st.column_config.NumberColumn(),'n':st.column_config.NumberColumn(format='%.3f')})
        submit=st.form_submit_button('Calculer les lignes d’eau avancées',type='primary')
    if submit:
        state.pop('result17',None)
        try:
            zz={}
            for i in zt.itertuples(index=False):zz.setdefault(str(i.section)+'|'+str(i.scenario),[]).append([float(i.x_debut),float(i.x_fin),float(i.n)])
            extra=[float(v.strip().replace(',','.')) for v in qs.split(';') if v.strip()];flows=list(dict.fromkeys([float(p['Q'])]+extra))
            if len(flows)>5 or not np.isfinite(flows).all() or any(not .01<=v<=10000 for v in flows):raise ValueError('1 à 5 débits entre 0,01 et 10 000 m³/s.')
            new=config17(ss,dict(mode=m,stage=h,cc=cc,ce=ce,weighted=weighted,factor=factor,rating=rt[['Q','cote']].astype(float).values.tolist() if m=='tarage' else [],inflows={i.section:(i.Q_apport,i.charge_apport,i.perte_melange) for i in it.itertuples(index=False)},zones=zz))
            # Bound cost of the new experimental module on shared hosting.
            if sum(len(i[w].x) for i in ss for w in ('avant','apres'))*len(flows)>6000:raise ValueError('Étude trop volumineuse : réduire le nombre de points ou de débits pour V17.')
            progress=st.progress(0);out=[]
            for j,q in enumerate(flows):
                out.append(compare17(data,q,new).assign(Q_amont=q));progress.progress((j+1)/len(flows))
            state['config17saved']=(gid,new);state['result17']=(signature17(data,p,new),new,pd.concat(out,ignore_index=True));cfg=new
        except (ValueError,TypeError,KeyError,OverflowError) as e:st.error(str(e))
    result=current17(data,p,state)
    if not result:st.info('Lancer le calcul avec les paramètres actuels.');return
    rows=result[2];cfg=result[1];st.caption('Résultats des derniers réglages validés ; toute modification du formulaire doit être recalculée.')
    q=st.selectbox('Débit amont à afficher',list(rows.Q_amont.unique()),key='qshow17'+key);r=rows[rows.Q_amont==q];valid=r['État']=='OK';c=st.columns(3);c[0].metric('Sections résolues',f'{valid.sum()}/{len(r)}');c[1].metric('Alpha maximal',f'{r.Alpha.max():.3f}' if valid.any() else '—');c[2].metric('Débit aval (m³/s)',f'{r["Débit (m³/s)"].max():.2f}')
    if not valid.all():st.warning('Solution partielle : les sections non résolues sont signalées ; aucune interpolation à travers ces échecs.')
    chart21(st,gvf_figure(r),width='stretch');fig=make_subplots(rows=2,cols=2,subplot_titles=['Coefficient alpha','Débit','Froude global','Vitesse moyenne'])
    for name,color in COLORS.items():
        v=r[r['Scénario']==name]
        for j,k in enumerate(['Alpha','Débit (m³/s)','Froude global','Vitesse (m/s)']):fig.add_scatter(x=v['PK (m)'],y=v[k],name=name,legendgroup=name,showlegend=j==0,line=dict(color=color),mode='lines+markers',row=j//2+1,col=j%2+1)
    fig.update_xaxes(title_text='PK (m)');fig.update_layout(height=490);chart21(st,fig,width='stretch')
    st.dataframe(r.round(6),hide_index=True,width='stretch');st.download_button('Exporter les résultats V17 (CSV)',rows.to_csv(index=False,sep=';'),'hydraulique_v17.csv',on_click='ignore');st.download_button('Exporter les hypothèses V17',json.dumps(cfg,ensure_ascii=False,indent=2),'hypotheses_v17.json',on_click='ignore')
    with st.expander('Sensibilité à l’espacement des sections'):
        w=st.radio('Scénario',['avant','apres'],format_func=str.capitalize,key='convw17')
        if st.button('Comparer avec un maillage espacé',key='conv17'):
            try:
                c=convergence17(data,q,cfg,w);st.dataframe(c.round(5),hide_index=True);st.caption('Retrait d’une section sur deux : indicateur de sensibilité, pas une preuve de convergence vers la solution exacte.')
            except ValueError as e:st.warning(str(e))
    with st.expander('Calage longitudinal exploratoire'):
        st.caption('CSV : section;cote;usage. Au moins deux sections de calage et une de contrôle spatial, toutes au débit affiché. La cote aval doit être indépendante des observations utilisées pour le calage. Le contrôle spatial ne constitue pas une validation indépendante sur un autre débit.')
        st.download_button('Modèle CSV (cotes fictives)',f'section;cote;usage\n{ss[0]["section"]};{suggest+.2};calage\n{ss[1]["section"]};{suggest+.1};calage\n{ss[min(2,len(ss)-1)]["section"]};{suggest};controle\n','modele_calage_v17.csv',on_click='ignore')
        f=guarded_upload16(st,'Mesures longitudinales',type='csv',key='calfile17');w=st.radio('Scénario à caler',['avant','apres'],key='calw17');bounds=st.slider('Plage du facteur',.2,3.,(.7,1.3),step=.05,key='calbounds17');steps=st.slider('Nombre de facteurs testés',3,15,7,key='calsteps17')
        if st.button('Caler Manning',disabled=f is None,key='calrun17'):
            try:
                if sum(len(i[w].x) for i in ss)*steps>6000:raise ValueError('Réduire le nombre de points ou de facteurs.')
                obs=pd.read_csv(f,sep=None,engine='python');fac,d,scores=calibrate17(data,q,cfg,w,obs,*bounds,steps);st.metric('Facteur retenu sur la grille',f'{fac:.3f}');st.dataframe(d,hide_index=True);st.dataframe(scores,hide_index=True)
                for name,g in d.groupby('usage'):
                    e=g.residu.dropna();st.write(f'{name} : {len(e)}/{len(g)} comparables ; RMSE = {np.sqrt(np.mean(e**2)):.4f} m' if len(e) else f'{name} : aucune mesure comparable.')
                st.caption('Pour appliquer le facteur, le reporter dans le formulaire principal et recalculer. Aucun changement automatique des profils.')
            except (ValueError,TypeError,KeyError) as e:st.error(str(e))
    st.warning(LIMITS17)
    with st.expander('Méthode et hypothèses'):
        st.latex(r'\alpha=\frac{\sum_i A_i V_i^3}{A V^3},\quad H=z_{eau}+\alpha V^2/(2g)')
        st.latex(r'Q_d=Q_u+Q_l,\quad Q_dH_d=Q_uH_u+Q_lH_l-\bar Q(h_f+h_t+h_m)')
        st.markdown('Le second bilan est une approximation propre à FluvioRestore pour les apports répartis. [USACE — subdivision des sections](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/6.1/theoretical-basis-for-one-dimensional-and-two-dimensional-hydrodynamic-calculations/1d-steady-flow-water-surface-profiles/cross-section-subdivision-for-conveyance-calculations).')



def sediment_page18(st,p,rev):
    st.header('Transport sédimentaire · V18')
    st.caption('Mobilité, capacité de transport et conditions hydrauliques à partir des derniers états calculés par le moteur V17.')
    state=st.session_state;data=state.get('troncon11');adv=current17(data,p,state)
    if not adv:
        st.info('Calculer d’abord les lignes d’eau avancées dans Hydraulique avancée. Ajouter plusieurs débits amont si vous souhaitez encadrer les seuils de mobilité.')
        if st.button('Ouvrir Hydraulique avancée',key='go18'):
            state.hr_page='Hydraulique V17';st.rerun()
        return
    ss=validate_troncon(data['sections']);gid=reach_geometry_id(data);key=gid[:12]+str(rev);saved=state.get('config18saved');g,r=sed18_defaults(ss,p),(.2,1.5,.2,1.)
    if saved:
        try:
            g,r=sed18_config(ss,saved[1],saved[2])
            if saved[0]!=gid:st.info('Granulométrie précédente préremplie : vérifier la représentativité sur la nouvelle géométrie avant calcul.')
        except (ValueError,TypeError,KeyError):
            st.warning('Les anciens matériaux ne correspondent plus aux sections. Ils restent enregistrés jusqu’à validation de nouvelles valeurs.')
            st.download_button('Récupérer les matériaux précédents',saved[1].to_csv(index=False),'materiaux_precedents.csv','text/csv',key='saved18old31',on_click='ignore')
    # Keep data_editor input stable for a page visit, including after a submitted form.
    bk='baseline18'+key
    if bk not in state:state[bk]=(g.copy(),r)
    g,r=state[bk]
    st.caption('Débits amont calculés (m³/s) : '+', '.join(f'{q:g}' for q in sorted(adv[2].Q_amont.unique()))+' · Source : '+data['source'])
    with st.expander('Importer une courbe granulométrique cumulée'):
        st.caption('CSV diametre_mm,passant_pct ; interpolation logarithmique des D16, D50 et D84. Le CSV doit couvrir 16–84 %. Reporter les valeurs dans le tableau. La courbe brute n’est pas sauvegardée.')
        st.download_button('Modèle CSV fictif','diametre_mm;passant_pct\n1;0\n5;16\n20;50\n50;84\n100;100\n','modele_granulometrie.csv',on_click='ignore')
        f=guarded_upload16(st,'Courbe granulométrique CSV',type='csv',key='graincurve18'+key)
        if f:
            try:
                c=pd.read_csv(f,sep=None,engine='python');d=sediment_curve18(c);st.write({k:round(float(v),3) for k,v in zip(HM_GRAINS,d)});fig=go.Figure(go.Scatter(x=c.diametre_mm,y=c.passant_pct,mode='lines+markers'));fig.update_layout(xaxis_type='log',xaxis_title='Diamètre (mm)',yaxis_title='Passant cumulé (%)',height=280);chart21(st,fig,width='stretch')
            except (ValueError,TypeError,KeyError) as e:st.error(str(e))
    with st.form('sedform18'+key):
        st.subheader('Matériaux par section et scénario')
        st.caption('rho_s en kg/m³ ; theta_c = seuil de mobilité de Shields choisi (indépendant des seuils fixes MPM). fraction_grains = fraction de la contrainte totale attribuée aux grains (0 à 1). Confirmer matériau non cohésif et compatibilité avec la loi choisie. Valeurs initiales fictives.')
        gt=st.data_editor(g,disabled=['Section','Scénario'],hide_index=True,width='stretch',key='sedtable18'+key,column_config={'loi':st.column_config.SelectboxColumn(options=['MPM','MPM-WP','EH','Aucune']),'non_cohesif':st.column_config.CheckboxColumn('Matériau compatible confirmé'),'fraction_grains':st.column_config.NumberColumn(min_value=0.,max_value=1.,format='%.3f'),'theta_c':st.column_config.NumberColumn(format='%.4f')})
        st.caption('MPM et MPM-WP : charriage. EH : charge totale. V18 refuse les matériaux hors de critères granulométriques prudents ; ces critères ne garantissent pas la validité d’une loi.')
        confirm=st.checkbox('Confirmer toutes les lignes comme matériaux compatibles pour cette étude (hypothèse à justifier)',value=False)
        st.subheader('Plages de conditions hydrauliques')
        cols=st.columns(4);dmin=cols[0].number_input('Profondeur min (m)',0.,100.,float(r[0]));dmax=cols[1].number_input('Profondeur max (m)',0.,100.,float(r[1]));vmin=cols[2].number_input('Vitesse min (m/s)',0.,100.,float(r[2]));vmax=cols[3].number_input('Vitesse max (m/s)',0.,100.,float(r[3]))
        submit=st.form_submit_button('Calculer le diagnostic sédimentaire',type='primary')
    if submit:
        state.pop('result18',None)
        try:
            if confirm:gt=gt.copy();gt['non_cohesif']=True
            gg,rr=sed18_config(ss,gt,(dmin,dmax,vmin,vmax));state['config18saved']=(gid,gg,rr)
            with st.spinner('Calcul des capacités et des indicateurs par section…'):
                results=sed18_diagnostic(data,p,adv,gg,rr);state['result18']=(sed18_signature(data,p,adv,gg,rr),gg,rr,results)
        except (ValueError,TypeError,KeyError) as e:st.error(str(e))
    result=sed18_current(data,p,state)
    if not result:st.info('Valider les réglages et calculer le diagnostic.');return
    rows,parts=result[3];q=st.selectbox('Débit amont affiché (m³/s)',list(rows.Q_amont.unique()),key='sedq18'+key);d=rows[rows.Q_amont==q];valid=d['État'].eq('OK');ok=d['État transport'].eq('OK');cols=st.columns(3);cols[0].metric('Hydraulique résolue',f'{valid.sum()}/{len(d)}');cols[1].metric('Capacités calculables',f'{ok.sum()}/{len(d)}');cols[2].metric('D50 au seuil ou au-dessus',f'{d["Shields D50 / seuil"].ge(1).sum()}/{d["Shields D50 / seuil"].notna().sum()}')
    st.caption('Résultats des derniers réglages validés ; recalculer après toute modification.')
    if not ok.all():st.warning('Certaines capacités sont indisponibles : consulter la colonne État transport. Une valeur manquante n’est pas un transport nul.')
    tabs=st.tabs(['Mobilité et transport','Seuils de débit','Gradients et comparaison','Diversité hydraulique','Données et exports'])
    with tabs[0]:
        chart21(st,hm_figure(d,['Shields D50 / seuil','Contrainte granulaire (Pa)','Puissance spécifique (W/m²)']),width='stretch')
        fig=go.Figure()
        for (law,sc),_ in d[ok].groupby(['Loi','Scénario']):
            a=d[d.Scénario==sc].sort_values('PK (m)');fig.add_scatter(x=a['PK (m)'],y=a['Capacité (kg/s)'].where(a.Loi.eq(law)&a['État transport'].eq('OK')),name=f'{sc} · {law}',mode='markers',connectgaps=False)
        fig.update_layout(xaxis_title='PK (m)',yaxis_title='Capacité potentielle (kg/s)',height=380);chart21(st,fig,width='stretch');st.caption('Lois et types de charge distincts ; ne pas sommer les capacités entre sections ou comparer charriage et charge totale.')
        st.dataframe(d[['Section','Scénario','Loi','Type de charge','État','État transport','Capacité (kg/s)','Shields D16 / seuil','Shields D50 / seuil','Shields D84 / seuil']].round(5),hide_index=True,width='stretch')
    with tabs[1]:
        st.caption('Premier débit amont testé atteignant le seuil, pas un débit critique exact. Les apports latéraux restent ceux du calcul V17.')
        st.dataframe(sed18_thresholds(rows),hide_index=True,width='stretch')
        sec=st.selectbox('Section à examiner',[x['section'] for x in ss],key='sedsec18'+key);fig=go.Figure()
        for name,color in COLORS.items():
            a=rows[(rows.Section==sec)&(rows.Scénario==name)].sort_values('Q_amont');fig.add_scatter(x=a.Q_amont,y=a['Shields D50 / seuil'],mode='lines+markers',name=name,line=dict(color=color),connectgaps=False)
        fig.add_hline(y=1,line_dash='dot');fig.update_layout(xaxis_title='Q amont (m³/s)',yaxis_title='Shields D50 / seuil',height=340);chart21(st,fig,width='stretch')
    with tabs[2]:
        st.subheader('Gradients longitudinaux de capacité');st.dataframe(sed18_gradients(d).round(6),hide_index=True,width='stretch');st.caption('Capacité aval moins capacité amont ; ce gradient ne prédit pas l’érosion ou le dépôt effectif. Pas de bilan sédimentaire réel sans flux entrants et sortants mesurés ou modélisés.')
        st.subheader('Comparaison multicritère avant/après');st.dataframe(sed18_paired(d).round(5),hide_index=True,width='stretch');st.caption('Pas de score global : interpréter les écarts selon les objectifs du projet.')
    with tabs[3]:
        chart21(st,hm_figure(d,['Débit majeur (%)','Surface dans les plages (%)','CV vitesse panneaux']),width='stretch')
        if not parts.empty:
            a=parts[parts.Q_amont==q];classes=a.groupby(['Section','Scénario','Classe hydraulique'],as_index=False)['Section active (m²)'].sum();classes['Part de section (%)']=100*classes['Section active (m²)']/classes.groupby(['Section','Scénario'])['Section active (m²)'].transform('sum');st.dataframe(classes.round(3),hide_index=True,width='stretch')
        st.caption('Classes indicatives profondeur-vitesse par panneau. Le débit majeur représente une sollicitation hydraulique, pas une preuve de connexion longitudinale du lit majeur.')
        gis=state.get('gis15')
        if gis:
            try:
                geo=gis_validate(gis,ss);length,direct,sinu=gis_metrics(geo['axis']);st.metric('Sinuosité de l’axe SIG',f'{sinu:.3f}' if sinu is not None else 'Indéterminée');st.caption('Sinuosité calculée sur l’axe SIG unique, pas une comparaison morphologique avant/après.')
            except (KeyError,ValueError,TypeError):st.caption('Axe SIG non exploitable pour le tronçon actuel.')
    with tabs[4]:
        st.dataframe(d.round(5),hide_index=True,width='stretch');st.download_button('Exporter Excel V18',sed18_excel(result),'sediments_v18.xlsx',on_click='ignore');st.download_button('Exporter toutes les sections CSV',rows.to_csv(index=False,sep=';'),'sediments_v18.csv',on_click='ignore')
    st.warning(SED18_LIMITS)
    with st.expander('Équations et références'):
        st.latex(r'\tau_g=f_g\rho g R_m S_f,\quad \theta=\tau_g/((\rho_s-\rho)gD)')
        st.latex(r'q_b^*=8(\theta-0.047)_+^{1.5},\quad q_{b,WP}^*=3.97(\theta-0.0495)_+^{1.5}')
        st.latex(r'Q_{s,b}=\rho_s B_m q_b^*\sqrt{g(s-1)D^3}')
        st.latex(r'Q_{s,EH}=0.05\rho_s B_m V_m^2\sqrt{D/(g(s-1))}\theta^{1.5}')
        st.markdown('[USACE — Meyer-Peter Müller]('+SED18_REF_MPM+') · [USACE — Engelund-Hansen]('+SED18_REF_EH+')')





def validation_page19(st,p,rev):
    st.header('Validation scientifique · V19')
    st.warning(VALID19_LIMITS)
    state=st.session_state
    tab1,tab2,tab3=st.tabs(['Cas de référence','Comparaison externe','Protocole terrain / HEC-RAS'])
    with tab1:
        st.write('Chenal trapézoïdal fictif : fond 8 m, talus 1H/1V, Manning 0,030, pente 0,001, longueur 800 m, Q = 20 m³/s. Référence indépendante : géométrie analytique, Manning et intégration de l’équation différentielle du remous (SciPy solve_ivp).')
        st.latex(r'\frac{dy}{dx}=\frac{S_0-S_f}{1-Fr^2}')
        if st.button('Exécuter les cas de référence',key='bench19'):
            with st.spinner('Calcul des références et des profils…'):state['benchmark19']=benchmark19()
        if state.get('benchmark19') is not None:
            b,d=state['benchmark19'];st.metric('Cas réussis',f'{b.Réussi.sum()}/{len(b)}');st.dataframe(b,width='stretch',hide_index=True)
            fig=go.Figure()
            for name,g in d.groupby('Cas',sort=False):fig.add_scatter(x=g['PK (m)'],y=g['Résidu (m)']*1000,mode='lines+markers',name=name)
            fig.update_layout(xaxis_title='PK (m)',yaxis_title='FluvioRestore − référence (mm)');chart21(st,fig,use_container_width=True,key='bench19plot')
            st.download_button('Exporter les cas de référence CSV',b.to_csv(index=False),'cas_reference_v19.csv',on_click='ignore');st.download_button('Exporter les profils de référence CSV',d.to_csv(index=False),'profils_reference_v19.csv',on_click='ignore')
    with tab2:
        tr=state.get('troncon11');adv=current17(tr,p,state)
        if not adv:st.info('Calculez d’abord Hydraulique avancée (V17) pour les débits de référence.')
        else:
            st.download_button('Télécharger le modèle CSV à compléter',reference_template19(adv[2]).to_csv(index=False),'references_a_completer.csv',on_click='ignore')
            st.caption('cote_m : cote absolue en mètres ; q_amont : débit amont du modèle (et non débit local) ; usage : controle, calage ou limite. Supprimer les lignes sans mesure. Les identifiants sont sensibles à la casse.')
            prior=state.get('reference19saved');prior=prior if prior and prior[0]==reach_geometry_id(tr) else None
            mode=st.radio('Données de référence',['Importer un CSV','Réutiliser les références sauvegardées'] if prior else ['Importer un CSV'],key='source_mode19'+str(rev));ref=None
            if mode=='Importer un CSV':
                f=guarded_upload16(st,'Référence CSV',type='csv',key='ref_upload19'+str(rev))
                if f:
                    try:ref=reference_csv19(f.getvalue())
                    except (ValueError,TypeError,pd.errors.ParserError) as e:st.error(str(e))
            else:ref=prior[1]
            defaults=prior[2] if prior and mode!='Importer un CSV' else {}
            kinds=['Mesures terrain','Résultats HEC-RAS','Autre modèle','Synthétique']
            kind=st.selectbox('Nature de la référence',kinds,index=kinds.index(defaults.get('type','Mesures terrain')) if defaults.get('type') in kinds else 0,key='type19'+str(rev))
            source=st.text_area('Provenance, date, modèle/version et conditions de mesure',value=defaults.get('source',''),max_chars=1000,key='source19'+str(rev))
            confirm=st.checkbox('Je confirme les repères, géométries, débits et conditions comparables, et que les points de contrôle n’ont servi ni au calage ni aux conditions limites.',key='confirm19'+str(rev))
            if ref is not None:st.dataframe(ref,width='stretch',hide_index=True)
            if st.button('Comparer les références',disabled=ref is None or not source.strip() or not confirm,key='compare19'):
                try:
                    meta={'type':kind,'source':source.strip(),'confirmation':'Déclaration utilisateur'};out=compare_reference19(adv[2],ref,tr['sections']);state['reference19saved']=(reach_geometry_id(tr),ref,meta);state['result19']=(signature19(adv,ref,meta),ref,meta,out)
                except (ValueError,TypeError) as e:st.error(str(e))
            saved=current19(tr,p,state)
            if saved:
                _,_,meta,(rows,stats)=saved;st.subheader('Dernière comparaison calculée');st.caption(meta['type']+' · '+meta['source']);st.dataframe(stats,width='stretch',hide_index=True);st.dataframe(rows,width='stretch',hide_index=True)
                paired=rows[rows.appariement.eq('Contrôle')]
                if len(paired):
                    fig=go.Figure(go.Scatter(x=paired.cote_m,y=paired.modele_m,mode='markers',text=paired.section,name='Contrôles'));lo=min(paired.cote_m.min(),paired.modele_m.min());hi=max(paired.cote_m.max(),paired.modele_m.max());fig.add_scatter(x=[lo,hi],y=[lo,hi],mode='lines',name='Identité');fig.update_layout(xaxis_title='Référence (m)',yaxis_title='FluvioRestore (m)');chart21(st,fig,use_container_width=True,key='compare19plot')
                st.download_button('Exporter la comparaison Excel',validation_excel19(saved),'validation_v19.xlsx',on_click='ignore');st.download_button('Exporter les appariements CSV',rows.to_csv(index=False),'appariements_v19.csv',on_click='ignore')
            elif state.get('result19'):st.warning('Comparaison obsolète : relancer le calcul.')
    with tab3:
        st.markdown('''**Protocole reproductible**\n\n1. Relever les profils en travers et la bathymétrie dans un référentiel commun ; préciser la date et les incertitudes.\n2. Documenter les débits (Hub’Eau, jaugeages, affluents) et les cotes observées simultanées.\n3. Définir les conditions aval et les rugosités ; réserver des points indépendants du calage.\n4. Dans HEC-RAS, construire le même tronçon 1D permanent fluvial, avec les mêmes distances, paramètres et conditions limites ; choisir la moyenne arithmétique des pentes de frottement si compatible.\n5. Exporter les cotes d’eau par section et débit et compléter le modèle CSV. Écarter les états non convergés.\n6. Comparer les résidus, le biais, la MAE, la RMSE et la couverture ; discuter les incertitudes et les écarts. Ne pas présenter une comparaison intermodèle comme une validation terrain.\n\n**Cas de terrain :** à définir selon les profils, les cotes et les débits réellement disponibles. Un MNT terrestre ne suffit pas à reconstruire la bathymétrie.''')
        st.markdown('[USACE — méthode des pas standards]('+VALID19_REF+')')



CSS21 = """<style>
:root {--fr-teal:#06464B;--fr-blue:#087BA5;--fr-green:#648D3D;--fr-sand:#C5AB7A;}
.block-container{padding-top:2.1rem;padding-bottom:3rem;max-width:1500px;}
[data-testid="stSidebar"]{border-right:1px solid rgba(100,141,61,.19)}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.42rem}
[data-testid="stSidebar"] button{justify-content:flex-start;text-align:left;border-radius:8px;min-height:34px;font-weight:550;}
[data-testid="stSidebar"] button[kind="primary"],[data-testid="stSidebar"] [data-testid="stBaseButton-primary"],button[kind="primary"],[data-testid="stBaseButton-primary"]{background:#06464B!important;border-color:#06464B!important;color:white!important;}
[data-testid="stSidebar"] button[kind="tertiary"]:hover,[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"]:hover{background:rgba(8,123,165,.10);color:inherit;}
[data-testid="stMetric"]{border:1px solid rgba(100,141,61,.22);border-radius:13px;padding:13px 15px;min-height:100px;}
[data-testid="stMetricValue"]{font-size:1.55rem;font-weight:680;}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px;}
[data-testid="stDataFrame"]{border-radius:10px;overflow:hidden;}
[data-testid="stExpander"] details{border-radius:10px;}
[data-testid="stSidebar"] .hrnavtitle{display:block;font-size:.73rem;font-weight:740;letter-spacing:.08em;text-transform:uppercase;line-height:1.45;margin:0;padding:9px 0;}
[data-testid="stSidebar"] .hrnavdivider{border-top:1px solid rgba(100,141,61,.24);padding-top:15px;}
.fr21-crumb{font-size:.77rem;letter-spacing:.045em;font-weight:650;opacity:.72;margin:0 0 10px;}
.fr21-hero{position:relative;overflow:hidden;border-radius:20px;min-height:265px;padding:30px 34px 32px;background-color:#06464B;background-image:linear-gradient(90deg,rgba(5,45,48,.98) 0%,rgba(5,45,48,.88) 45%,rgba(5,45,48,.20) 100%),url('https://upload.wikimedia.org/wikipedia/commons/4/47/Meandering_river_aerial_photography.jpg');background-size:cover;background-position:center 55%;color:white;}
.fr21-hero h1{font-size:clamp(1.7rem,3.2vw,3rem);line-height:1.12;letter-spacing:-.03em;color:white!important;margin:.55rem 0 .7rem;padding:0;max-width:760px;}
.fr21-hero p{font-size:1rem;line-height:1.55;max-width:650px;color:#e0efed;margin:.25rem 0;}
.fr21-hero .fr21-label{font-size:.72rem;letter-spacing:.13em;text-transform:uppercase;font-weight:700;color:#d9e8cb;}
.fr21-hero .fr21-logo{width:min(360px,100%);height:auto;padding:8px 12px;background:white;border-radius:9px;display:block;margin-bottom:17px;}
.fr21-cardhead{font-size:.74rem;letter-spacing:.07em;color:#087BA5;font-weight:700;text-transform:uppercase;margin-top:3px;}
.fr21-note{font-size:.78rem;line-height:1.5;opacity:.82;}
@media(max-width:700px){.block-container{padding-top:1.25rem}.fr21-hero{padding:21px 20px;min-height:250px;background-image:linear-gradient(90deg,rgba(5,45,48,.96),rgba(5,45,48,.67)),url('https://upload.wikimedia.org/wikipedia/commons/4/47/Meandering_river_aerial_photography.jpg')}.fr21-hero .fr21-logo{width:250px}}
</style>"""


def breadcrumb21(st,page):
    en=st.session_state.get('fr20_language')=='English'
    for group,_,items in NAV16:
        for target,label,_,_ in items:
            if target==page:
                group=EN20.get(group,group) if en else group;label=EN20.get(label,label) if en else label
                st.markdown(f'<div class="fr21-crumb">FLUVIORESTORE &nbsp; / &nbsp; {group} &nbsp; / &nbsp; {label} &nbsp; · &nbsp; V{VERSION}</div>',unsafe_allow_html=True);return


def welcome21(st,go_to):
    en=st.session_state.get('fr20_language')=='English'
    title='Understand, design and restore rivers.' if en else 'Comprendre, concevoir et restaurer les cours d’eau.'
    sub='Explore restoration scenarios with 1D hydraulics, sediment indicators, hydrology and mapping.' if en else 'Explorez vos scénarios de restauration à partir de la topographie, de l’hydraulique 1D, de l’hydrologie et de la mobilité sédimentaire.'
    label='River restoration · exploratory modelling' if en else 'Restauration fluviale · modélisation exploratoire'
    st.markdown(f'<section class="fr21-hero"><img class="fr21-logo" src="data:image/png;base64,{LOGO_WHITE21}" alt="FluvioRestore"><div class="fr21-label">{label}</div><h1>{title}</h1><p>{sub}</p></section>',unsafe_allow_html=True)
    st.caption('Photo illustrative (not a project result): Steve Hillebrand / USFWS, public domain.' if en else 'Photographie illustrative (pas un résultat de projet) : Steve Hillebrand / USFWS, domaine public. [Source](https://commons.wikimedia.org/wiki/File:Meandering_river_aerial_photography.jpg)')
    cols=st.columns(3)
    cols[0].button('New project' if en else 'Créer un projet',type='primary',icon=':material/add:',key='fr21new',width='stretch',on_click=go_to,args=('Assistant V16',))
    cols[1].button('Restoration editor' if en else 'Ouvrir l’atelier',icon=':material/edit:',key='fr21edit',width='stretch',on_click=go_to,args=('Éditeur de restauration',))
    cols[2].button('Getting started' if en else 'Guide & exemples',icon=':material/menu_book:',key='homeguide20',width='stretch',on_click=go_to,args=('Guide V20',))
    st.caption('Arthur ROCA · V'+VERSION+' · '+('Exploratory prototype; field validation required.' if en else 'Prototype exploratoire ; validation indépendante sur le terrain nécessaire.'))


def module_diagram21(kind):
    shapes={
    'topo':'<path d="M12 18 L52 18 L90 95 L222 95 L260 18 L308 18 L308 112 H12Z" fill="#DCC9A8"/><path d="M72 60 H240 L222 95 H90Z" fill="#81C6DA"/><path d="M12 18 H52 L90 95 H222 L260 18 H308" stroke="#8A7454" stroke-width="3" fill="none"/><path d="M90 95 V14 M222 95 V14" stroke="#66788A" stroke-dasharray="4 4"/>',
    'atelier':'<path d="M12 26 H64 L104 92 H215 L255 26 H308 V112 H12Z" fill="#DCC9A8"/><path d="M12 26 H64 L104 92 H215 L255 26 H308" stroke="#66788A" stroke-width="2.5" fill="none" stroke-dasharray="5 4"/><path d="M12 26 H42 L78 92 H242 L278 26 H308" stroke="#087BA5" stroke-width="4" fill="none"/>',
    'gis':'<path d="M26 -10 Q-8 43 114 42 T205 78 T278 130" stroke="#D8E9D1" stroke-width="66" fill="none"/><path d="M26 -10 Q-8 43 114 42 T205 78 T278 130" stroke="#087BA5" stroke-width="17" fill="none"/><path d="M28 11 L68 64 M128 12 L128 72 M175 73 L243 51 M237 96 L285 76" stroke="#B27C43" stroke-width="3"/>',
    'hydro':'<path d="M20 24 L50 40 L95 43 L135 62 L180 69 L222 84 L300 102 V114 H20Z" fill="#DCC9A8"/><path d="M20 13 Q140 26 300 69 L300 102 L222 84 L180 69 L135 62 L95 43 L50 40 L20 24Z" fill="#81C6DA"/><path d="M20 13 Q140 26 300 69" stroke="#087BA5" stroke-width="3" fill="none"/><path d="M20 6 Q140 13 300 56" stroke="#648D3D" stroke-dasharray="5 4" stroke-width="2" fill="none"/>',
    'sed':'<path d="M15 90 Q160 72 305 88 V114 H15Z" fill="#DCC9A8"/><path d="M15 18 H305 V85 Q160 70 15 85Z" fill="#D9EDF2"/><g fill="#9C8C70"><ellipse cx="60" cy="92" rx="15" ry="8"/><ellipse cx="112" cy="83" rx="11" ry="6"/><ellipse cx="190" cy="94" rx="19" ry="10"/><ellipse cx="255" cy="85" rx="13" ry="7"/></g><path d="M35 42 H124 L112 32 M124 42 L112 52 M165 42 H265 L253 32 M265 42 L253 52" stroke="#087BA5" stroke-width="3" fill="none"/>',
    'check':'<path d="M36 17 V100 H300 M42 94 L280 19" stroke="#66788A" stroke-width="2" fill="none" stroke-dasharray="4 4"/><g fill="#087BA5"><circle cx="77" cy="79" r="5"/><circle cx="119" cy="68" r="5"/><circle cx="163" cy="55" r="5"/><circle cx="204" cy="40" r="5"/><circle cx="264" cy="24" r="5"/></g>'}
    return '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="116" viewBox="0 0 320 116"><rect width="320" height="116" rx="8" fill="#F2F7F5"/>'+shapes[kind]+'</svg>'


def project_dashboard21(st,p,go_to):
    en=st.session_state.get('fr20_language')=='English';a,b=p['avant'],p['apres'];Q=p['Q'];d50=p['d50'];tc=p['tc']
    st.subheader('Current project' if en else 'Votre projet en cours')
    st.write(p['nom'])
    cols=st.columns(3)
    cols[0].metric('Débit / Flow' if en else 'Débit étudié',f'{Q:g} m³/s');cols[1].metric('D50',f'{d50:g} mm');cols[2].metric('Shields',f'{tc:g}')
    df=None
    try:df=compare(a,b,Q,d50,tc)
    except ValueError as exc:st.warning('Comparaison non disponible : '+str(exc))
    st.subheader('Before / after' if en else 'Comparaison avant / après')
    for col,fig,scenario,profile in zip(st.columns(2),paired_profiles21(a,b,df),('Avant','Après'),(a,b)):
        with col:
            with st.container(border=True):
                st.markdown('**'+scenario+' restauration**');chart21(st,fig,width='stretch',key='fr21home'+scenario);st.caption(profile.source)
                if df is not None:
                    l,r=st.columns(2);l.metric('Vitesse moyenne',f'{df.loc["Vitesse moyenne (m/s)",scenario]:.2f} m/s');r.metric('Section active',f'{df.loc["Section active (m²)",scenario]:.2f} m²')
    st.caption('Échelles communes en x et en hauteur relative au minimum de chaque profil. Cela ne compare pas des cotes absolues. L’eau affichée correspond à la hauteur normale locale si résolue ; pas à une crue simulée.')
    with st.expander('Diagnostic PDF et limites du projet'):
        if df is not None:
            if st.button('Préparer le diagnostic PDF',key='dashprepare16',type='primary',icon=':material/download:'):
                with st.spinner('Préparation du rapport…'):st.session_state['dashpdf16']=(scientific_signature(p),report_pdf(p,df))
            saved_pdf=st.session_state.get('dashpdf16')
            if saved_pdf and saved_pdf[0]==scientific_signature(p):st.download_button('Télécharger le diagnostic PDF',saved_pdf[1],'diagnostic_fluviorestore.pdf','application/pdf',key='dashboardpdf61',on_click='ignore')
        st.write(LIMITS);st.write(GVF_LIMITS)
    st.subheader('Project workspace' if en else 'Les outils de votre étude')
    cards=[('01 · Projet','Topographie','Importer ou modifier les profils en travers.','topo','Projet et topographie'),('02 · Restauration','Atelier de restauration','Comparer les interventions sur le profil transversal.','atelier','Éditeur de restauration'),('03 · Territoire','Cartographie SIG','Positionner les sections et géoréférencer le tronçon.','gis','Cartographie V15'),('04 · Modélisation','Hydraulique avancée','Calculer les lignes d’eau permanentes en régime fluvial.','hydro','Hydraulique V17'),('05 · Fonctionnement','Transport sédimentaire','Étudier la mobilité et la capacité potentielle de transport.','sed','Sédiments V18'),('06 · Vérification','Validation scientifique','Comparer les résultats à des références indépendantes.','check','Validation V19')]
    for i in range(0,len(cards),3):
        for col,(step,title,desc,kind,target) in zip(st.columns(3),cards[i:i+3]):
            with col:
                with st.container(border=True):
                    st.image(module_diagram21(kind),use_container_width=True)
                    st.markdown(f'<div class="fr21-cardhead">{step}</div>',unsafe_allow_html=True)
                    st.markdown('**'+title+'**');st.caption(desc)
                    st.button('Ouvrir le module',key='fr21card'+kind,icon=':material/arrow_forward:',width='stretch',on_click=go_to,args=(target,))
    st.caption('Les dessins des cartes sont des schémas de principe, non des résultats de calcul. Les modules scientifiques détaillés sont en français.')


def guide20(st,go_to):
    en=st.session_state.get('fr20_language')=='English'
    st.header('Getting started' if en else 'Guide de démarrage')
    st.caption('English guide and navigation; detailed tools, tables and exports are currently in French.' if en else 'FluvioRestore V29 — anciennement HydroRestore. Les fichiers JSON historiques restent compatibles.')
    if en:
        st.markdown("""**1. Create a project.** Choose a single cross-section or a multi-section reach. Generated profiles are synthetic. Replace them with surveys and bathymetry.

**2. Define restoration scenarios.** Use the restoration editor to adjust geometry. Confirm a common vertical datum and units (m, m³/s, mm).

**3. Configure the reach.** Enter section chainages increasing downstream; use GIS mapping if coordinates are available. Switch to Expert mode for advanced tools.

**4. Model.** Set upstream flow, roughness and downstream boundary conditions in Advanced hydraulics. Run sediment transport after hydraulics. Check warnings and excluded states.

**5. Validate and export.** Compare against independent measurements, review quality checks and save the complete JSON project. Recompute after reopening.""")
    else:
        st.markdown("""**1. Créer le projet.** Depuis Nouveau projet, ouvrir l’exemple sans SIG ou renseigner les dimensions / importer les profils. Le modèle estimé est identique avant et après. Les géométries générées sont fictives ; les remplacer par des levés incluant la bathymétrie.

**2. Concevoir la restauration.** Ouvrir Mouilles, radiers et bancs, prévisualiser puis appliquer l’intervention. Pour modifier une section en travers, utiliser Sections du tronçon. Confirmer les repères communs et les unités (m, m³/s, mm).

**3. Configurer le tronçon.** Renseigner les PK (distances en m) croissants vers l’aval. Le SIG est facultatif. Activer le mode Expert pour les modules avancés. Le réseau multichenal est géométrique uniquement.

**4. Calculer.** Dans Simulation et bilan, choisir le débit global Q et lancer le calcul. Pour une cote aval mesurée ou une courbe de tarage, utiliser Hydraulique avancée. Calculer ensuite le transport sédimentaire. Examiner les états exclus et les avertissements.

**5. Valider et exporter.** Comparer à des mesures indépendantes, vérifier le contrôle qualité et sauvegarder le projet JSON complet. Relancer les calculs après réouverture.""")
    st.button('New project' if en else 'Créer un nouveau projet',key='guidewizard20',on_click=go_to,args=('Assistant V16',))
    st.subheader('Downloadable examples' if en else 'Projets d’exemple téléchargeables')
    for kind,name_fr,name_en in [('section','Section unique – avant/après','Single cross-section – before/after'),('troncon','Tronçon fictif de 400 m – V17 préconfigurée','Synthetic 400 m reach – V17 settings')]:
        p,state=example20(kind)
        st.download_button(name_en if en else name_fr,workspace_bytes(p,state),'fluviorestore_exemple_'+kind+'.json','application/json',key='example20'+kind,on_click='ignore')
    st.caption('Open these files from Reports & save. No real survey or measured data are included.' if en else 'Ouvrir ces fichiers dans Rapports & sauvegarde. Aucun levé réel ni mesure de terrain ne sont inclus.')
    st.button('Reports & save' if en else 'Rapports & sauvegarde',key='guideexport20',on_click=go_to,args=('Exports et sauvegarde',))
    st.subheader('Data and privacy' if en else 'Données et confidentialité')
    st.markdown('Files and computations are processed on the public Streamlit host; project state is kept in the session. Save your JSON locally before closing or restarting. Do not upload personal, confidential or sensitive site information. External map services and Hub’Eau may receive map or hydrological requests. Hosting may retain technical logs; no specific retention period is guaranteed here.' if en else 'Les fichiers et calculs sont traités sur l’hébergement public Streamlit ; les projets sont conservés dans la session. Téléchargez votre JSON avant de fermer ou redémarrer. Ne transmettez pas de données personnelles, confidentielles ou de sites sensibles. Les services de fonds cartographiques et Hub’Eau peuvent recevoir des requêtes. L’hébergeur peut conserver des journaux techniques ; aucune durée de conservation particulière n’est garantie ici.')
    st.caption('La photographie d’accueil est chargée depuis Wikimedia Commons ; le navigateur peut transmettre des informations techniques à ce service. Le fond de couleur reste disponible si la photo ne charge pas.')
    st.markdown('[Streamlit – Privacy policy](https://streamlit.io/privacy-policy) · [Hub’Eau](https://hubeau.eaufrance.fr/) · [IGN](https://www.ign.fr/)')
    st.subheader('Scientific limitations and feedback' if en else 'Limites scientifiques et retours')
    st.write('Steady 1D flow, potential sediment transport, no prediction of bed evolution or ecological response. Report a reproducible issue without confidential inputs.' if en else 'Écoulement 1D permanent, transport solide potentiel, sans prédiction d’évolution du fond ni de réponse biologique. Signaler les anomalies avec un exemple reproductible non confidentiel.')
    st.markdown('[GitHub – signaler une anomalie / report an issue](https://github.com/arthurroca66220-coder/HydroRestore/issues)')
    st.button('Scientific documentation' if en else 'Documentation scientifique',key='guidedoc20',on_click=go_to,args=('Documentation',))
    st.caption('FluvioRestore · Arthur ROCA. Conditions de réutilisation à préciser par l’auteur / reuse terms to be confirmed by the author.')

STEPS22=[('Assistant V16','Créer / ouvrir','Create / open','folder_open'),('Tronçon V11','État initial','Baseline','terrain'),('Restauration V22','Restauration','Restoration','edit'),('Évaluation V28','Simulation et bilan','Simulation','water'),('Hydraulique V17','Approfondir (facultatif)','Advanced hydraulics','fact_check'),('Exports et sauvegarde','Rapport','Report','description')]
REACH_PAGES22={'Tronçon V11','Cartographie V15','Lignes eau V12','Hydraulique V17','Hydromorphologie V13','Sédiments V18'}
CSS22="""<style>.fr22-step{font-size:.77rem;letter-spacing:.1em;color:#087BA5;font-weight:700;margin-bottom:.3rem}.fr22-section{color:#06464B;font-weight:750;font-size:1.15rem;margin:.5rem 0}.fr22-intro{border-left:4px solid #648D3D;padding:.6rem 1rem;margin:1rem 0;background:#f1f6f3;color:#234c4b;border-radius:0 10px 10px 0}</style>"""


def landing22(st,p,go_to):
    en=st.session_state.get('fr20_language')=='English'
    st.markdown(f'<section class="fr21-hero"><img class="fr21-logo" src="data:image/png;base64,{LOGO_WHITE21}" alt="FluvioRestore"><div class="fr21-label">'+('RIVER RESTORATION · PROJECT WORKSPACE' if en else 'RESTAURATION FLUVIALE · ESPACE DE PROJET')+'</div><h1>'+('Bring rivers back to life.' if en else 'Redonner vie aux cours d’eau.')+'</h1><p>'+('Design and compare restoration scenarios, from territory to scientific assessment.' if en else 'Construire et comparer des scénarios de restauration, du territoire au diagnostic scientifique.')+'</p></section>',unsafe_allow_html=True)
    st.caption('FluvioRestore V'+VERSION+' · build '+build_id31()[:12])
    st.caption('Photo illustrative · Steve Hillebrand / USFWS, domaine public. [Source](https://commons.wikimedia.org/wiki/File:Meandering_river_aerial_photography.jpg)')
    c=st.columns(3)
    c[0].button('New project' if en else 'Créer un projet',type='primary',width='stretch',key='new22',on_click=go_to,args=('Assistant V16',))
    c[1].button('Open saved project' if en else 'Ouvrir une sauvegarde',width='stretch',key='open22',on_click=go_to,args=('Exports et sauvegarde',))
    c[2].button('Getting started' if en else 'Mode d’emploi',width='stretch',key='map22',on_click=go_to,args=('Guide V20',))
    home_actions291(st,p,go_to)
    with st.expander('Premiers pas · comprendre le parcours'):
        st.markdown(fiche31('Accueil'));st.download_button('Télécharger la fiche de démarrage',fiche_html31('Accueil'),'premiers_pas.html','text/html',key='home31guide',on_click='ignore')
    with st.expander('Example / Exemple fictif de démonstration'):
        st.caption('Exemple synthétique de 400 m, cinq sections et axe fictif. Le chargement remplace le projet courant.')
        st.download_button('Sauvegarder le projet actuel',workspace_bytes(p,st.session_state),'fluviorestore_projet.json','application/json',key='home22save',on_click='ignore')
        confirm=st.checkbox('Je confirme le remplacement du projet actuel',key='home22confirm')
        def load_example():
            new,extra=territory22_example();reset_project16(st.session_state,new,extra);st.session_state.hr_page='Territoire V22'
        st.button('Charger l’exemple cartographique',disabled=not confirm,key='home22example',on_click=load_example)
    st.subheader('Current project' if en else 'Votre projet en cours');st.write(p['nom'])
    tr=st.session_state.get('troncon11');geo=st.session_state.get('gis15');cols=st.columns(3)
    cols[0].metric('Sections',len(tr['sections']) if tr else 'Non défini')
    cols[1].metric('Débit de scénario',f"{p['Q']:g} m³/s")
    cols[2].metric('Axe SIG','Défini' if geo and tr else 'Facultatif')
    st.caption('Les modules scientifiques détaillés sont en français. Les géométries générées sont fictives ; validation terrain nécessaire.')
    st.subheader('Project workflow' if en else 'Votre parcours de restauration')
    desc=[('gis','Créer un tronçon, importer des profils ou ouvrir une sauvegarde.'),('topo','Importer les levés et vérifier le référentiel.'),('atelier','Modifier les profils et créer des variantes.'),('hydro','Calculer les écoulements et les lignes d’eau.'),('check','Contrôler les résultats et leurs limites.'),('sed','Exporter et sauvegarder le projet.')]
    for j in (0,3):
        for col,i in zip(st.columns(3),range(j,j+3)):
            target,label,label_en,icon=STEPS22[i];kind,description=desc[i]
            with col:
                with st.container(border=True):
                    st.image(module_diagram21(kind),use_container_width=True)
                    st.markdown(f'<div class="fr22-step">ÉTAPE {i+1:02d}</div>',unsafe_allow_html=True)
                    st.markdown('**'+(label_en if en else label)+'**');st.caption(description)
                    st.button(label_en if en else label,key='step22'+str(i),width='stretch',on_click=go_to,args=(target,))
    st.caption('Les illustrations sont des schémas de principe. Le reméandrage est disponible dans Restauration ; l’évolution du terrain n’est pas encore simulée.')


def restore_page22(st,p,rev,go_to):
    st.header('03 · Restauration — sections du projet')
    st.caption('Pour débuter : choisissez Mouilles, radiers et bancs, puis prévisualisez et appliquez. Pour une correction manuelle, descendez au profil de section.')
    st.button('Créer des mouilles, radiers et bancs',key='morph25fromrest',type='primary',on_click=go_to,args=('Morphologie V25',))
    st.button('Étudier la reconnexion d’une annexe hydraulique',key='annex26fromrest',on_click=go_to,args=('Annexes V26',))
    st.button('Évaluer l’évolution potentielle du lit',key='sed27fromrest',on_click=go_to,args=('Bilan sédimentaire V27',))
    c24=st.columns(2);c24[0].button('Ouvrir l’atelier de reméandrage sur la carte',type='primary',key='r23fromrest',on_click=go_to,args=('Reméandrage V23',));c24[1].button('Visualiser le projet en 3D',key='v24fromrest',on_click=go_to,args=('Vue 3D V24',))
    state=st.session_state;tr=state.get('troncon11')
    if not tr:
        st.info('Pour une étude de section unique, utiliser l’atelier transversal. Pour un projet longitudinal, définir le tronçon depuis la carte.')
        st.button('Atelier transversal',key='rest22local',on_click=go_to,args=('Éditeur de restauration',),type='primary')
        st.button('Créer un tronçon ou ouvrir un exemple',key='rest22map',on_click=go_to,args=('Assistant V16',))
        return
    sections=validate_troncon(tr['sections']); names=[i['section'] for i in sections]
    selected=st.selectbox('Section à restaurer',names,key='restsection22'+str(rev));item=next(i for i in sections if i['section']==selected)
    st.caption('PK '+str(round(item['pk_m'],2))+' m · '+tr['source']+' · Les modifications ci-dessous portent directement sur le tronçon, pas sur le profil local.')
    aligned=bool(tr.get('aligned') and str(tr.get('reference','')).strip())
    for col,fig,label in zip(st.columns(2),paired_profiles21(item['avant'],item['apres'],relative=not aligned),['Avant','Après']):
        with col:st.markdown('**'+label+' restauration**');chart21(st,fig,width='stretch',key='rest22plot'+label)
    st.caption('Comparaison géométrique sans eau. '+('Repère vertical commun déclaré.' if aligned else 'Hauteurs relatives au fond de chaque profil.'))
    st.button('Calculer avant / après le tronçon',key='assess28fromrest',type='primary',on_click=go_to,args=('Évaluation V28',))
    st.subheader('Modifier la géométrie après restauration')
    direct_troncon_profile(st,item,'apres',rev)
    st.info('Pour les interventions paramétriques existantes (banquettes, reprofilage, élargissement), utiliser le transfert explicite depuis Tronçon fluvial. Le tracé en plan est modifiable dans Reméandrage cartographique.')
    c=st.columns(3);c[0].button('Carte du projet',key='rest22mapreturn',on_click=go_to,args=('Territoire V22',),width='stretch');c[1].button('Tronçon et transfert atelier',key='rest22transfer',on_click=go_to,args=('Tronçon V11',),width='stretch');c[2].button('Simulation hydraulique',key='rest22sim',on_click=go_to,args=('Hydraulique V17',),width='stretch')


def territory_page22(st,p,rev,go_to):
    state=st.session_state; tr=state.get('troncon11'); sections=validate_troncon(tr['sections']) if tr else None; rawgeo=state.get('gis15');geo=None
    st.header('01 · Territoire — carte du projet')
    st.button('Ouvrir l’atelier réseau multichenal',key='territory29',type='primary',on_click=go_to,args=('Réseau V29',))
    st.caption('Un axe amont → aval, des profils en travers et un chaînage commun. La carte et le modèle restent liés par les identifiants de section.')
    if rawgeo and sections:
        try:geo=gis_validate(rawgeo,sections)
        except (ValueError,TypeError,KeyError) as e:st.warning('Géoréférencement à reprendre : '+str(e))
    if geo:
        tab=territory22_status(geo,sections);length,_,sinu=gis_metrics(geo['axis']);cols=st.columns(4)
        cols[0].metric('Longueur axe',f'{length:.1f} m');cols[1].metric('Sinuosité',f'{sinu:.3f}' if sinu is not None else '—');cols[2].metric('Sections',len(sections));cols[3].metric('Longueur modèle',f"{sections[-1]['pk_m']-sections[0]['pk_m']:.1f} m")
        if abs(length-(sections[-1]['pk_m']-sections[0]['pk_m']))>0.01:
            st.warning(f'Axe SIG : {length:.1f} m · modèle : {sections[-1]["pk_m"]-sections[0]["pk_m"]:.1f} m. Le calcul monoaxe utilise les PK du modèle tant que vous ne choisissez pas leur transfert. Le reméandrage et la 3D SIG utilisent les chaînages propres aux axes.')
        if geo['fictif']:st.warning('Axe fictif / hypothétique : ne représente pas un levé réel.')
        st.caption('Origine déclarée : '+geo['source']+' · Positions proposées à contrôler avec les levés.')
        left,right=st.columns([3,2]);
        with left:
            style=st.selectbox('Fond de carte',['OpenStreetMap','Orthophotos IGN','Sans fond'],index=2 if geo['fictif'] else 0,key='mapstyle22'+str(rev))
        with right:
            selected=st.selectbox('Section à examiner',[i['section'] for i in sections],key='selected22'+str(rev))
        fig=territory22_map(geo,sections,selected,style)
        scenario=design23_current(state)
        if scenario:
            fig.add_trace(go.Scattermap(lon=[x[0] for x in scenario['axis']],lat=[x[1] for x in scenario['axis']],mode='lines',line=dict(color='#648D3D',width=5),name='Tracé restauré (hypothétique)'))
        chart21(st,fig,width='stretch',key='map22main'+str(rev),config={'scrollZoom':True})
        st.caption('Zoom, déplacement et survol interactifs. Choisir la section dans le menu au-dessus ; le dessin du nouvel axe est disponible dans le formulaire ci-dessous et dans Reméandrage.')
        row=tab.loc[tab.section==selected].iloc[0];item=next(i for i in sections if i['section']==selected)
        st.subheader('Profil sélectionné · '+selected);c=st.columns(3);c[0].metric('PK modèle',f'{row.pk_modele_m:.1f} m');c[1].metric('PK projeté',f'{row.pk_calc_m:.1f} m');c[2].metric('Écart à l’axe',f'{row.ecart_axe_m:.2f} m')
        aligned=bool(tr.get('aligned') and str(tr.get('reference','')).strip());figs=paired_profiles21(item['avant'],item['apres'],relative=not aligned)
        for col,fig,label in zip(st.columns(2),figs,['Avant','Après']):
            with col:st.markdown('**'+label+' restauration**');chart21(st,fig,width='stretch',key='section22'+label)
        st.caption('Géométries enregistrées du tronçon, sans calcul de ligne d’eau. '+('Cotes absolues dans le repère déclaré commun.' if aligned else 'Hauteurs relatives au fond de chaque profil : repère vertical non confirmé.'))
        # Avoid accidentally sending the independent local profile to the reach.
        with st.expander('Modifier directement les profils de cette section'):
            for which in ('avant','apres'):
                st.markdown('**'+which.capitalize()+' restauration**');direct_troncon_profile(st,item,which,rev)
        if (abs(tab.ecart_pk_m)>1.).any() or (tab.ecart_axe_m>10.).any():st.warning('Écart détecté entre la carte et les PK du modèle (> 1 m), ou position à plus de 10 m de l’axe. Les calculs utilisent encore les PK enregistrés.')
        with st.expander('Positions, orientations et chaînages'):
            st.dataframe(tab[['section','pk_modele_m','pk_calc_m','ecart_pk_m','ecart_axe_m']].round(3),hide_index=True,width='stretch')
            edited=st.data_editor(pd.DataFrame(geo['positions'])[GIS_COLUMNS],hide_index=True,disabled=['section'],key='pos22'+str(rev))
            if st.button('Enregistrer les positions',key='savepos22'):
                try:state.gis15=gis_validate(dict(geo,positions=edited.to_dict('records')),sections);state.rev6+=1;st.rerun()
                except (ValueError,TypeError,KeyError) as e:st.error(str(e))
            tol=st.number_input('Tolérance de projection (m)',0.,1000.,10.,key='tol22')
            confirm=st.checkbox('Je confirme le remplacement des PK du modèle par les PK projetés (origine à zéro sur l’axe)',key='confirmPK22'+str(rev))
            if st.button('Appliquer les PK au tronçon',key='applyPK22',disabled=not confirm):
                try:
                    if commit_troncon_edit(state,gis_apply_pk(geo,sections,tol)):st.rerun()
                    else:st.info('PK déjà identiques.')
                except (ValueError,TypeError,KeyError) as e:st.error(str(e))
            st.caption('Les profils, altitudes et pentes ne sont pas recalculés. Reconfirmer les repères et relancer les simulations après changement des PK.')
        st.download_button('Exporter la carte GeoJSON',gis_geojson(geo,sections),'fluviorestore_territoire.geojson','application/geo+json',key='geo22export',on_click='ignore')
        st.button('Stations, import positions CSV et résultats SIG',key='advancedGIS22',on_click=go_to,args=('Cartographie V15',))
    else:
        st.info('Aucun axe enregistré. Dessinez le cours d’eau sur la carte ci-dessous ou importez son tracé. Aucun tronçon synthétique n’est créé sans confirmation.')
    with st.expander('Définir / remplacer l’axe du cours d’eau',expanded=geo is None):
        draft=state.get('axisdraft31',{})
        if draft.get('rev')!=rev:draft={}
        modes=['Dessin sur la carte','Fichier SIG','Coordonnées WGS84']
        mode=st.radio('Source',modes,index=modes.index(draft.get('mode','Dessin sur la carte')),horizontal=True,key='axisMode22');candidate=None
        if draft:
            def discard_draft():
                state.pop('axisdraft31',None);state.pop('axisbase31'+str(rev),None);state['axisepoch31']=int(state.get('axisepoch31',0))+1
                for widget in ('axisEdit22'+str(rev),'axisFile22'+str(rev),'source22'+str(rev),'fiction22'+str(rev)):state.pop(widget,None)
            st.button('Abandonner le brouillon (sans modifier l’axe validé)',key='axis31discard',on_click=discard_draft)
        if mode=='Dessin sur la carte':
            st.caption('Zoomer sur le cours d’eau, choisir la polyligne puis cliquer les sommets de l’axe, de l’amont vers l’aval. Terminer sur le dernier sommet. Une seule polyligne.')
            style23=st.selectbox('Fond du dessin initial',['OpenStreetMap','Orthophotos IGN','Sans fond'],key='axisstyle23')
            candidate=draw_map23(st,geo['axis'] if geo else None,style=style23,key='axisdraw23'+str(rev)+style23+str(state.get('axisepoch31',0)))
            if candidate is None and draft.get('mode')==mode and draft.get('axis') is not None:
                candidate=draft['axis'];st.caption('Dernier dessin valide conservé en brouillon. Enregistrer pour l’associer au projet.')
        elif mode=='Fichier SIG':
            file=guarded_upload16(st,'Axe GeoJSON, KML ou CSV',type=['geojson','json','kml','csv'],key='axisFile22'+str(rev));crs=st.selectbox('Référentiel du CSV',['EPSG:4326','EPSG:2154'],index=int(draft.get('crs')=='EPSG:2154'),key='crs22')
            if file:
                try:candidate=gis_import_axis(file.getvalue(),file.name.lower().rsplit('.',1)[-1],crs)
                except Exception as e:st.error('Import refusé : '+str(e))
            elif draft.get('mode')==mode and draft.get('crs')==crs and draft.get('axis') is not None:
                candidate=draft['axis'];st.caption('Brouillon de fichier importé conservé dans cette session.')
        else:
            basekey='axisbase31'+str(rev)
            if basekey not in state:state[basekey]=pd.DataFrame(draft['axis'] if draft.get('mode')==mode and draft.get('axis') else geo['axis'] if geo else [[None,None],[None,None]],columns=['lon','lat'],dtype=float)
            frame=st.data_editor(state[basekey],num_rows='dynamic',hide_index=True,key='axisEdit22'+str(rev));candidate=frame[['lon','lat']].to_numpy().tolist()
        st.caption('Coordonnées longitude, latitude en degrés ; du point amont au point aval. CSV Lambert-93 : X,Y en mètres. L’axe n’inclut pas la bathymétrie.')
        source=st.text_input('Origine / date de l’axe',value=draft.get('source',geo['source'] if geo else ''),max_chars=200,key='source22'+str(rev));fictif=st.checkbox('Axe fictif ou hypothétique',value=draft.get('fictif',geo['fictif'] if geo else True),key='fiction22'+str(rev))
        if candidate is not None:
            try:
                checked=axis23_checked(candidate);state['axisdraft31']={'rev':rev,'mode':mode,'axis':checked,'source':source,'fictif':fictif,'crs':crs if mode=='Fichier SIG' else None}
                if sections:
                    axis_length=gis_metrics(checked)[0];model_length=sections[-1]['pk_m']-sections[0]['pk_m']
                    st.caption(f'Axe proposé : {axis_length:.1f} m · PK du modèle : {model_length:.1f} m. Enregistrer associe les positions sans modifier les PK.')
            except (ValueError,TypeError,KeyError):pass
        count=5;z=100.;slope=.001
        if sections is None:
            st.warning('Aucun tronçon : les sections seront générées à partir des profils locaux actuels. Ces géométries dérivées doivent être remplacées par des levés réels.')
            c=st.columns(3);count=c[0].number_input('Sections à générer',2,30,5,key='count22');z=c[1].number_input('Cote de fond amont (m)',value=100.,key='z22');slope=c[2].number_input('Pente (m/m)',.00001,.1,.001,format='%.5f',key='slope22')
        ok=st.checkbox('Je confirme la génération de sections fictives et de leurs positions' if sections is None else 'Je confirme la proposition de nouvelles positions pour les sections existantes',key='confirmAxis22'+str(rev))
        if st.button('Enregistrer l’axe',type='primary',disabled=not ok or candidate is None,key='saveaxis22'):
            try:
                if not source.strip():raise ValueError('Indiquer l’origine de l’axe.')
                seq,newgeo,generated=territory22_setup(axis23_checked(candidate),sections,p['avant'],p['apres'],count,z,slope,source,fictif)
                if generated:state.troncon11=dict(sections=seq,source='Sections synthétiques générées depuis axe SIG',reference='',aligned=False)
                state.gis15=newgeo;state.pop('axisdraft31',None);state.pop('design23',None);state.pop('hyd23result',None);state.rev6+=1;st.rerun()
            except (ValueError,TypeError,KeyError) as e:st.error(str(e))
    if sections is None:
        with st.expander('Importer directement les profils d’un tronçon CSV'):
            st.download_button('Modèle CSV des sections (fictif)',troncon_frame(demo_troncon()).to_csv(index=False),'modele_troncon.csv','text/csv',key='csvmodel22',on_click='ignore')
            st.caption('Un fichier contenant toutes les sections avant/après, avec x, z, PK, rugosités et pentes. Les profils locaux ne seront pas remplacés.')
            file_tr=guarded_upload16(st,'CSV des sections',type='csv',key='trimport22'+str(rev))
            if st.button('Importer les sections',disabled=file_tr is None,key='loadtr22'):
                try:
                    seq=read_troncon_csv(file_tr.getvalue());state.troncon11=dict(sections=seq,source=('Import non vérifié · '+file_tr.name)[:200],reference='',aligned=False);state.pop('gis15',None);state.rev6+=1;st.rerun()
                except (ValueError,TypeError,KeyError) as e:st.error('Import refusé : '+str(e))
    c24=st.columns(2);c24[0].button('Concevoir un tracé restauré',key='r23frommap',type='primary',on_click=go_to,args=('Reméandrage V23',));c24[1].button('Vue 3D avant / après',key='v24fromterr',on_click=go_to,args=('Vue 3D V24',))
    st.subheader('Poursuivre le projet')
    c=st.columns(3);c[0].button('État initial et levés',key='next22state',on_click=go_to,args=('Tronçon V11',),width='stretch');c[1].button('Restauration des sections',key='next22restore',on_click=go_to,args=('Restauration V22',),width='stretch');c[2].button('Simulation hydraulique',key='next22sim',on_click=go_to,args=('Hydraulique V17',),width='stretch')
    st.caption('L’atelier transversal utilise le profil local indépendant. Pour modifier la section sélectionnée du tronçon, utiliser le formulaire sous ses deux profils. Les calculs avancés utilisent les sections et PK enregistrés.')


# V23 : correction de l'en-tête et atelier de dessin cartographique
CSS23='''<style>
[data-testid="stHeader"]{background:transparent!important;box-shadow:none!important;border:0!important;height:2.5rem!important;pointer-events:none;}
[data-testid="stToolbar"]{display:none!important;}
[data-testid="stSidebarCollapsedControl"],[data-testid="stSidebarCollapseButton"],[data-testid="collapsedControl"]{pointer-events:auto!important;}
.block-container{padding-top:2.8rem!important;}
@media(max-width:700px){.block-container{padding-top:3rem!important;}}
</style>'''


def draw_map23(st,base=None,after=None,style='OpenStreetMap',key='draw23'):
    try:
        from streamlit_folium import st_folium
    except ImportError:
        st.error('Installer les dépendances V23 (requirements.txt). La saisie de coordonnées reste disponible.');return None
    try:
        m=map23_leaflet(base,after,style)
        result=st_folium(m,height=580,use_container_width=True,returned_objects=['all_drawings'],key=key)
        drawings=(result or {}).get('all_drawings')
        if drawings:
            return drawing23_axis(drawings)
    except (ValueError,TypeError,KeyError) as e:st.warning(str(e))
    return None


def remap_page23(st,p,rev,go_to):
    state=st.session_state;tr=state.get('troncon11');geo=state.get('gis15')
    st.header('Reméandrage · atelier cartographique')
    st.caption('Dessiner un tracé restauré distinct de l’axe initial, puis comparer les longueurs et les pentes. Aucun déplacement de levé n’est appliqué automatiquement.')
    if not tr or not geo:
        st.info('Définir d’abord l’axe initial et les sections dans Territoire.');st.button('Ouvrir Territoire',on_click=go_to,args=('Territoire V22',),key='r23terr');return
    try:geo=gis_validate(geo,tr['sections']);base=axis23_checked(geo['axis'])
    except (ValueError,TypeError,KeyError) as e:st.error(str(e));return
    saved=design23_current(state)
    if state.get('design23') and not saved:st.warning('Le scénario enregistré n’est plus compatible avec l’axe initial. Redessiner le tracé.')
    if geo.get('fictif'):st.warning('Axe initial fictif : étude de démonstration uniquement.')
    st.markdown('**Bleu : axe initial · Vert : tracé restauré enregistré · Orange : nouveau dessin**')
    c=st.columns([2,1]);method=c[0].radio('Mode de conception',['Dessin sur la carte','Méandres paramétriques','Coordonnées'],horizontal=True,key='r23method');style=c[1].selectbox('Fond de carte',['OpenStreetMap','Orthophotos IGN','Sans fond'],index=2 if geo['fictif'] else 0,key='r23style')
    candidate=None
    if method=='Dessin sur la carte':
        st.caption('Sélectionner l’icône polyligne (barre à gauche), cliquer de l’amont vers l’aval et terminer en cliquant sur le dernier sommet. Le crayon permet de déplacer les sommets du nouveau dessin ; la corbeille permet de recommencer. Une seule ligne à la fois.')
        candidate=draw_map23(st,base,saved['axis'] if saved else None,style,key='r23draw'+str(rev)+style+str(state.get('r23epoch',0)))
    elif method=='Méandres paramétriques':
        c=st.columns(2);amp=c[0].number_input('Amplitude latérale (m)',0.,500.,30.,step=5.,key='r23amp');waves=c[1].number_input('Nombre d’oscillations',1,12,2,key='r23waves')
        st.caption('Forme sinusoïdale théorique autour de la corde amont-aval ; aucune adaptation automatique au terrain ni aux contraintes foncières.')
        try:candidate=design23_generate(base,amp,waves)
        except ValueError as e:st.error(str(e))
    else:
        d=st.data_editor(pd.DataFrame(saved['axis'] if saved else base,columns=['lon','lat']),num_rows='dynamic',hide_index=True,key='r23coords'+str(rev)+str(state.get('r23epoch',0)))
        candidate=d[['lon','lat']].to_numpy().tolist()
    name=st.text_input('Nom du scénario',value=saved['name'] if saved else 'Reméandrage',max_chars=100,key='r23name'+str(state.get('r23epoch',0)))
    tolerance=st.number_input('Tolérance de raccordement des extrémités (m)',0.,100.,10.,key='r23tol')
    st.caption('Les extrémités dessinées dans cette tolérance sont raccordées exactement aux deux extrémités initiales, dans le sens amont → aval.')
    preview=None
    if candidate is not None:
        try:
            preview=dict(base=base,axis=design23_axis(base,candidate,tolerance),name=name.strip() or 'Reméandrage')
            l0,_,s0=gis_metrics(base);l1,_,s1=gis_metrics(preview['axis']);cols=st.columns(3);cols[0].metric('Longueur initiale',f'{l0:.1f} m');cols[1].metric('Longueur proposée',f'{l1:.1f} m',f'{(l1/l0-1)*100:+.1f} %');cols[2].metric('Sinuosité proposée',f'{s1:.3f}' if s1 is not None else '—')
            if method!='Dessin sur la carte':
                fig=gis_map(geo,tr['sections'],style)
                fig.add_trace(go.Scattermap(lon=[x[0] for x in preview['axis']],lat=[x[1] for x in preview['axis']],mode='lines',line=dict(color='#648D3D',width=5),name='Tracé proposé'))
                fig.update_layout(height=490);chart21(st,fig,width='stretch',key='r23preview')
        except (ValueError,TypeError,KeyError) as e:st.warning('Tracé proposé : '+str(e))
    if st.button('Enregistrer le tracé restauré',disabled=preview is None,type='primary',key='r23save'):
        state['design23']=preview;state.pop('hyd23result',None);state['r23epoch']=state.get('r23epoch',0)+1;st.rerun()
    if saved:
        st.divider();st.subheader('Comparaison enregistrée · '+saved['name'])
        if st.button('Supprimer le scénario de tracé',key='r23del'):
            state.pop('design23',None);state.pop('hyd23result',None);state['r23epoch']=state.get('r23epoch',0)+1;st.rerun()
        st.download_button('Exporter les deux axes (GeoJSON)',design23_geojson(geo,saved),'fluviorestore_traces.geojson','application/geo+json',key='r23export',on_click='ignore')
        try:m=design23_metrics(geo,saved,tr['sections'])
        except (ValueError,TypeError,KeyError) as e:st.warning('Comparaison par section indisponible : '+str(e));return
        c=st.columns(3);c[0].metric('Longueur initiale',f"{m['length0']:.1f} m");c[1].metric('Longueur restaurée',f"{m['length1']:.1f} m",f"{m['length1']-m['length0']:+.1f} m");c[2].metric('Sinuosité restaurée',f"{m['sinu1']:.3f}" if m['sinu1'] is not None else '—')
        if not tr.get('aligned') or not str(tr.get('reference','')).strip():st.warning('Référentiel non confirmé : les cotes et pentes sont masquées et la simulation est bloquée.')
        st.caption('Hypothèse de conception : les profils sont reportés à la même fraction de la longueur du nouvel axe. Leurs cotes restent celles du projet ; les pentes affichées sont les différences de cote du fond entre sections divisées par les distances propres à chaque axe. Ce ne sont pas des levés du nouveau chenal.')
        aligned=bool(tr.get('aligned') and str(tr.get('reference','')).strip())
        if aligned:
            zfig=go.Figure()
            for pkcol,zcol,label,color in [('PK initial (m)','Fond initial (m)','Fond initial','#087BA5'),('PK projeté (m)','Fond projeté (m)','Fond projeté','#648D3D')]:
                zfig.add_trace(go.Scatter(x=m['table'][pkcol],y=m['table'][zcol],mode='lines+markers',name=label,line=dict(color=color)))
            zfig.update_layout(xaxis_title='Chaînage propre à chaque axe (m)',yaxis_title='Cote du fond (m)',height=340);chart21(st,zfig,width='stretch',key='r23bed')
        table=m['table'] if aligned else m['table'].iloc[:,:3]
        st.dataframe(table,hide_index=True,width='stretch');st.download_button('Chaînages et pentes CSV' if aligned else 'Chaînages CSV',table.to_csv(index=False),'fluviorestore_remeandrage.csv','text/csv',key='r23table',on_click='ignore')
        st.subheader('Simulation hydraulique exploratoire')
        st.caption('Calcul V17 en régime permanent fluvial avec deux chaînages distincts. Même débit amont et même cote aval absolue. Les paramètres de rugosité et apports V17 enregistrés et compatibles sont repris ; sinon les réglages standards sont utilisés. Les autres modules conservent leurs PK d’origine.')
        stage=st.number_input('Cote d’eau aval commune (m)',value=float(max(min(tr['sections'][-1][w].z) for w in ('avant','apres'))+2.),format='%.3f',key='r23stage'+str(rev))
        cfg=state.get('config17saved');cfg=cfg[1] if cfg and cfg[0]==reach_geometry_id(tr) else {}
        sig=hashlib.sha256(json.dumps([reach_geometry_id(tr),geo,saved,p['Q'],stage,cfg],sort_keys=True,allow_nan=False).encode()).hexdigest()
        if st.button('Calculer les deux lignes d’eau',key='r23hyd',type='primary',disabled=not aligned):
            try:
                with st.spinner('Calcul en cours…'):state['hyd23result']=(sig,design23_hydraulic(tr,m,p['Q'],stage,cfg))
            except (ValueError,TypeError,KeyError) as e:st.error(str(e))
        res=state.get('hyd23result')
        if res and res[0]==sig:
            df=res[1];st.metric('Sections-scénarios résolues',f"{df['État'].eq('OK').sum()}/{len(df)}")
            fig=go.Figure()
            for label,color in [('Avant','#087BA5'),('Après','#648D3D')]:
                sub=df[df['Scénario']==label];fig.add_trace(go.Scatter(x=sub['PK (m)'],y=sub['Cote eau (m)'],mode='lines+markers',name=label,line=dict(color=color),connectgaps=False))
            fig.update_layout(xaxis_title='Chaînage propre à chaque axe (m)',yaxis_title='Cote eau (m)',height=420);chart21(st,fig,width='stretch',key='r23hydplot');st.dataframe(df,hide_index=True,width='stretch');st.download_button('Résultats hydrauliques CSV',df.to_csv(index=False),'fluviorestore_remeandrage_hydraulique.csv','text/csv',key='r23hydcsv',on_click='ignore')
        elif res:st.info('Paramètres modifiés : relancer le calcul.')
        st.warning('Le tracé ne modifie pas le terrain, la bathymétrie, les ouvrages ou la mobilité latérale. Cette simulation ne constitue pas un dimensionnement de travaux. Les résultats V23 ne sont pas transférés aux autres modules ou au PDF.')
    c24=st.columns(2);c24[0].button('Retour aux profils du tronçon',key='r23rest',on_click=go_to,args=('Restauration V22',));c24[1].button('Visualiser en 3D',type='primary',key='v24frommap',on_click=go_to,args=('Vue 3D V24',))


def view24_page(st,p,rev,go_to):
    state=st.session_state;tr=state.get('troncon11');geo=state.get('gis15')
    st.header('Vue 3D · corridor fluvial avant / après')
    st.caption('Explorez le relief interpolé, les profils et les surfaces d’eau du projet. Les axes et les couleurs sont communs aux deux vues.')
    if not tr or not geo:
        st.info('Un axe SIG est nécessaire pour le corridor géoréférencé. Sans SIG, vous pouvez déjà visualiser les sections du tronçon ci-dessous.')
        st.button('Ouvrir Territoire',key='v24territory',on_click=go_to,args=('Territoire V22',))
        if tr:
            st.subheader('Vue 3D redressée, sans SIG')
            st.caption('Profils en travers du projet, axe longitudinal redressé. Aucun terrain ni surface d’eau interpolés dans cette vue.')
            if st.radio('Mode d’affichage',['Profils 2D','Profils 3D / WebGL'],horizontal=True,key='v32straight').startswith('Profils 2D'):
                chart21(st,profile_long31(tr,{'before':tr['sections'],'after':tr['sections']},None),width='stretch',key='fallbackstraight31')
            else:
                for col,w in zip(st.columns(2),('avant','apres')):
                    with col:
                        st.markdown('**'+('Avant restauration' if w=='avant' else 'Après restauration')+'**');chart21(st,troncon_3d(tr['sections'],w),width='stretch',key='straight291'+w)
        return
    design=design23_current(state)
    if state.get('design23') and design is None:st.warning('Le tracé restauré enregistré est incompatible avec l’axe actuel. Il ne sera pas utilisé.')
    try:geo,record,metrics=geometry24_inputs(tr,geo,design)
    except (ValueError,TypeError,KeyError) as e:
        st.warning(str(e));st.button('Vérifier le tronçon',key='v24fixtr',on_click=go_to,args=('Tronçon V11',));return
    if geo.get('fictif'):st.warning('Projet de démonstration fictif : aucune topographie réelle.')
    if design is None:st.info('Aucun reméandrage enregistré : la comparaison utilise le même axe pour les deux géométries.')
    cols=st.columns(3);cols[0].metric('Longueur initiale',f"{metrics['length0']:.1f} m");cols[1].metric('Longueur projetée',f"{metrics['length1']:.1f} m");cols[2].metric('Profils par scénario',len(tr['sections']))
    def terrain32():
        state['v24wet']=False;state['terrain32requested']=True
    with st.expander('Hypothèses et paramètres du maillage',expanded=not bool(state.get('mesh24result'))):
        wet=st.checkbox('Calculer et afficher la surface d’eau',value=True,key='v24wet')
        saved=state.get('config17saved');stale=bool(saved and saved[0]!=reach_geometry_id(tr))
        cfg=config17(tr['sections'],saved[1] if saved and not stale else {})
        if stale and wet:st.warning('Réglages hydrauliques à revalider. Le terrain seul reste disponible.')
        use_boundary=bool(wet)
        stage=None
        if wet:
            override=st.checkbox('Imposer une cote aval différente pour cette vue seulement',key='v31override24')
            if override:
                use_boundary=False
                guess=max(min(tr['sections'][-1][w].z) for w in ('avant','apres'))+2.
                if cfg['mode']=='cote':guess=cfg['stage']
                stage=st.number_input('Cote d’eau aval commune (m)',value=float(guess),format='%.3f',key='v24stage'+str(rev),help='Cote absolue dans le référentiel commun, à vérifier avant calcul.')
            else:st.info('Condition aval du projet : '+cfg['mode']+' · calcul distinct sur chaque géométrie.')
        resolution=st.slider('Pas longitudinaux de visualisation (environ)',20,240,80,step=20,key='v24resolution')
        st.caption('Débit amont : '+str(p['Q'])+' m³/s. Le maillage représente un corridor interpolé ; sa résolution ne raffine pas le modèle hydraulique.')
    if wet and stale:
        c=st.columns(2);c[0].button('Construire le terrain seul',key='v32terrain',on_click=terrain32);c[1].button('Revalider la condition aval',key='v32revalidate',on_click=go_to,args=('Hydraulique V17',))
    sig=mesh24_signature(tr,geo,design,p['Q'],stage,cfg,resolution,use_boundary)
    requested=state.pop('terrain32requested',False)
    compute=st.button('Construire les deux maillages',key='v24compute',type='primary',disabled=bool(wet and stale))
    if compute or requested:
        state.pop('mesh24result',None);state.pop('mesh24download',None)
        try:
            with st.spinner('Interpolation et contrôle du corridor…'):state['mesh24result']=(sig,build24(tr,geo,design,p['Q'],stage,cfg,resolution,use_boundary))
        except (ValueError,TypeError,KeyError,RuntimeError) as e:st.error(str(e));st.info('Si le corridor se replie, adoucir les virages dans Reméandrage ou vérifier la largeur des profils. Si l’hydraulique échoue, essayer le terrain seul.')
    result=state.get('mesh24result')
    if result and result[0]==sig:
        meshes,hyd=result[1];c=st.columns([2,1,1]);mode=c[0].radio('Vue',['Comparaison','Avant restauration','Après restauration'],horizontal=True,key='v24view');ex=c[1].slider('Exagération verticale ×',1,15,6,key='v24ex');sections=c[2].checkbox('Profils visibles',value=True,key='v24sections');water=c[2].checkbox('Eau visible',value=wet,key='v24showwater',disabled=not wet)
        display=st.radio('Mode d’affichage',['Profils et lignes d’eau (2D)','Maillage interactif (3D / WebGL)'],horizontal=True,key='v32display')
        fig=figures24(meshes,ex,sections,water and wet,mode)
        if display.startswith('Profils'):
            chart21(st,profile_long31(tr,metrics,hyd),width='stretch',key='fallback31')
            st.caption('Vue longitudinale dans les chaînages SIG propres à chaque scénario. Les exports restent disponibles, même sans WebGL.')
        else:
            chart21(st,fig,width='stretch',key='v24figure')
            st.caption('Rotation, zoom et survol des cotes. Les échelles sont identiques ; les caméras restent indépendantes. Exagération verticale : ×'+str(ex)+'.')
            st.info('Si le navigateur ne prend pas en charge WebGL, sélectionnez la vue 2D ci-dessus.')
        st.dataframe(pd.DataFrame([{'Scénario':label,'Longueur (m)':m['length'],'Emprise du corridor (m²)':m['area'],'Triangles terrain':len(m['faces']),'Triangles eau':len(m['waterfaces'])} for label,m in zip(('Avant','Après'),meshes)]),hide_index=True,width='stretch')
        if hyd is not None:
            with st.expander('Résultats hydrauliques utilisés'):st.dataframe(hyd,hide_index=True,width='stretch')
        with st.expander('Exporter la visualisation et le maillage'):
            export_sig=(sig,mode,ex,sections,water)
            if st.button('Préparer les fichiers 3D',key='v24prepareexport'):
                with st.spinner('Préparation des fichiers…'):
                    state['mesh24download']=(export_sig,fig.to_html(full_html=True,include_plotlyjs=True).encode(),mesh24_export(meshes,hyd,geo,design,p['Q'],stage,cfg,resolution,use_boundary))
            dl=state.get('mesh24download')
            if dl and dl[0]==export_sig:
                st.download_button('Vue 3D interactive autonome (HTML)',dl[1],'fluviorestore_vue_3d.html','text/html',key='v24html',on_click='ignore');st.download_button('Maillages et métadonnées (ZIP)',dl[2],'fluviorestore_maillages_3d.zip','application/zip',key='v24zip',on_click='ignore')
    elif result:st.info('Le projet ou les paramètres ont changé. Reconstruire les maillages.')
    st.warning(LIMITS24)
    st.button('Modifier la morphologie du lit',key='morph25from3d',on_click=go_to,args=('Morphologie V25',))
    st.button('Retour au reméandrage',key='v24return',on_click=go_to,args=('Reméandrage V23',))




def morph25_page(st,p,rev,go_to):
    state=st.session_state;tr=state.get('troncon11');geo=state.get('gis15');design=design23_current(state)
    st.header('Atelier morphologique · mouilles, radiers et bancs')
    st.caption('Concevez un aménagement, prévisualisez les profils et les volumes, puis appliquez-le au scénario restauré. L’état initial reste intact.')
    if not tr:
        st.info('Définir un tronçon dans Territoire avant de concevoir les aménagements.');st.button('Ouvrir Territoire',key='m25map',on_click=go_to,args=('Territoire V22',));return
    try:pk,label=morph25_chainage(tr,geo,design)
    except (ValueError,TypeError,KeyError) as e:st.warning(str(e));st.button('Vérifier le tronçon',key='m25fix',on_click=go_to,args=('Tronçon V11',));return
    if not tr.get('aligned') or not str(tr.get('reference','')).strip():
        st.warning('Confirmer les repères x et z communs avant toute intervention.');st.button('Confirmer dans Tronçon fluvial',key='m25align',on_click=go_to,args=('Tronçon V11',));return
    if state.get('design23') and design is None:st.warning('Tracé restauré incompatible : corriger dans Reméandrage avant de modifier le lit.');return
    span=float(pk[-1]-pk[0]);ss=validate_troncon(tr['sections']);suffix=str(rev)
    cols=st.columns(3);cols[0].metric('Sections disponibles',len(ss));cols[1].metric('Longueur de conception',f'{span:.1f} m');cols[2].metric('Espacement maximal',f'{max(np.diff(pk)):.1f} m')
    st.caption(label+' · Les interventions sont échantillonnées sur les profils existants, sans création automatique de profils intermédiaires.')
    kind=st.radio('Intervention',['Mouille','Radier','Banc alluvial'],horizontal=True,key='m25kind')
    desc={'Mouille':'Creusement local du lit mineur.','Radier':'Rehaussement local du lit mineur.','Banc alluvial':'Dépôt géométrique prescrit, excentré vers une rive.'}
    st.info(desc[kind]);c=st.columns(3)
    center=c[0].number_input('PK du centre (m)',min_value=float(pk[0]),max_value=float(pk[-1]),value=float((pk[0]+pk[-1])/2),format='%.3f',key='m25center'+suffix)
    length=c[1].number_input('Longueur de l’intervention (m)',min_value=min(.01,span*.1),max_value=span,value=span*.8,format='%.3f',key='m25length'+suffix)
    height=c[2].number_input('Amplitude verticale (m)',min_value=.01,max_value=10.,value=.3,step=.05,key='m25height'+suffix)
    c=st.columns(2);kindkey=kind.replace(' ','')
    lateral=c[0].slider('Position transversale (% du lit mineur, gauche → droite)',5,95,25 if kind=='Banc alluvial' else 50,step=5,key='m25lateral'+kindkey)
    width=c[1].slider('Largeur (% du lit mineur)',5,100,40 if kind=='Banc alluvial' else 80,step=5,key='m25width'+kindkey)
    with st.expander('Emprise de l’intervention sur les sections',expanded=True):
        fig=go.Figure(go.Scatter(x=pk,y=[0]*len(pk),mode='markers+text',text=[s['section'] for s in ss],textposition='top center',marker=dict(size=10,color='#087BA5')))
        fig.add_vrect(x0=center-length/2,x1=center+length/2,fillcolor='#648D3D',opacity=.22,line_width=0)
        fig.update_layout(height=145,margin=dict(l=20,r=20,t=15,b=35),xaxis_title='PK (m)',yaxis=dict(visible=False,range=[-1,1]),showlegend=False)
        chart21(st,fig,width='stretch',key='m25extent31')
        if center-length/2<pk[0] or center+length/2>pk[-1]:st.warning('Emprise hors tronçon : réduire la longueur ou déplacer le centre.')
    params=dict(kind=kind,center=center,length=length,height=height,lateral=lateral/100,width=width/100)
    try:
        params=morph25_params(**params);sig=morph25_signature(tr,geo,design,params)
    except ValueError as e:st.warning(str(e));sig=None
    if st.button('Prévisualiser l’intervention',type='primary',disabled=sig is None,key='m25previewbutton'):
        state.pop('morph25preview',None)
        try:state['morph25preview']=(sig,morph25_preview(tr,params,geo,design))
        except (ValueError,TypeError,KeyError) as e:st.error(str(e))
    saved=state.get('morph25preview')
    if saved and saved[0]==sig and sig is not None:
        result=saved[1];c=st.columns(3);c[0].metric('Déblai estimé',f"{result['cut']:.3g} m³");c[1].metric('Remblai estimé',f"{result['fill']:.3g} m³");c[2].metric('Sections touchées',result['affected'])
        if result['affected']<3:st.warning('Moins de trois sections intérieures échantillonnent cet aménagement : les formes et volumes sont particulièrement approximatifs. Ajouter des profils pour affiner.')
        st.caption('Arrondi d’affichage à trois chiffres significatifs, non une estimation de l’incertitude. Les valeurs numériques complètes restent dans les CSV.')
        chart21(st,morph25_fig(tr,result),width='stretch',key='m25longfig')
        affected=result['table'].loc[result['table']['Amplitude prescrite au centre (m)'].abs()>0,'Section'].tolist()
        selected=st.selectbox('Profil transversal à examiner',affected,key='m25profile'+sig[:12]);a=next(s['apres'] for s in ss if s['section']==selected);b=next(s['apres'] for s in result['sections'] if s['section']==selected)
        chart21(st,earthwork_fig(a,b),width='stretch',key='m25crossfig')
        with st.expander('Détail des aires et des volumes estimés'):
            st.dataframe(result['table'],hide_index=True,width='stretch');st.dataframe(result['intervals'],hide_index=True,width='stretch')
            st.download_button('Exporter les aires (CSV)',result['table'].to_csv(index=False),'morphologie_sections.csv','text/csv',key='m25csv',on_click='ignore');st.download_button('Exporter les volumes (CSV)',result['intervals'].to_csv(index=False),'morphologie_volumes.csv','text/csv',key='m25volcsv',on_click='ignore')
        if geo is not None and st.button('Prévisualiser le terrain 3D (sans eau)',key='m25preview3d'):
            try:
                with st.spinner('Construction du corridor…'):meshes,_=build24(dict(tr,sections=result['sections']),geo,design,resolution=60)
                chart21(st,figures24(meshes,6,True,False),width='stretch',key='m25meshpreview')
            except (ValueError,TypeError,KeyError) as e:st.error(str(e))
        st.caption('Les anciens résultats seront invalidés. Les paramètres standards compatibles sont conservés ; les réglages avancés incompatibles restent enregistrés et devront être revérifiés. L’annulation de la dernière intervention est conservée dans le JSON.')
        if st.button('Appliquer au scénario restauré',type='primary',key='m25apply'):
            try:morph25_commit(state,result);st.rerun()
            except ValueError as e:st.error(str(e))
    elif saved:st.caption('Paramètres modifiés : relancer la prévisualisation.')
    journal=state.get('morph25journal');undo=state.get('morph25undo')
    if journal and journal[0]==reach_geometry_id(tr):
        st.subheader('Interventions enregistrées');st.dataframe(pd.DataFrame(journal[1]),hide_index=True,width='stretch');st.download_button('Journal des interventions (CSV)',pd.DataFrame(journal[1]).to_csv(index=False),'morphologie_journal.csv','text/csv',key='m25journalcsv',on_click='ignore')
    if undo and undo[0]==reach_geometry_id(tr):
        if st.button('Annuler la dernière intervention',key='m25undo'):
            morph25_undo(state);st.rerun()
    st.warning(LIMITS25)
    st.button('Étudier la reconnexion des annexes',key='annex26frommorph',on_click=go_to,args=('Annexes V26',))
    c=st.columns(3);c[0].button('Voir la 3D du projet',key='m25goto3d',on_click=go_to,args=('Vue 3D V24',));c[1].button('Recalculer l’hydraulique',key='m25hyd',type='primary',on_click=go_to,args=('Évaluation V28',));c[2].button('Sauvegarder le projet',key='m25save',on_click=go_to,args=('Exports et sauvegarde',))


def annex26_page(st,p,rev,go_to):
    state=st.session_state;tr=state.get('troncon11');geo=state.get('gis15');design=design23_current(state)
    st.header('Reconnexion des annexes hydrauliques')
    st.caption('Définir les seuils de connexion d’une annexe latérale, puis comparer leur franchissement avant et après restauration.')
    if not tr:
        st.info('Définir un tronçon dans Territoire.');st.button('Ouvrir Territoire',key='a26terr',on_click=go_to,args=('Territoire V22',));return
    if not tr.get('aligned') or not str(tr.get('reference','')).strip():
        st.warning('Confirmer le référentiel vertical commun des profils et des seuils.');st.button('Vérifier le référentiel',key='a26align',on_click=go_to,args=('Tronçon V11',));return
    if state.get('design23') and not design:
        st.warning('Tracé restauré incompatible. Vérifier le reméandrage avant le calcul.');return
    ss=validate_troncon(tr['sections']);names=[x['section'] for x in ss];gid=reach_geometry_id(tr);saved=state.get('annex26saved');r={}
    if saved:
        try:
            r=annex26_config(tr,saved[1])
            if saved[0]!=gid:st.info('Seuils précédents préremplis. Vérifier leurs positions et cotes sur la nouvelle géométrie avant calcul.')
        except (ValueError,TypeError,KeyError):
            st.warning('Les anciens seuils ne correspondent plus aux sections. Les récupérer avant de les remplacer.')
            st.download_button('Récupérer les seuils précédents',json.dumps(saved[1],ensure_ascii=False,indent=2),'annexe_precedente.json','application/json',key='saved26old31',on_click='ignore')
    if 'fictif' in (str(tr.get('source','')).lower()) or (geo and geo.get('fictif')):st.warning('Projet de démonstration : les cotes proposées ne sont pas des données terrain.')
    st.info('Les cotes de connexion sont à renseigner dans le référentiel du projet : '+str(tr['reference'])+'. Les valeurs initiales proposées sont indicatives.')
    k=gid[:12];c=st.columns(2);name=c[0].text_input('Nom de l’annexe',r.get('name','Annexe latérale'),max_chars=100,key='a26name'+k);side=c[1].radio('Rive (en regardant vers l’aval)',['Gauche','Droite'],index=int(r.get('side')=='Droite'),horizontal=True,key='a26side'+k)
    c=st.columns(2);inlet=c[0].selectbox('Section d’entrée',names,index=names.index(r['inlet']) if r else min(1,len(names)-1),key='a26in'+k);choices=['']+names[names.index(inlet)+1:];outlet=c[1].selectbox('Section de sortie facultative',choices,index=choices.index(r.get('outlet','')) if r.get('outlet','') in choices else 0,format_func=lambda x:x or 'Annexe à une seule connexion',key='a26out'+k+inlet)
    st.markdown('**Seuils de connexion · cotes absolues (m)**')
    a=next(x for x in ss if x['section']==inlet);b=next((x for x in ss if x['section']==outlet),None)
    def bank(s):return float(np.interp(s.left if side=='Gauche' else s.right,s.x,s.z))
    c=st.columns(2);z0=c[0].number_input('Cote d’entrée avant (m)',value=float((r['crest0'] if r.get('inlet')==inlet and r.get('side')==side else bank(a['avant']))),format='%.3f',key='a26z0'+k+inlet+side);z1=c[1].number_input('Cote d’entrée après (m)',value=float((r['crest1'] if r.get('inlet')==inlet and r.get('side')==side else bank(a['apres']))),format='%.3f',key='a26z1'+k+inlet+side)
    e0=e1=0.
    if b is not None:
        c=st.columns(2);e0=c[0].number_input('Cote de sortie avant (m)',value=float((r['exit0'] if r.get('outlet')==outlet and r.get('side')==side else bank(b['avant']))),format='%.3f',key='a26e0'+k+outlet+side);e1=c[1].number_input('Cote de sortie après (m)',value=float((r['exit1'] if r.get('outlet')==outlet and r.get('side')==side else bank(b['apres']))),format='%.3f',key='a26e1'+k+outlet+side)
    with st.expander('Paramètres indicatifs de surverse libre'):
        c=st.columns(3);w0=c[0].number_input('Largeur entrée avant (m)',.01,500.,float(r.get('width0',2.)),key='a26w0'+k);w1=c[1].number_input('Largeur entrée après (m)',.01,500.,float(r.get('width1',3.)),key='a26w1'+k);coeff=c[2].number_input('Coefficient C (m^0,5/s)',.01,3.,float(r.get('coeff',1.5)),key='a26c'+k)
        st.caption('Q potentiel = C × largeur × charge^1,5. Hypothèse de surverse libre : le débit réel dépend notamment de la cote dans l’annexe.')
    try:record=annex26_config(tr,dict(name=name,side=side,inlet=inlet,outlet=outlet,crest0=z0,crest1=z1,exit0=e0,exit1=e1,width0=w0,width1=w1,coeff=coeff))
    except (ValueError,TypeError) as e:st.error(str(e));return
    fig=make_subplots(rows=1,cols=2,subplot_titles=('Avant restauration','Après restauration'))
    for i,(w,z,col) in enumerate([('avant',z0,'#087BA5'),('apres',z1,'#648D3D')],1):
        s=a[w];fig.add_trace(go.Scatter(x=s.x,y=s.z,mode='lines',line=dict(color=col),name='Profil '+w,showlegend=False),row=1,col=i);fig.add_hline(y=z,line_color='#c47d39',line_dash='dash',row=1,col=i);fig.update_xaxes(title_text='Distance transversale (m)',row=1,col=i);fig.update_yaxes(title_text='Cote (m)',matches='y' if i==2 else None,row=1,col=i)
    fig.update_layout(height=320);chart21(st,fig,width='stretch',key='a26profiles');st.caption('Section d’entrée : la ligne orange est la cote prescrite du seuil, pas une modification du terrain.')
    if geo is not None:
        with st.expander('Localisation cartographique des connexions',expanded=True):
            try:
                from streamlit_folium import st_folium
                st_folium(annex26_map(tr,geo,design,record),height=380,use_container_width=True,returned_objects=[],key='a26map'+hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()[:10]);st.caption('Les points sont les repères des sections associées, pas la localisation mesurée de l’ouvrage ou de l’annexe.');st.download_button('Exporter les repères (GeoJSON)',annex26_geojson(tr,geo,design,record),'annexe_reperes.geojson','application/geo+json',key='a26geojson',on_click='ignore')
            except (ValueError,KeyError,TypeError,ImportError) as e:st.warning(str(e))
    if st.button('Enregistrer les paramètres de l’annexe',key='a26save'):
        state['annex26saved']=(gid,record);state.pop('zip20',None);st.success('Paramètres enregistrés dans le projet JSON.')
    st.subheader('Simulation de plusieurs débits')
    savedcfg=state.get('config17saved')
    if savedcfg and savedcfg[0]!=gid:
        st.warning('Les réglages V17 sont liés à une ancienne géométrie. Vérifier puis enregistrer les nouveaux réglages avant la simulation.');st.button('Vérifier les réglages hydrauliques',key='a26stale',on_click=go_to,args=('Hydraulique V17',));return
    cfg=savedcfg[1] if savedcfg else {}
    st.caption(('Réglages V17 enregistrés : '+str(cfg.get('mode','normal'))) if cfg else 'Réglages standards V17 : condition aval normale, sans apports latéraux ni rugosités spécifiques.')
    st.button('Modifier les réglages hydrauliques V17',key='a26advanced',on_click=go_to,args=('Hydraulique V17',))
    st.caption('Chaînages propres à chaque axe restauré.' if design else 'Chaînage du tronçon commun aux deux scénarios.')
    c=st.columns(3);lo=c[0].number_input('Débit amont minimal (m³/s)',min_value=.001,value=max(.001,float(p['Q'])/4),format='%.3f',key='a26lo'+k);hi=c[1].number_input('Débit amont maximal (m³/s)',min_value=.001,value=max(.002,float(p['Q'])*2),format='%.3f',key='a26hi'+k);n=c[2].number_input('Nombre de débits simulés',2,20,7,key='a26n'+k)
    if hi<=lo:st.warning('Le débit maximal doit dépasser le débit minimal.');return
    qs=np.linspace(lo,hi,n).tolist();raw=state.get('rawhyd10')
    if raw:st.caption('Chronique du projet : '+str(raw[1])+' · '+str(raw[2])+' à '+str(raw[3])+'. Confirmer que ces débits correspondent à l’amont du tronçon.')
    else:st.info('Aucune chronique hydrologique enregistrée. Importer une chronique dans Hydrologie pour estimer les fréquences de connexion.')
    use_raw=st.checkbox('Utiliser la chronique du projet comme débit amont du tronçon',key='a26raw'+k,disabled=not raw)
    if not use_raw:raw=None
    sig=annex26_signature(tr,geo,design,record,qs,cfg,raw)
    if st.button('Calculer le franchissement des seuils',key='a26run',type='primary'):
        state.pop('annex26result',None);bar=st.progress(0.)
        try:
            cv=annex26_curve(tr,geo,design,record,qs,cfg,bar.progress);day,stats=annex26_daily(cv,record,raw[0],raw[2],raw[3]) if raw else (None,None);state['annex26result']=(sig,record,qs,cfg,bool(raw),cv,day,stats);state['annex26saved']=(gid,record);state.pop('zip20',None)
        except (ValueError,TypeError,KeyError,RuntimeError) as e:st.error(str(e))
        finally:bar.empty()
    result=state.get('annex26result')
    if result and result[0]==sig:
        cv,day,stats=result[5:];nvalid=int(cv['Charge entrée (m)'].notna().sum());st.metric('États hydrauliques exploitables',f'{nvalid}/{len(cv)}');chart21(st,annex26_fig(cv,record),width='stretch',key='a26curves');st.dataframe(cv,hide_index=True,width='stretch')
        if stats is not None:
            st.subheader('Fréquences sur la chronique journalière');st.dataframe(stats,hide_index=True,width='stretch');st.caption('Les jours hors plage simulée ou sans interpolation fiable sont exclus. Les séquences consécutives ne démontrent pas la durée réelle de connexion.');st.download_button('Chronique analysée (CSV)',day.to_csv(index=False),'annexe_chronique.csv','text/csv',key='a26daily',on_click='ignore')
        st.download_button('Exporter les résultats (Excel)',annex26_export(record,cv,day,stats,{'Référentiel':str(tr['reference']),'Hydraulique':json.dumps(cfg,ensure_ascii=False),'Chronique':str(raw[1]) if raw else 'Aucune'}),'annexe_diagnostic.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='a26excel',on_click='ignore')
    elif result:st.info('Paramètres modifiés : relancer le calcul.')
    st.warning(LIMITS26)
    st.button('Évaluer l’évolution potentielle du lit',key='sed27fromannex',on_click=go_to,args=('Bilan sédimentaire V27',))
    st.button('Retour à la restauration',key='a26return',on_click=go_to,args=('Restauration V22',))



def sediment_page27(st,p,rev,go_to):
    state=st.session_state;tr=state.get('troncon11');geo=state.get('gis15');design=design23_current(state)
    st.header('Évolution potentielle du lit · bilan sédimentaire')
    st.caption('Un événement hydraulique, deux scénarios, un bilan de masse par bief. Le terrain du projet n’est jamais modifié automatiquement.')
    if not tr:
        st.info('Définir un tronçon dans Territoire.');st.button('Ouvrir Territoire',key='s27terr',on_click=go_to,args=('Territoire V22',));return
    if not tr.get('aligned') or not str(tr.get('reference','')).strip():
        st.warning('Confirmer le référentiel vertical commun.');st.button('Vérifier le référentiel',key='s27align',on_click=go_to,args=('Tronçon V11',));return
    if state.get('design23') and not design:
        st.warning('Tracé restauré incompatible : vérifier le reméandrage.');return
    gid=reach_geometry_id(tr);k=gid[:12]+str(rev);cfg=state.get('config17saved')
    if cfg and cfg[0]!=gid:
        st.warning('Les réglages hydrauliques V17 enregistrés correspondent à une ancienne géométrie. Les vérifier avant le bilan.');st.button('Vérifier les réglages V17',key='s27hydold',on_click=go_to,args=('Hydraulique V17',));return
    cfg=cfg[1] if cfg else {};saved=state.get('config27saved');r={}
    if saved:
        try:
            r=config27(tr,saved[1])
            if saved[0]!=gid:st.info('Réglages sédimentaires précédents préremplis : contrôler stock, biefs et granulométrie avant validation.')
        except (ValueError,TypeError,KeyError):
            st.warning('Les biefs ont changé. Les réglages précédents sont conservés jusqu’à validation de nouveaux paramètres.')
            st.download_button('Récupérer le paramétrage précédent',json.dumps(saved[1],ensure_ascii=False,indent=2),'bilan_solide_precedent.json','application/json',key='saved27old31',on_click='ignore')
    st.info('Calcul V17 : '+str(cfg.get('mode','normal'))+' · '+('chaînages avant/après du reméandrage' if design else 'chaînage du tronçon commun')+'. Le débit de cet événement est indépendant du débit global du projet.')
    st.button('Réglages hydrauliques V17',key='s27cfg',on_click=go_to,args=('Hydraulique V17',))
    st.caption('Les réglages V27 sont indépendants des réglages granulométriques V18. Les valeurs proposées ne sont pas des mesures.')
    c=st.columns(3);q=c[0].number_input('Débit amont (m³/s)',.001,10000.,float(r.get('q',p['Q'])),key='s27q'+k);hours=c[1].number_input('Durée de l’événement (h)',.001,720.,float(r.get('hours',1.)),key='s27hours'+k);load=c[2].number_input('Apport solide amont (kg/s)',0.,100000.,float(r.get('upstream',0.)),format='%.4f',key='s27load'+k)
    c=st.columns(2);law=c[0].selectbox('Loi de charriage',['MPM-WP','MPM'],index=int(r.get('law')=='MPM'),format_func=lambda x:'Wong & Parker (2006)' if x=='MPM-WP' else 'Meyer-Peter & Müller (1948)',key='s27law'+k);rho=c[1].number_input('Masse volumique des grains (kg/m³)',1000.01,5000.,float(r.get('rho',2650.)),key='s27rho'+k)
    st.subheader('Réglages par bief et scénario')
    if not 2<=p['d50']<=64 and not r:st.warning('Le D50 global est hors du domaine 2–64 mm retenu. Les valeurs initiales du tableau sont bornées : remplacer par des données compatibles ou ne pas utiliser ce modèle.')
    st.caption('Fraction_grains : fraction de contrainte attribuée aux grains. Porosité : fraction du volume occupée par les vides. Épaisseur érodable : limite de stock par bief. Les apports latéraux sont des flux solides, distincts des apports d’eau V17.')
    baseline='baseline27'+k
    if baseline not in state:state[baseline]=pd.DataFrame(r['cells']) if r else defaults27(tr,p['d50'])
    tab=st.data_editor(state[baseline],key='s27cells'+k,disabled=SED27_COLS[:3],num_rows='fixed',hide_index=True,width='stretch')
    confirmed=st.checkbox('Je confirme un fond non cohésif compatible avec cette loi et l’hypothèse d’un D50 représentatif par bief.',value=bool(r.get('confirmed',False)),key='s27confirm'+k)
    try:record=config27(tr,dict(q=q,hours=hours,rho=rho,upstream=load,law=law,confirmed=confirmed,cells=tab.to_dict('records')));sig=signature27(tr,geo,design,record,cfg)
    except (ValueError,TypeError,KeyError) as e:st.error(str(e));return
    if st.button('Enregistrer les paramètres V27',key='s27save'):
        state['config27saved']=(gid,record);state.pop('zip20',None);state.pop('report20',None);st.success('Paramètres enregistrés dans le projet JSON.')
    if st.button('Calculer le bilan sédimentaire',key='s27run',type='primary',disabled=not confirmed):
        state.pop('result27',None);bar=st.progress(0.)
        try:
            rows,summary,hyd=run27(tr,geo,design,record,cfg,bar.progress);state['result27']=(sig,record,rows,summary,hyd,cfg);state['config27saved']=(gid,record);state.pop('zip20',None);state.pop('report20',None)
        except (ValueError,TypeError,KeyError,RuntimeError) as e:st.error(str(e))
        finally:bar.empty()
    v=state.get('result27')
    if v and v[0]==sig:
        _,_,rows,summary,hyd,_=v
        for col,(_,s) in zip(st.columns(2),summary.iterrows()):
            with col:
                st.markdown('**'+s['Scénario']+' restauration**');st.metric('Volume érodé potentiel (m³)',f"{s['Déblai potentiel (m³)']:.3f}");st.metric('Volume déposé potentiel (m³)',f"{s['Dépôt potentiel (m³)']:.3f}");st.caption(f"Résidu global de masse : {s['Résidu global (kg)']:.3e} kg")
        if summary['Biefs en alerte'].sum():st.warning('Variation du lit > 20 % de la profondeur moyenne locale : l’hypothèse d’une hydraulique figée devient peu crédible. Réduire la durée et interpréter avec prudence. Le seuil de 20 % est un avertissement heuristique, pas un critère validé.')
        chart21(st,fig27(rows),width='stretch',key='s27chart')
        st.subheader('Vue spatiale des variations potentielles')
        st.caption('Traits colorés sur l’axe : rouge = érosion ; vert = dépôt ; gris = stabilité. Les altitudes illustrent l’épaisseur moyenne équivalente, pas une surface topographique recalculée. La position du fond est schématique sur l’axe.')
        terrain=st.checkbox('Afficher le corridor 3D interpolé comme contexte (si disponible)',value=False,disabled=not geo,key='s27terrain');ex=st.slider('Accentuation visuelle verticale',1,15,5,key='s27ex')
        try:
            fig=view27(tr,geo,design,rows,terrain,ex);chart21(st,fig,width='stretch',key='s27view');st.download_button('Exporter la vue 3D (HTML)',fig.to_html(full_html=True,include_plotlyjs=True),'bilan_sedimentaire_3D.html','text/html',key='s27html',on_click='ignore')
        except (ValueError,KeyError,TypeError) as e:st.warning('Vue 3D indisponible : '+str(e))
        with st.expander('Bilan détaillé et contrôle de conservation',expanded=True):
            st.dataframe(summary,hide_index=True,width='stretch');st.dataframe(rows,hide_index=True,width='stretch')
        st.download_button('Exporter le bilan (Excel)',export27(record,rows,summary,hyd,cfg),'bilan_sedimentaire.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='s27xlsx',on_click='ignore');st.download_button('Exporter les biefs (CSV)',rows.to_csv(index=False),'bilan_biefs.csv','text/csv',key='s27csv',on_click='ignore')
    elif v:st.info('Paramètres modifiés : relancer le calcul.')
    st.warning(LIMITS27);st.markdown('[Référence : continuité sédimentaire / équation d’Exner (USACE)](https://www.hec.usace.army.mil/confluence/rasdocs/rassed1d/1d-sediment-transport-technical-reference-manual/sediment-continuity)')
    st.button('Retour à la restauration',key='s27return',on_click=go_to,args=('Restauration V22',))


def assessment28_page(st,p,rev,go_to):
    state=st.session_state;tr=state.get('troncon11')
    st.header('Évaluation multicritère du projet')
    st.caption('Comparer les effets physiques du projet aux objectifs que vous définissez. Aucun score écologique arbitraire.')
    if not tr:
        st.info('Définir un tronçon avant l’évaluation.');st.button('Carte du projet',key='a28map',on_click=go_to,args=('Territoire V22',));return
    try:tr,geo,design,cfg,*_=inputs28(state)
    except (ValueError,TypeError,KeyError) as e:
        st.warning(str(e));st.button('Tronçon et référentiel',key='a28tr',on_click=go_to,args=('Tronçon V11',));st.button('Réglages V17',key='a28cfg',on_click=go_to,args=('Hydraulique V17',));st.button('Reméandrage',key='a28axis',on_click=go_to,args=('Reméandrage V23',));return
    gid=reach_geometry_id(tr);k=gid[:12]+str(rev);saved=state.get('config28saved');r=saved[1] if saved and saved[0]==gid else config28({'q':p['Q']})
    if saved and saved[0]!=gid:st.warning('Géométrie modifiée : définir à nouveau les objectifs de l’évaluation.')
    st.info('Tronçon : '+str(tr.get('source','Non documenté'))+' · condition aval '+cfg['mode']+' · '+('axes avant/après distincts ou définis dans V23' if design else 'chaînage commun')+'.')
    q=float(p['Q']);st.caption(f'Débit de comparaison : {q:g} m³/s (réglage commun de la simulation ci-dessus).')
    with st.expander('Paramètres des objectifs et de la diversité hydraulique',expanded=False):
        cover=st.number_input('Couverture minimale pour juger la fréquence de connexion (%)',0.,100.,float(r['coverage']),key='a28cover'+k)
        st.caption('Si aucune chronique de connexion n’est disponible, cet indicateur reste non évaluable.')
        c=st.columns(4);rg=[c[i].number_input(label,0.,100.,float(r['ranges'][i]),key='a28rg'+str(i)+k) for i,label in enumerate(['Profondeur min (m)','Profondeur max (m)','Vitesse min (m/s)','Vitesse max (m/s)'])]
        st.caption('Les plages de profondeur et vitesse sont des hypothèses de travail, non des exigences biologiques validées.')
    with st.expander('Définir les objectifs du projet',expanded=False):
        st.caption('Seuils dans l’unité de chaque indicateur ; variation = après − avant. Aucun objectif n’est imposé par défaut.')
        base=pd.DataFrame([{'ID':key,'Indicateur':label,'Unité':unit,'Objectif':r['targets'].get(key,{}).get('mode','Sans objectif'),'Seuil':r['targets'].get(key,{}).get('value',0.)} for key,group,label,unit in METRICS28])
        basekey='baseline28'+k
        if basekey not in state:state[basekey]=base
        edited=st.data_editor(state[basekey],disabled=['ID','Indicateur','Unité'],column_config={'ID':None,'Objectif':st.column_config.SelectboxColumn('Objectif',options=MODES28,required=True),'Seuil':st.column_config.NumberColumn('Seuil',required=True)},hide_index=True,num_rows='fixed',width='stretch',key='a28targets'+k)
    try:record=config28(dict(q=q,ranges=rg,coverage=cover,targets={x.ID:{'mode':x.Objectif,'value':x.Seuil} for x in edited.itertuples()}));sig=signature28(state,record)
    except (ValueError,TypeError,KeyError) as e:st.error(str(e));return
    c=st.columns(2)
    if c[0].button('Enregistrer les objectifs',key='a28save'):
        state['config28saved']=(gid,record);state.pop('report20',None);state.pop('zip20',None);state['notice32']='Objectifs enregistrés dans le JSON du projet. Si le bilan est devenu incompatible, relancez le calcul.';st.rerun()
    if c[1].button('Actualiser le bilan avec ces objectifs',key='a28run'):
        state.pop('result28',None)
        try:
            with st.spinner('Calcul hydraulique et consolidation des indicateurs…'):result=run28(state,record)
            state['config28saved']=(gid,record);state['result28']=(sig,record,result);state.pop('report20',None);state.pop('zip20',None);st.rerun()
        except (ValueError,TypeError,KeyError,RuntimeError) as e:st.error(str(e))
    v=state.get('result28')
    if v and v[0]==sig:
        rows,details,hyd,notes=v[2];defined=rows[rows['État objectif']!='Sans objectif'];counts=objective_counts32(rows)
        if counts['defined']:
            for col,label,count in zip(st.columns(4),['Indicateurs disponibles','Objectifs atteints','Objectifs non atteints','Objectifs non évaluables'],[counts['available'],counts['met'],counts['unmet'],counts['unknown']]):col.metric(label,count)
        else:st.metric('Indicateurs disponibles',counts['available'])
        st.caption('Nombre d’indicateurs et d’objectifs, jamais une note de qualité globale.' if len(defined) else 'Aucun objectif défini. Les indicateurs restent disponibles pour le diagnostic ; définissez des objectifs si vous souhaitez les évaluer.')
        chart21(st,fig28(v[2]),width='stretch',key='a28chart')
        groups=list(rows.groupby('Domaine',sort=False))
        for tab,(group,d) in zip(st.tabs([g for g,_ in groups]),groups):
            with tab:st.dataframe(d.drop(columns=['ID','Domaine']),hide_index=True,width='stretch',column_config={x:st.column_config.NumberColumn(x,format='%.3f') for x in ('Avant','Après','Écart','Seuil')})
        with st.expander('Détail des sections et hypothèses'):
            for note in notes:st.write(note)
            st.dataframe(details,hide_index=True,width='stretch');st.dataframe(hyd,hide_index=True,width='stretch')
        st.download_button('Exporter l’évaluation (Excel)',export28(record,v[2],state),'evaluation_multicritere.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='a28xls',on_click='ignore');st.download_button('Exporter les indicateurs (CSV)',annotated28_32(rows,state,record).to_csv(index=False),'evaluation_multicritere.csv','text/csv',key='a28csv',on_click='ignore')
    elif v:st.warning('Réglages ou résultats sources modifiés : relancer l’évaluation.')
    else:st.info('Lancer l’évaluation pour afficher les indicateurs réellement calculés.')
    st.warning(LIMITS28)
    st.subheader('Compléter les données et les calculs')
    c=st.columns(3);c[0].button('Annexes V26',key='a28ann',on_click=go_to,args=('Annexes V26',));c[1].button('Bilan sédimentaire V27',key='a28sed',on_click=go_to,args=('Bilan sédimentaire V27',));c[2].button('Contrôle qualité',key='a28qc',on_click=go_to,args=('Contrôle qualité V14',))
    st.button('Rapport et sauvegarde',key='a28report',on_click=go_to,args=('Exports et sauvegarde',),type='primary')


def network29_page(st,p,rev,go_to):
    state=st.session_state
    st.header('Réseau fluvial · chenaux et jonctions')
    st.caption('V29 — créer un réseau orienté, de l’amont vers l’aval. Chaque chenal possède ses propres profils avant/après.')
    st.warning('Le réseau V29 est un éditeur de géométrie, pas un solveur hydraulique. Aucun partage de débit n’est calculé. Pour simuler un tronçon à axe unique, utilisez Créer / ouvrir.')
    try:net=validate29(state.get('network29',empty29()))
    except (ValueError,TypeError,KeyError) as e:st.error(str(e));return
    epoch=int(state.get('network29epoch',0));key=f'n29_{rev}_{epoch}'
    def commit(n):
        state['network29']=validate29(n);state['network29epoch']=epoch+1
        state.pop('report20',None);state.pop('zip20',None);st.rerun()
    nodes,edges,components=network29_tables(net)
    cols=st.columns(4);cols[0].metric('Chenaux',len(edges));cols[1].metric('Nœuds',len(nodes));cols[2].metric('Bifurcations',int((nodes.Sortants>1).sum()));cols[3].metric('Longueur cumulée',f"{edges['Longueur (m)'].sum():.1f} m")
    if net['fictif']:st.warning('Réseau de démonstration fictif. Ne représente pas un levé réel.')
    if components>1:st.warning(f'{components} composantes non raccordées : réseau en cours de construction.')
    with st.expander('Initialiser / importer un réseau',expanded=not bool(net['edges'])):
        st.caption('Les opérations ci-dessous remplacent uniquement le réseau V29, pas le tronçon historique.')
        confirm=st.checkbox('Confirmer le remplacement du réseau V29 actuel',key='n29replace'+key) if net['edges'] else True
        c=st.columns(3)
        if c[0].button('Charger la démonstration',key='n29demo'+key,disabled=not confirm):commit(example29())
        if c[1].button('Partir de l’axe SIG actuel',key='n29fromgis'+key,disabled=not confirm or not state.get('gis15')):
            try:
                geo=state['gis15'];n=empty29();n['source']=str(geo.get('source','Axe SIG actuel'));n['fictif']=bool(geo.get('fictif'));commit(add29(n,geo['axis'],'Principal',0.,n['source']))
            except (ValueError,TypeError,KeyError) as e:st.error(str(e))
        if c[2].button('Vider le réseau',key='n29clear'+key,disabled=not confirm or not net['edges']):commit(empty29())
        upload=st.file_uploader('Réseau GeoJSON WGS84 (LineString) ou sauvegarde réseau JSON',type=['geojson','json'],key='n29import'+key)
        tol_import=st.number_input('Tolérance de raccordement à l’import (m)',0.,100.,1.,key='n29tolimp'+key)
        if st.button('Importer le réseau',key='n29impbtn'+key,disabled=not confirm or upload is None):
            try:
                raw=upload.getvalue()
                if len(raw)>12_000_000:raise ValueError('Fichier trop volumineux.')
                d=json.loads(raw);commit(validate29(d) if 'nodes' in d else import29(raw,tol_import))
            except (ValueError,TypeError,KeyError) as e:st.error(str(e))
    c=st.columns([2,1]);mode=c[0].radio('Ajouter un chenal',['Dessin sur la carte','Coordonnées'],horizontal=True,key='n29mode'+key);style=c[1].selectbox('Fond de carte',['OpenStreetMap','Orthophotos IGN','Sans fond'],index=2 if net['fictif'] else 0,key='n29style'+key)
    st.caption('Tracer une seule polyligne, amont → aval. Les extrémités proches des nœuds sont raccordées automatiquement. Pour une jonction au milieu d’un chenal, scinder d’abord ce dernier ci-dessous.')
    candidate=None
    try:
        m=map29(net,style,draw=mode=='Dessin sur la carte')
        from streamlit_folium import st_folium
        r=st_folium(m,height=580,use_container_width=True,returned_objects=['all_drawings'] if mode=='Dessin sur la carte' else [],key='n29map'+key+style+mode)
        if mode=='Dessin sur la carte' and (r or {}).get('all_drawings'):candidate=drawing23_axis(r['all_drawings'])
    except ImportError:st.warning('Carte interactive indisponible : utiliser les coordonnées ou installer les dépendances V23.')
    except (ValueError,TypeError,KeyError) as e:st.warning(str(e))
    if mode=='Coordonnées':
        text=st.text_area('Sommets : longitude, latitude (un point par ligne)',placeholder='-1.40000,43.36000\n-1.40000,43.36100',key='n29coords'+key)
        if text.strip():
            try:candidate=axis23_checked([[float(x.strip()) for x in line.split(',')] for line in text.splitlines() if line.strip()])
            except (ValueError,TypeError) as e:st.error('Coordonnées invalides : '+str(e))
    if candidate is not None:
        c=st.columns(2);name=c[0].text_input('Identifiant du chenal (sans espace)',value=next('C'+str(i).zfill(2) for i in range(1,102) if 'C'+str(i).zfill(2) not in net['edges']),key='n29name'+key);tol=c[1].number_input('Tolérance de raccordement (m)',0.,100.,5.,key='n29tol'+key)
        reverse=st.checkbox('Inverser le sens du nouveau tracé',key='n29reverse'+key);source=st.text_input('Origine du tracé',value='Dessin manuel / à vérifier',max_chars=200,key='n29source'+key)
        try:
            preview=add29(net,candidate[::-1] if reverse else candidate,name,tol,source);e=preview['edges'][name];st.info(f"Chenal {name} : {e['u']} → {e['v']} · { _network_length_ui29(e['axis']):.1f} m")
            if st.button('Enregistrer ce chenal',key='n29add'+key,type='primary'):commit(preview)
        except (ValueError,TypeError,KeyError) as e:st.error(str(e))
    if not net['edges']:
        st.info('Dessinez un premier chenal ou chargez la démonstration.');return
    st.subheader('Structure du réseau')
    a,b=st.tabs(['Chenaux','Nœuds et connexions']);a.dataframe(edges,hide_index=True,width='stretch');b.dataframe(nodes,hide_index=True,width='stretch')
    if len(edges[edges.Sections==0]):st.info('Certains chenaux ne possèdent pas de profils. Ajouter les levés avant toute future modélisation hydraulique du réseau.')
    references=set(edges.loc[edges.Sections>0,'Référentiel']);
    if len(references)>1:st.warning('Référentiels verticaux différents : homogénéiser les levés avant un calcul hydraulique couplé.')
    st.subheader('Configurer un chenal')
    selected=st.selectbox('Chenal à configurer',list(net['edges']),key='n29sel'+key);e=net['edges'][selected];L=_network_length_ui29(e['axis']);subkey=key+selected
    with st.expander('Créer une jonction sur ce chenal'):
        st.caption('Scinder le tracé à un PK pour permettre un raccordement latéral. Les profils déjà associés doivent être retirés au préalable.')
        if e['profiles']:st.warning('Retirer les profils avant la scission.')
        elif L<=2:st.info('Chenal trop court pour créer une jonction.')
        else:
            pk=st.number_input('PK de la jonction (m)',min_value=1.,max_value=float(L-1),value=float(L/2),key='n29splitpk'+subkey)
            if st.button('Scinder en deux chenaux',key='n29split'+subkey):
                try:commit(split29(net,selected,pk))
                except (ValueError,TypeError,KeyError) as exc:st.error(str(exc))
    with st.expander('Profils en travers de ce chenal',expanded=True):
        st.caption(f'PK 0 à {L:.3f} m. Deux géométries avant/après par section. Aucun changement automatique des chaînages importés.')
        if e['profiles']:
            tr=troncon_unpack(e['profiles']);sections=tr['sections'];st.caption(tr['source']+' · Référentiel : '+tr['reference']);item=st.selectbox('Section',[i['section'] for i in sections],key='n29prof'+subkey);s=next(i for i in sections if i['section']==item)
            fig=go.Figure();fig.add_scatter(x=s['avant'].x,y=s['avant'].z,name='Avant',mode='lines',line=dict(color='#087BA5'));fig.add_scatter(x=s['apres'].x,y=s['apres'].z,name='Après',mode='lines',line=dict(color='#648D3D'));fig.update_layout(height=360,xaxis_title='x transversal (m)',yaxis_title='Cote (m)');chart21(st,fig,width='stretch',key='n29fig'+subkey)
            st.download_button('Exporter les profils du chenal (CSV)',troncon_frame(sections).to_csv(index=False),selected+'_profils.csv','text/csv',key='n29pcsv'+subkey,on_click='ignore')
            if st.button('Retirer les profils de ce chenal',key='n29rmprof'+subkey):
                n=validate29(net);n['edges'][selected]['profiles']=None;commit(n)
        src=st.radio('Source des profils',['Importer un CSV de profils appariés','Générer des profils fictifs'],key='n29profsource'+subkey)
        ref=st.text_input('Référentiel vertical',value=e['profiles']['reference'] if e['profiles'] else '',key='n29ref'+subkey,max_chars=200)
        source=st.text_input('Origine des profils',value='',key='n29psrc'+subkey,max_chars=200)
        aligned=st.checkbox('Je confirme les repères x et z communs avant/après sur ce chenal',key='n29aligned'+subkey)
        replacement=st.checkbox('Confirmer le remplacement des profils existants',key='n29profconfirm'+subkey) if e['profiles'] else True
        if src.startswith('Importer'):
            template=generate_troncon(default_profile(),default_profile(True),3,0.,L,100.,100.,.001,.001)
            st.download_button('Modèle CSV fictif à remplacer par vos levés',troncon_frame(template).to_csv(index=False),'modele_profils_'+selected+'.csv','text/csv',key='n29model'+subkey,on_click='ignore')
            f=st.file_uploader('CSV du chenal',type='csv',key='n29file'+subkey)
            if st.button('Associer le CSV',key='n29assoc'+subkey,disabled=f is None or not replacement):
                try:commit(attach29(net,selected,read_troncon_csv(f.getvalue()),ref,source or 'CSV importé (provenance non vérifiée)',aligned))
                except (ValueError,TypeError,KeyError) as exc:st.error(str(exc))
        else:
            st.warning('Les profils générés sont fictifs, même sur un axe réel. Ils ne représentent pas la bathymétrie de terrain.')
            c=st.columns(3);count=c[0].number_input('Nombre de sections',2,30,3,key='n29count'+subkey);z=c[1].number_input('Cote initiale du fond (m)',value=100.,key='n29z'+subkey);slope=c[2].number_input('Pente (m/m)',.00001,.2,.001,format='%.5f',key='n29slope'+subkey)
            if st.button('Générer et associer',key='n29gen'+subkey,disabled=not replacement):
                try:commit(attach29(net,selected,generate_troncon(default_profile(),default_profile(True),count,0.,L,z,z,slope,slope),ref or 'Repère fictif (m)','FICTIF — profils synthétiques',aligned))
                except (ValueError,TypeError,KeyError) as exc:st.error(str(exc))
    with st.expander('Supprimer un chenal'):
        ok=st.checkbox('Confirmer la suppression du chenal et de ses profils associés',key='n29delconfirm'+subkey)
        if st.button('Supprimer '+selected,key='n29delete'+subkey,disabled=not ok):commit(delete29(net,selected))
    st.subheader('Sauvegarde et export')
    c=st.columns(3);c[0].download_button('GeoJSON · QGIS',geojson29(net),'reseau_fluviorestore.geojson','application/geo+json',key='n29geo'+key,on_click='ignore');c[1].download_button('Réseau + profils (ZIP)',export29(net),'reseau_fluviorestore.zip','application/zip',key='n29zip'+key,on_click='ignore');c[2].download_button('Projet JSON complet',workspace_bytes(p,state),'fluviorestore_projet.json','application/json',key='n29save'+key,on_click='ignore')
    st.caption(LIMITS29)


def _network_length_ui29(axis):return float(gis_metrics(axis)[0])



# Parcours guidé : les modules scientifiques restent ceux de la V29.
REACH_HELP291 = {'Tronçon V11','Restauration V22','Reméandrage V23','Morphologie V25','Annexes V26','Bilan sédimentaire V27','Vue 3D V24','Cartographie V15','Lignes eau V12','Hydraulique V17','Hydromorphologie V13','Sédiments V18','Validation V19','Évaluation V28'}
LOCAL_HELP291 = {'Projet et topographie','Éditeur de restauration','Diagnostic hydraulique','Hydrologie','Sédiments et sensibilité','Mesures de terrain','Science V9'}
HELP291={
 'Territoire V22':('Localiser les profils sur une carte si vous en disposez.','Importer/dessiner une polyligne dans le sens amont → aval. Ne pas tracer un polygone. Si vous avez seulement des profils, passez directement au tronçon.','Tronçon V11','Voir les sections'),
 'Réseau V29':('Décrire plusieurs chenaux et leurs jonctions.','Tracer chaque bras séparément, de l’amont vers l’aval ; raccorder les extrémités aux nœuds. Ce réseau ne partage pas encore les débits. Ne pas le confondre avec le tronçon calculable.','Assistant V16','Créer un tronçon calculable'),
 'Tronçon V11':('Définir les profils en travers utilisés par les simulations.','PK = distance le long du chenal, en mètres ; x = distance rive gauche vers rive droite ; z = cote. Confirmer le référentiel commun, éditer les profils puis enregistrer.','Restauration V22','Concevoir la restauration'),
 'Restauration V22':('Modifier les sections du tronçon commun.','Choisir une section, comparer avant/après, puis modifier le profil après. Pour une mouille ou un radier sur plusieurs sections, utiliser l’atelier morphologique.','Morphologie V25','Interventions longitudinales'),
 'Morphologie V25':('Créer des mouilles, radiers ou bancs.','Le PK du centre et la longueur définissent l’emprise ; la largeur et la position sont des fractions du lit mineur. Prévisualiser, puis appliquer. L’état initial reste intact.','Évaluation V28','Recalculer et comparer'),
 'Reméandrage V23':('Modifier le tracé en plan en conservant l’axe initial.','Le SIG est indispensable pour cet outil seulement. Tracer d’amont en aval ou générer un tracé ; vérifier les intersections et les chaînages. Le terrain n’est pas reconstitué automatiquement.','Vue 3D V24','Visualiser les profils'),
 'Vue 3D V24':('Explorer le corridor interpolé.','Les profils donnent la géométrie ; sans carte, une vue redressée est disponible. La vue SIG n’est pas une simulation 2D ni un MNT.','Évaluation V28','Comparer les résultats'),
 'Annexes V26':('Évaluer les conditions de connexion d’une annexe.','Sélectionner les sections d’entrée et, si nécessaire, de sortie. Renseigner les cotes des seuils dans le référentiel commun. Le franchissement ne prouve pas une circulation effective.','Évaluation V28','Intégrer les indicateurs'),
 'Bilan sédimentaire V27':('Estimer une évolution équivalente du lit par conservation de masse.','Renseigner la durée, le débit, les apports solides, la granulométrie et la porosité. L’hydraulique reste fixe pendant l’événement.','Évaluation V28','Intégrer les indicateurs'),
 'Cartographie V15':('Associer des coordonnées aux sections existantes.','Importer un axe SIG et positionner les profils. Contrôler les PK et le référentiel avant de transférer.','Territoire V22','Carte du projet'),
 'Lignes eau V12':('Calculer une ligne d’eau 1D permanente à débit commun.','Préciser la condition aval. Pour les apports latéraux, les rugosités multiples et la courbe de tarage, utiliser Hydraulique avancée.','Hydraulique V17','Hydraulique avancée'),
 'Hydraulique V17':('Calculer les lignes d’eau, avec réglages avancés.','Le débit amont est dans la barre latérale. Choisir hauteur normale (approximation), cote aval connue ou courbe de tarage. Les apports et zones de Manning sont facultatifs.','Sédiments V18','Analyser les sédiments'),
 'Hydromorphologie V13':('Comparer puissance, mobilité et diversité hydraulique.','Choisir hauteurs normales ou lignes d’eau V12 ; préciser D16, D50 et D84. Les indicateurs ne sont pas un diagnostic biologique.','Évaluation V28','Bilan global'),
 'Sédiments V18':('Calculer les capacités potentielles de transport.','Lancer d’abord Hydraulique avancée ou Simulation et bilan sur axe commun. Renseigner les granulométries et choisir une loi compatible.','Bilan sédimentaire V27','Bilan de masse'),
 'Validation V19':('Comparer les calculs à une référence indépendante.','Importer mesures ou résultats externes avec le même débit, PK et référentiel. Ne pas valider le modèle avec ses données de calage.','Contrôle qualité V14','Contrôle qualité'),
 'Évaluation V28':('Comparer les effets de la restauration à partir du tronçon actif.','Calculer au débit global puis consulter les indicateurs ; les objectifs facultatifs et les plages profondeur/vitesse sont définis plus bas. Les données manquantes ne valent pas zéro.','Exports et sauvegarde','Sauvegarder et exporter'),
 'Contrôle qualité V14':('Vérifier la cohérence et la provenance des données.','Corriger les avertissements puis recalculer les résultats concernés. Les tests numériques ne remplacent pas une validation terrain.','Exports et sauvegarde','Exporter'),
 'Exports et sauvegarde':('Conserver le projet et les résultats calculés.','Le JSON permet de rouvrir le projet ; les résultats doivent être recalculés. Les rapports locaux et longitudinaux ont des périmètres différents.','Accueil','Retour au tableau de bord'),
 'Documentation':('Comprendre les méthodes et leurs limites.','Consulter le guide pour un parcours concret ; les références et tests détaillés se trouvent ci-dessous.','Guide V20','Guide de démarrage'),
 'Projet et topographie':('Renseigner les deux profils de la section locale.','Importer les coordonnées x,z ou modifier une géométrie estimée. Ce module n’édite pas automatiquement les sections du tronçon.','Éditeur de restauration','Atelier transversal'),
 'Éditeur de restauration':('Modifier une section transversale indépendante.','Choisir un aménagement, prévisualiser et appliquer. Pour l’utiliser dans le tronçon, effectuer le transfert explicite depuis Tronçon fluvial.','Diagnostic hydraulique','Calcul local'),
 'Diagnostic hydraulique':('Comparer les hauteurs normales sur la section locale.','Renseigner Q dans les paramètres globaux. Confirmer le référentiel pour comparer les cotes absolues.','Tronçon V11','Passer au tronçon'),
 'Hydrologie':('Analyser une chronique de débit sur les profils locaux.','Importer date,Q en m³/s ou sélectionner une station Hub’Eau. Vérifier la période, les lacunes et le domaine modélisable.','Annexes V26','Fréquences de connexion'),
 'Sédiments et sensibilité':('Explorer la mobilité et l’influence des paramètres locaux.','D50 en mm, Shields sans unité ; les hypothèses restent indicatives. Modifier un paramètre à la fois.','Sédiments V18','Transport longitudinal'),
 'Mesures de terrain':('Comparer les niveaux calculés et mesurés sur une section.','Importer Q,cote dans le même référentiel. Les mesures doivent correspondre à la géométrie et au scénario étudiés.','Science V9','Calage et incertitudes'),
 'Science V9':('Étudier le calage, les incertitudes et les variantes locales.','Préciser les plages plausibles, distinguer calage et validation, puis examiner les distributions plutôt qu’une seule valeur.','Validation V19','Validation longitudinale'),
}

def context291(st,p,page,go_to):
    state=st.session_state;tr=state.get('troncon11');net=state.get('network29');desc=HELP291.get(page)
    if page in REACH_HELP291:
        if tr:st.caption(f"TRONÇON ACTIF · {p['nom']} · {len(tr['sections'])} sections · {p['Q']:g} m³/s · SIG {'associé' if state.get('gis15') else 'facultatif, non renseigné'}")
        elif net and net.get('edges'):st.warning('Vous avez un réseau multichenal, mais pas de tronçon hydraulique. Le réseau est conservé ; le calcul couplé des bras n’est pas disponible.')
    elif page in LOCAL_HELP291:
        st.caption('PÉRIMÈTRE : section locale indépendante du tronçon. Les modifications ne sont pas automatiquement transférées.')
    if desc:
        st.caption(desc[0])
        # V32 : l'action suivante doit rester visible sans ouvrir l'aide.
        st.button(desc[3],key='help291_'+page,on_click=go_to,args=(desc[2],))
        with st.expander('Comment utiliser cet outil ?',expanded=False):
            st.markdown('**'+desc[0]+'**');st.write(desc[1])
            if page in FICHES31:
                _,_,inputs,steps,limits=FICHES31[page];st.caption('Données et unités : '+inputs);st.caption('Contrôle : '+limits)
                st.caption('Exemple : '+LESSONS32[page][1]);st.caption('Étape suivante : '+LESSONS32[page][3])
                c=st.columns(2);c[0].download_button('Fiche complète imprimable',fiche_html31(page),fiche_filename32(page),'text/html',key='fiche31current',on_click='ignore');c[1].button('Bibliothèque de méthodes',key='fiche31library',on_click=go_to,args=('Documentation',))

def install291(st,local,extra,dest=None):
    reset_project16(st.session_state,local,extra)
    st.session_state['project291started']=True
    st.session_state['hr_page']=dest or ('Tronçon V11' if extra.get('troncon11') else ('Réseau V29' if extra.get('network29') else 'Projet et topographie'))
    st.rerun()

def home_actions291(st,p,go_to):
    state=st.session_state;tr=state.get('troncon11');net=state.get('network29');active=bool(tr or (net and net.get('edges')) or state.get('project291started') or p.get('nom')!='Projet sans titre')
    if not active:
        with st.container(border=True):
            st.subheader('Première visite ? Essayez un projet complet')
            st.write('Un tronçon fictif de 400 m, cinq sections et un débit de 5 m³/s. Les deux états sont identiques au départ. Aucun fichier ni carte nécessaires.')
            if st.button('Ouvrir l’exemple sans SIG',key='home291example',type='primary',width='stretch'):
                install291(st,*new_reach291(),dest='Restauration V22')
    elif tr:
        with st.container(border=True):
            st.markdown('**Continuer le tronçon actif**');st.caption(f"{len(tr['sections'])} sections · {tr['source']}")
            c=st.columns(3);c[0].button('Modifier les sections',key='home291sections',on_click=go_to,args=('Tronçon V11',),width='stretch');c[1].button('Restaurer',key='home291restore',on_click=go_to,args=('Restauration V22',),width='stretch');c[2].button('Simuler',key='home291sim',on_click=go_to,args=('Évaluation V28',),width='stretch')
    elif net and net.get('edges'):
        st.info('Réseau géométrique actif. Le calcul hydraulique multichenal n’est pas disponible.')
        st.button('Continuer le réseau',key='home291net',on_click=go_to,args=('Réseau V29',))

def start291(st,p,go_to):
    state=st.session_state;tr=state.get('troncon11');net=state.get('network29');active=bool(tr or (net and net.get('edges')) or state.get('project291started') or p.get('nom')!='Projet sans titre')
    st.header('Créer ou ouvrir un projet')
    st.write('Commencez par un tronçon à axe unique. Il est calculable sans SIG. Vous pourrez ensuite ajouter la carte, le reméandrage et les analyses avancées.')
    if active:
        st.caption('Projet actuel : '+p['nom']);st.download_button('Sauvegarder avant de remplacer',workspace_bytes(p,state),'fluviorestore_projet.json','application/json',key='start291save',on_click='ignore')
        ok=st.checkbox('Je confirme le remplacement du projet actuel',key='start291confirm')
    else:ok=True
    c=st.columns(2)
    with c[0]:
        with st.container(border=True):
            st.subheader('Essayer sans données');st.caption('Démonstration fictive, 400 m, 5 sections, état initial et état projeté identiques.')
            if st.button('Ouvrir l’exemple',type='primary',disabled=not ok,key='start291demo',width='stretch'):install291(st,*new_reach291(),dest='Restauration V22')
    with c[1]:
        with st.container(border=True):
            st.subheader('Reprendre un projet');f=guarded_upload16(st,'Sauvegarde JSON FluvioRestore',type='json',key='start291json')
            if st.button('Ouvrir la sauvegarde',disabled=not ok or f is None,key='start291open',width='stretch'):
                try:install291(st,*read_workspace(f.getvalue()))
                except (ValueError,TypeError,KeyError,AttributeError) as exc:st.error('Sauvegarde non ouverte : '+str(exc))
    st.subheader('Créer mon tronçon')
    mode=st.radio('Données disponibles',['Dimensions estimées','Profils topographiques CSV'],horizontal=True,key='start291mode')
    if mode=='Dimensions estimées':
        with st.form('start291dims'):
            name=st.text_input('Nom du projet','Ma rivière');c=st.columns(3)
            length=c[0].number_input('Longueur étudiée (m)',1.,100000.,400.,help='Distance le long du chenal, amont → aval.');count=c[1].number_input('Nombre de sections',2,30,5,help='Plus de sections permettent de mieux représenter les aménagements courts.');width=c[2].number_input('Largeur du fond (m)',.2,1000.,8.)
            c=st.columns(3);depth=c[0].number_input('Hauteur des berges (m)',.1,30.,2.);slope=c[1].number_input('Pente moyenne (%)',.001,10.,.1,format='%.3f',help='0,1 % = 0,001 m/m.');n=c[2].number_input('Manning du lit',.01,.3,.035,format='%.3f',help='Rugosité hydraulique, valeur estimée à vérifier.');q=st.number_input('Débit de comparaison (m³/s)',.01,10000.,5.)
            with st.expander('Dimensions complémentaires'):
                c=st.columns(2);z=c[0].number_input('Cote du fond amont (m)',value=100.);talus=c[1].number_input('Talus horizontal / vertical',.1,10.,1.5)
            st.caption('Les profils générés sont théoriques, sans levés ni bathymétrie. Le calcul débute en hauteur normale aval. Ces réglages pourront être modifiés.')
            submitted=st.form_submit_button('Créer le tronçon',type='primary',disabled=not ok)
        if submitted:
            try:install291(st,*new_reach291(name,length,count,width,depth,slope/100.,n,q,z,talus))
            except (ValueError,TypeError,KeyError) as exc:st.error(str(exc))
    else:
        st.caption('Le CSV contient deux scénarios par section. Pour commencer sans restauration, dupliquer les points et réglages avec scenario=avant puis scenario=apres. PK en m, x et z en m, pente en m/m.')
        _,e=new_reach291();st.download_button('Télécharger un modèle CSV neutre',troncon_frame(e['troncon11']['sections']).to_csv(index=False),'modele_troncon.csv','text/csv',key='start291csvmodel',on_click='ignore')
        f=guarded_upload16(st,'CSV des profils',type='csv',key='start291csv');provenance=st.selectbox('Nature des données',['Fictives / estimées','Levé déclaré (non vérifié)','Source non vérifiée'],key='sourceType31');name=st.text_input('Nom du projet','Mon tronçon mesuré',key='start291csvname');ref=st.text_input('Référentiel vertical (ex. NGF-IGN69)',key='start291ref');source=st.text_input('Origine / date des levés',key='start291source');aligned=st.checkbox('Je confirme les repères x et z communs avant/après et les cotes communes entre sections',key='start291align');q=st.number_input('Débit de comparaison (m³/s)',.01,10000.,5.,key='start291csvq')
        if st.button('Importer le tronçon',disabled=not(ok and f and aligned and ref.strip() and source.strip()),key='start291import',type='primary'):
            try:install291(st,*imported_reach291(name,read_troncon_csv(f.getvalue()),provenance+' · '+source+' · fichier '+f.name,ref,aligned,q))
            except (ValueError,TypeError,KeyError) as exc:st.error('CSV refusé : '+str(exc))
    with st.expander('Autres types de projets (facultatifs)'):
        st.caption('La section locale est un outil indépendant. La carte et le réseau multichenal ne sont pas obligatoires pour simuler un tronçon.')
        if st.button('Créer une section locale neutre',key='start291local',disabled=not ok):
            local,extra=new_reach291(name='Section locale');install291(st,local,{},dest='Projet et topographie')
        c=st.columns(2);c[0].button('Carte du projet',key='start291gis',on_click=go_to,args=('Territoire V22',));c[1].button('Réseau multichenal',key='start291net',on_click=go_to,args=('Réseau V29',))

def quick_panel291(st,p,go_to):
    state=st.session_state;tr=state.get('troncon11')
    if not tr:return False
    st.header('Simulation et résultats avant / après')
    st.caption('1. Choisissez le débit. 2. Calculez. 3. Examinez les lignes d’eau et le bilan. Aucun SIG requis pour un tronçon simple.')
    if not tr.get('aligned') or not tr.get('reference','').strip():
        st.warning('Les altitudes doivent être dans un même référentiel avant de comparer les niveaux d’eau.');st.button('Confirmer le référentiel dans le tronçon',key='quick291align',on_click=go_to,args=('Tronçon V11',));return False
    # One shared discharge; update before the next page render, just like the sidebar widget.
    qkey='quick292discharge'
    state[qkey]=float(p['Q'])
    def change_q():set_project_parameter(state['project6'],'Q',state[qkey])
    st.number_input('Débit amont à simuler (m³/s)',min_value=.01,max_value=10000.,step=1.,format='%.2f',key=qkey,on_change=change_q,help='Volume d’eau entrant par seconde. Ce débit est commun aux deux scénarios et aux autres modules.')
    refresh_simple292(state)
    saved=state.get('config17saved');gid=reach_geometry_id(tr);stale=bool(saved and saved[0]!=gid)
    choice=None
    if stale:
        st.warning('La géométrie a changé depuis vos réglages personnalisés. Choisissez comment calculer. Vos profils de restauration sont conservés.')
        try:config17(tr['sections'],saved[1]);compatible=True
        except (ValueError,TypeError,KeyError):compatible=False
        if compatible:
            if st.button('Confirmer les réglages précédents et calculer',key='quick292reuse',type='primary',width='stretch'):choice='reuse'
            st.caption('Conserve la condition aval, les apports et les rugosités personnalisés. Vérifiez leur pertinence pour le nouveau projet.')
        else:st.info('Les anciens apports ou zones de rugosité ne correspondent plus aux sections : vous pouvez les corriger ou utiliser le calcul standard.')
        if st.button('Calculer en hauteur normale aval',key='quick291reset',width='stretch'):choice='normal'
        st.caption('Ce choix réinitialise uniquement les réglages hydrauliques avancés (aucun apport latéral, rugosités des profils). Il ne modifie pas les géométries.')
        st.button('Modifier les réglages hydrauliques',key='quick291cfg',on_click=go_to,args=('Hydraulique V17',))
    else:
        cfg=saved[1] if saved else config17(tr['sections'],{})
        st.caption('Condition aval : '+{'normal':'hauteur normale (estimation à partir de la pente et de la rugosité aval)','cote':'niveau d’eau aval imposé','tarage':'courbe débit – niveau d’eau'}.get(cfg['mode'],cfg['mode']))
        c=st.columns(2)
        if c[0].button('Calculer avant / après',type='primary',key='quick291run',width='stretch'):choice='current'
        c[1].button('Conditions aux limites avancées',key='quick291advanced',on_click=go_to,args=('Hydraulique V17',),width='stretch')
    if choice is not None:
        try:
            with st.spinner('Calcul des deux lignes d’eau et du bilan…'):calculate292(state,choice)
            st.rerun()
        except (ValueError,TypeError,KeyError,RuntimeError) as exc:st.error('Calcul non réalisé : '+str(exc));return False
    if stale:return False
    r=current28(state)
    if r and np.isclose(r[1]['q'],p['Q']):
        rows,details,hyd,notes=r[2];valid=hyd['État'].eq('OK');c=st.columns(3);c[0].metric('Sections-scénarios résolues',f'{valid.sum()}/{len(hyd)}');m=rows.set_index('ID')
        for col,k,label,unit in [(c[1],'velocity','Vitesse moyenne après','m/s'),(c[2],'cut','Déblai estimé','m³')]:
            x=m.loc[k,'Après'];col.metric(label,f'{x:.2f} {unit}' if np.isfinite(x) else 'Non estimable')
        if not valid.all():st.warning('Solution incomplète. Consultez le détail des sections en échec avant d’interpréter les résultats.')
        chart21(st,gvf_figure(hyd),width='stretch',key='quick291line');st.caption('Lignes d’eau calculées sur les profils du tronçon. Les fonds sont interpolés entre sections.')
        with st.expander('Détail des échecs et hypothèses'):
            st.dataframe(hyd[['Section','Scénario','État','Cote eau (m)']],hide_index=True,width='stretch');st.write('\n\n'.join(notes))
        return True
    st.info('Cliquez sur Calculer avant / après pour obtenir les lignes d’eau et le bilan. Les anciens résultats ne sont pas affichés après une modification.')
    return False


def run_workspace291():
    # Ne pas masquer les erreurs : les conserver dans les logs et afficher un diagnostic exploitable.
    import streamlit as st,logging,traceback
    try:workspace()
    except Exception as exc:
        logging.exception('FluvioRestore : erreur du parcours utilisateur')
        st.error('Cette action n’a pas abouti. Aucune réinitialisation automatique du projet n’a été effectuée.')
        frames=traceback.extract_tb(exc.__traceback__);last=frames[-1] if frames else None
        st.caption(f'Diagnostic : {type(exc).__name__} · {last.name if last else "interface"} · ligne {last.lineno if last else "?"}.')
        st.info('Retournez au tableau de bord ou sauvegardez le projet si possible. Communiquez ce diagnostic pour corriger l’erreur.')
        def back():st.session_state['hr_page']='Accueil'
        st.button('Retour au tableau de bord',key='recover291',on_click=back)
        try:
            if st.session_state.get('project6'):st.download_button('Sauvegarder le projet actuel',workspace_bytes(st.session_state['project6'],st.session_state),'fluviorestore_secours.json','application/json',key='recover291save',on_click='ignore')
        except Exception:logging.exception('Sauvegarde de secours impossible')



# V31 : centre de ressources, contexte de calcul et contrôle de provenance.
FICHES31 = {
 'Accueil': ('Premiers pas','Choisir entre un exemple fictif, un import ou une sauvegarde.','Sans données de terrain, utiliser l’exemple pédagogique. La carte est facultative.','Créer → restaurer → calculer → contrôler → exporter.','Les résultats fictifs ne constituent pas une étude de terrain.'),
 'Guide V20': ('Méthode d’étude','Définir l’objectif et l’échelle avant de modifier la géométrie.','Relevés, hydrologie, contraintes et références.','Établir un état initial, définir une intervention, comparer au même débit.','Conserver les hypothèses et documenter les incertitudes.'),
 'Assistant V16': ('Préparer un projet','Distinguer section locale, tronçon et réseau.','Longueur et PK en m, cote z en m, pente en m/m ou % selon le champ, débit en m³/s.','Générer des profils fictifs identiques ou importer deux scénarios ; renseigner la provenance.','Le réseau géométrique ne calcule pas le partage du débit.'),
 'Projet et topographie': ('Relevés transversaux','Décrire les points depuis la rive gauche en regardant vers l’aval.','x, z (m), limites du lit, pente I, Manning n (s/m^(1/3)).','Vérifier x croissant, référentiel vertical, bathymétrie et limites du chenal.','Cette section locale est indépendante du tronçon.'),
 'Territoire V22': ('Axe et chaînage','Rattacher les profils à un axe orienté amont → aval.','GeoJSON WGS84, KML ou CSV ; longitude/latitude ou X/Y Lambert-93.','Importer, préciser la source, contrôler l’écart de longueur et décider explicitement si les PK doivent être transférés.','Le SIG donne des positions, pas la bathymétrie.'),
 'Cartographie V15': ('Positions SIG avancées','Contrôler les positions et les stations associées.','Identifiants de section, coordonnées, système de projection.','Associer les points, contrôler distances et ordre, puis exporter.','Une station proche n’est pas nécessairement représentative du bassin.'),
 'Réseau V29': ('Graphe fluvial','Définir chenaux, jonctions, bifurcations et confluences.','Axes orientés, nœuds, tolérance de raccordement (m).','Tracer ou importer, contrôler les connexions, associer les profils, exporter.','Aucun solveur couplé multichenal dans cette version.'),
 'Restauration V22': ('Sections de restauration','Comparer la géométrie initiale et projetée dans un repère commun.','Profils appariés, limites du lit mineur, x et z en m.','Choisir la section, modifier Après, enregistrer puis recalculer.','Un changement de profil peut nécessiter la revalidation du référentiel.'),
 'Morphologie V25': ('Mouilles, radiers, bancs','Prescrire un creusement ou un rehaussement local.','Centre PK (m), longueur (m), amplitude (m), largeur et position (% du lit).','Vérifier l’emprise, prévisualiser les sections touchées, appliquer puis recalculer.','Les volumes dépendent fortement de l’espacement des sections ; aucune évolution spontanée du lit.'),
 'Reméandrage V23': ('Reméandrage','Comparer deux axes et les longueurs correspondantes.','Axe SIG initial, tracé projeté, profils et PK.','Vérifier les intersections, le déplacement supposé des profils et les nouvelles pentes.','Le tracé ne reconstruit pas un MNT ; la géométrie est prescrite.'),
 'Annexes V26': ('Connexion latérale','Étudier la possibilité de franchissement des seuils.','Cotes de seuil (m), largeur (m), coefficient de surverse, Q (m³/s).','Choisir entrée/sortie, vérifier le repère, calculer sur une gamme de débits ; ajouter une chronique pour les fréquences.','Franchissement et débit potentiel ne signifient pas échange hydraulique couplé ou durée réelle de submersion.'),
 'Bilan sédimentaire V27': ('Évolution potentielle du lit','Évaluer un stock par bilan de masse.','Q événementiel, durée (h), flux solides (kg/s), porosité, stock et D50.','Définir le fond non cohésif, calculer, contrôler la fermeture de masse et la limite de stock.','Hydraulique figée ; aucune rétroaction morphodynamique ni modification automatique du terrain.'),
 'Vue 3D V24': ('Visualiser un corridor','Représenter l’interpolation entre profils et les surfaces d’eau.','Profils, axe SIG facultatif pour la vue redressée, Q et condition aval pour l’eau.','Construire, vérifier les états résolus ; utiliser le repli 2D et le ZIP si WebGL échoue.','Ce n’est ni un MNT mesuré ni un calcul 2D/3D des écoulements.'),
 'Éditeur de restauration': ('Atelier transversal','Modifier un seul profil par intervention paramétrique.','Largeurs, hauteurs, talus, rugosités.','Prévisualiser, valider, puis transférer explicitement si nécessaire.','N’affecte pas automatiquement le tronçon.'),
 'Diagnostic hydraulique': ('Manning et hauteur normale','Relier débit, aire, rayon hydraulique, rugosité et pente.','Q (m³/s), n (s/m^(1/3)), I (m/m), profil (m).','Vérifier n et I ; comparer à débit identique. Q = A R^(2/3) sqrt(I) / n pour une section homogène.','Hauteur normale : régime uniforme supposé, sans remous aval.'),
 'Tronçon V11': ('Profils et contrôle longitudinal','Assembler des sections dans le bon ordre et un référentiel commun.','PK (m), x et z (m), n, pente locale, avant/après.','Contrôler la pente calculée entre fonds, les écarts de PK et les limites des profils.','V11 calcule des hauteurs normales indépendantes ; V17 calcule les remous.'),
 'Lignes eau V12': ('Lignes d’eau classiques','Résoudre la conservation d’énergie par pas standards.','Q commun, cote aval ou hauteur normale, pertes de transition.','Vérifier le référentiel, calculer, examiner les résidus et les sections en échec.','1D, permanent et subcritique ; sans apports latéraux dans ce moteur.'),
 'Hydraulique V17': ('Conditions aux limites','Calculer les lignes d’eau avec options de charge cinétique et apports.','Q amont, cote aval (m) ou courbe Q/cote, Manning, α, apports (m³/s).','Hauteur normale si hypothèse uniforme défendable ; cote imposée si mesurée ; tarage dans le domaine observé.','Écoulement 1D permanent subcritique. Un résultat convergent n’est pas validé sur le terrain.'),
 'Hydrologie': ('Chroniques de débit','Décrire la distribution temporelle et la couverture des observations.','CSV date,Q (m³/s), station et période.','Vérifier lacunes et doublons, sélectionner la période, comparer sur les jours communs.','Le diagnostic actuel est local ; la chronique peut alimenter les seuils de connexion.'),
 'Hydromorphologie V13': ('Indicateurs physiques','Comparer diversité de profondeurs/vitesses, puissance et mobilité.','Hydraulique V11 ou V12, D16/D50/D84 (mm), seuil de Shields.','Identifier le moteur, vérifier granulométrie et comparer les mêmes scénarios.','Les plages hydrauliques ne prouvent pas la qualité écologique.'),
 'Sédiments V18': ('Capacité potentielle de transport','Comparer les lois de transport à partir des états V17.','D50 en mm, seuil de Shields adimensionnel, contrainte (Pa), granulométrie par section.','Recalculer V17 après modification, choisir une loi adaptée, contrôler mobilité et capacités.','Capacité potentielle ≠ flux mesuré ; pas de bilan dynamique du lit.'),
 'Sédiments et sensibilité': ('Mobilité locale','Examiner l’effet d’un paramètre à la fois sur les indicateurs locaux.','n, I, D50 (mm), seuil de Shields, scénario.','Choisir Avant ou Après puis faire varier un paramètre dans une plage plausible.','Diagnostic de section locale, non une prévision de transport réel.'),
 'Mesures de terrain': ('Mesures et validation','Comparer observations et calculs dans un même repère.','Q (m³/s), cote (m), dates, section, source et incertitude.','Vérifier la correspondance des mesures, examiner biais et résidus.','Éviter de valider avec les observations utilisées pour le calage.'),
 'Science V9': ('Calage et incertitudes','Tester la sensibilité aux hypothèses sur la section locale.','Plages n, pente, D50, nombre de tirages et graine.','Caler avec des mesures, réserver des données indépendantes ; examiner P05/P50/P95 et tirages exclus.','Les quantiles sont conditionnels aux lois choisies, non des garanties de prévision.'),
 'Validation V19': ('Références indépendantes','Comparer V17 à des solutions analytiques ou des résultats externes.','Sections, scénario, Q, cote, source et repère commun.','Lancer le banc numérique, importer les références, vérifier les appariements.','Le banc ne remplace ni HEC-RAS ni une validation terrain indépendante.'),
 'Évaluation V28': ('Bilan multicritère','Comparer les indicateurs au regard d’objectifs choisis par le praticien.','Q (m³/s), plages profondeur/vitesse, objectifs dans leurs unités.','Calculer avant/après, examiner les états résolus, fixer les objectifs pertinents puis actualiser.','Ne pas transformer les proxies physiques en note écologique arbitraire.'),
 'Contrôle qualité V14': ('Contrôle et traçabilité','Vérifier les prérequis, erreurs et limites avant interprétation.','Sources, référentiels, états des calculs et contrôles numériques.','Corriger les points bloquants, recalculer, vérifier les exports.','Un contrôle numérique positif ne constitue pas une certification métier.'),
 'Exports et sauvegarde': ('Sauvegarder et restituer','Conserver les données de travail et distinguer les périmètres exportés.','JSON (12 Mo max), rapports PDF, ZIP, CSV, Excel.','Sauvegarder régulièrement, préparer les exports compatibles, vérifier le scénario et la source.','Les résultats doivent être recalculés après réouverture ; les réglages en attente ne sont pas activés.'),
 'Documentation': ('Bibliothèque de méthodes','Accéder aux fiches par outil et aux hypothèses scientifiques.','Fiches, références et limites.','Lire la fiche associée au calcul, puis revenir à la page d’étude.','Les aides ne remplacent pas une expertise de terrain.'),
 'Mode historique V5.2': ('Mode historique','Conserver l’accès au modèle historique indépendant.','Paramètres et données propres à cette interface.','Utiliser à des fins de comparaison et sauvegarder séparément.','Les résultats ne sont pas automatiquement associés au projet actuel.'),
}

def fiche31(page):
    title,purpose,inputs,steps,limits=FICHES31[page]
    extra='\n\n'.join('## '+k+'\n'+v for k,v in lesson_sections32(page))
    return f'# {title} — FluvioRestore V{VERSION}\n\n## Objectif\n{purpose}\n\n## Données et unités\n{inputs}\n\n## Étapes\n{steps}\n\n## Limites et contrôle\n{limits}\n\n{extra}\n\n## Références générales\nManuel hydraulique HEC-RAS : https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/latest\n\nLes méthodes spécifiques et leurs références figurent dans Documentation du logiciel.\n'

def fiche_html31(page):
    from html import escape
    title,purpose,inputs,steps,limits=FICHES31[page]
    sections=[('Objectif',purpose),('Données et unités',inputs),('Procédure',steps),('Contrôles et limites',limits)]+lesson_sections32(page)
    body=''.join('<h2>'+escape(k)+'</h2><p>'+escape(v)+'</p>' for k,v in sections)
    return '<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+escape(title)+'</title><style>body{font-family:system-ui,sans-serif;max-width:760px;margin:40px auto;padding:24px;color:#17343b;line-height:1.6}header{border-bottom:4px solid #087ba5}h1,h2{color:#06464b}h2{font-size:1.15rem}a{color:#087ba5}@media print{body{margin:0;padding:0}}</style><header><p>FLUVIORESTORE | FICHE SCIENTIFIQUE · V'+escape(VERSION)+'</p><h1>'+escape(title)+'</h1></header>'+body+'<h2>Références</h2><p>Voir les méthodes spécifiques de la rubrique Documentation. <a href="https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/latest">Manuel hydraulique HEC-RAS</a>.</p><p>Fiche autonome imprimable ou enregistrable en PDF avec le navigateur. Outil exploratoire, validation de terrain nécessaire.</p></html>'

def resources31(st,go_to):
    st.subheader('Bibliothèque de fiches pratiques')
    labels={x[0]:x[1] for _,_,items in NAV16 for x in items}
    preferred=st.session_state.pop('fiche32preferred',None)
    if preferred in labels:st.session_state['fiche31select']=preferred
    selection=st.selectbox('Choisir un outil',list(FICHES31),format_func=lambda x:labels.get(x,x),key='fiche31select')
    st.caption('Fiche sélectionnée : '+labels.get(selection,selection))
    st.markdown(fiche31(selection));st.download_button('Télécharger cette fiche imprimable (HTML)',fiche_html31(selection),fiche_filename32(selection),'text/html',key='fiche31dl'+selection,on_click='ignore')
    st.button('Ouvrir l’outil associé',key='fiche31goto',on_click=go_to,args=(selection,))

def context31(st,p,page,go_to):
    state=st.session_state;tr=state.get('troncon11');net=state.get('network29');design=design23_current(state) if tr else None
    if page in LOCAL_HELP291:scope='Section locale indépendante'
    elif page=='Réseau V29':scope='Réseau géométrique · sans hydraulique couplée'
    elif page in REACH_HELP291 or page=='Territoire V22':scope='Tronçon longitudinal' if tr else 'Tronçon non défini'
    else:scope='Espace projet · plusieurs périmètres'
    with st.container(border=True):
        st.caption('Espace scientifique · FluvioRestore V'+VERSION+' · build '+build_id31()[:12])
        st.markdown('**'+p['nom']+'**')
        st.caption('Périmètre de cette page : '+scope)
        if tr and page not in LOCAL_HELP291 and page!='Réseau V29':
            sec=tr['sections'];gid=reach_geometry_id(tr);saved=state.get('config17saved');fresh=current28(state)
            st.caption(f"Modèle : {sec[-1]['pk_m']-sec[0]['pk_m']:.1f} m · {len(sec)} sections · Q global {p['Q']:g} m³/s")
            st.caption('Source : '+tr.get('source','Non documentée')+' · Référentiel : '+(tr.get('reference') or 'non renseigné')+' · '+('confirmé' if tr.get('aligned') else 'à confirmer'))
            st.caption('Avant / Après · '+chainage_notice32(page,state,design))
            status=bilan_status32(state)
            st.caption('État du bilan V28 : '+status)
            if page!='Évaluation V28' and not fresh:st.button('Accéder à la simulation du tronçon',key='context31run',on_click=go_to,args=('Évaluation V28',))
        if net and net.get('edges') and page!='Réseau V29':st.caption('Un réseau géométrique est également enregistré ; aucun résultat du tronçon ne lui est attribué.')
    if page in FICHES31 and (page not in HELP291 or page in ('Accueil','Assistant V16','Guide V20')):
        title,purpose,inputs,steps,limits=FICHES31[page]
        with st.expander('Fiche pratique · '+title,expanded=False):
            st.markdown('**Données et unités**');st.write(inputs);st.markdown('**Procédure**');st.write(steps);st.markdown('**Contrôle et limites**');st.write(limits)
            for k,v in lesson_sections32(page):st.markdown('**'+k+'**');st.write(v)
            st.download_button('Télécharger la fiche',fiche_html31(page),fiche_filename32(page),'text/html',key='fiche31current',on_click='ignore')
            if page!='Documentation':st.button('Toutes les fiches et références',key='fiche31library',on_click=go_to,args=('Documentation',))

def chainage_notice32(page,state,design):
    if page in ('Vue 3D V24','Reméandrage V23','Morphologie V25') and state.get('gis15'):
        return 'Chaînage SIG du corridor'+(' (axes avant/après distincts).' if design else ' (axe initial associé).')+' Le PK modèle reste indépendant.'
    if page in ('Annexes V26','Bilan sédimentaire V27','Évaluation V28') and design:
        return 'PK propres aux axes SIG avant et après du reméandrage ; ne pas assimiler au PK du modèle V17.'
    if page in ('Hydraulique V17','Sédiments V18','Tronçon V11','Lignes eau V12','Hydromorphologie V13'):
        return 'PK du modèle hydraulique, sans transfert SIG implicite.'
    return 'PK modèle pour les calculs monoaxes ; vérifier le chaînage propre à chaque outil.'


def profile_long31(tr,metrics,hyd):
    fig=go.Figure()
    for key,label,color in [('before','Avant','#087BA5'),('after','Après','#648D3D')]:
        seq=metrics[key];which='avant' if key=='before' else 'apres'
        fig.add_scatter(x=[x['pk_m'] for x in seq],y=[min(x[which].z) for x in seq],mode='lines+markers',name='Fond '+label,line=dict(color=color,dash='dot'))
        if hyd is not None:
            h=hyd[hyd['Scénario']==label];fig.add_scatter(x=h['PK (m)'],y=h['Cote eau (m)'],mode='lines+markers',name='Eau '+label,line=dict(color=color))
    fig.update_layout(xaxis_title='PK du scénario (m)',yaxis_title='Cote (m)',height=400);return fig


# V32 : exemples distincts par outil ; aucune valeur fictive n'est injectée automatiquement.
LESSONS32 = {
'Accueil': ('Sans levé, ouvrir l’exemple pédagogique : 400 m, 5 sections.','Au départ Avant et Après sont identiques.','Restaurer puis calculer au même Q ; aucune conclusion de terrain.','Sections du tronçon.'),
'Guide V20': ('Obtenir levés du fond et des berges, hydrologie, observations d’habitat et contraintes.','Comparer à Q = 5 m³/s, valeur fictive.','Contrôler provenance et repère avant interprétation.','Nouveau projet puis état initial.'),
'Assistant V16': ('Mesurer longueur sur l’axe, relever les profils aux ruptures de géométrie et renseigner le datum.','Exemple : 500 m, cinq sections, largeur 8 m, pente 0,1 % = 0,001 m/m.','Un aménagement de 50 m peut passer entre deux sections.','Vérifier les profils.'),
'Projet et topographie': ('Lever x de rive gauche vers rive droite en regardant l’aval ; relever aussi le fond immergé.','Exemple simplifié x = 0, 4, 8 m ; z = 102, 100, 102 m.','x croissant, référentiel commun ; déplacer le datum change les cotes, pas les profondeurs.','Diagnostic local ou transfert explicite.'),
'Territoire V22': ('Récupérer ou tracer un axe amont → aval ; contrôler le système de coordonnées dans le SIG.','Axe 463,3 m, PK du modèle 400 m : deux représentations distinctes.','Associer la carte n’étire pas automatiquement les distances hydrauliques.','Sections, reméandrage ou vue 3D.'),
'Cartographie V15': ('Relever les coordonnées et identifier les stations via HydroPortail, vérifier aire drainée et période.','Une station à 1 km peut appartenir à un autre affluent.','La proximité géographique ne justifie pas un transfert de débit.','Hydrologie et contrôle qualité.'),
'Réseau V29': ('Importer axes des chenaux, relever profils aux jonctions.','Quatre axes ; scinder un chenal ajoute un chenal et un nœud.','Les longueurs sont géométriques, aucun partage de Q calculé.','Associer les profils et exporter.'),
'Restauration V22': ('Levé des profils dans le même datum ; délimiter le lit mineur.','Abaisser fictivement le fond de P03 de 0,30 m.','Avant doit rester intact ; vérifier les sections voisines.','Atelier puis simulation.'),
'Morphologie V25': ('Choisir PK, emprise et amplitude selon levés et contraintes physiques.','Cas fictif : PK 250 m, emprise 150 m, amplitude 0,45 m sur 500 m.','Une seule section touchée : volume approximatif ; ajouter des profils, ne pas interpréter les décimales comme précision terrain.','Appliquer puis recalculer.'),
'Reméandrage V23': ('Tracer le projet selon les emprises, les berges, la pente et les obstacles.','463,3 m × 1,15 ≈ 532,8 m pour un allongement théorique de 15 %.','L’allongement ne démontre ni stabilité ni évolution spontanée.','Vue 3D puis V28 sur axes distincts.'),
'Annexes V26': ('Lever seuils et niveaux d’eau dans un même datum ; obtenir une chronique représentative.','Cote eau 101,2 m et seuil 101,0 m : charge positive 0,2 m.','Le franchissement n’établit ni débit réellement échangé ni durée de submersion.','Hydrologie puis V28.'),
'Bilan sédimentaire V27': ('Mesurer ou estimer flux solide, granulométrie, durée et stock mobilisable.','0,15 kg/s × 4 h × 3 600 s/h = 2 160 kg apportés.','Contrôler résidu, sorties et stock ; hydraulique figée.','Comparer scénarios et stock limite.'),
'Vue 3D V24': ('Utiliser profils appariés et axe SIG ; pour l’eau, condition aval justifiée.','Construire le terrain seul si V17 est à revalider.','La vue 2D et le ZIP restent accessibles sans WebGL ; aucune simulation hydraulique 3D.','Revalider V17 puis reconstruire la vue humide.'),
'Éditeur de restauration': ('Choisir le profil cible et un aménagement compatible avec ses dimensions.','Élargir fictivement le lit local de 1 m et comparer les surfaces.','Le profil local n’est pas le tronçon ; transfert explicite nécessaire.','Sections du tronçon puis V17.'),
'Diagnostic hydraulique': ('Estimer n selon matériaux, végétation et irrégularités ; mesurer pente et débit.','À aire et rayon fixés, passer n de 0,035 à 0,042 réduit Q de 16,7 %.','À Q fixé, le solveur recherche une autre hauteur : ne pas confondre.','V17 si remous.'),
'Tronçon V11': ('Importer PK et profils dans un datum commun ; densifier aux ruptures.','Fond 100 m puis 99,9 m à 100 m : pente 0,001.','V11 : hauteurs indépendantes, pas de propagation des remous.','V17 pour les lignes d’eau.'),
'Lignes eau V12': ('Obtenir Q et cote aval mesurée ou justifiée ; contrôler les pertes.','Sur pente faible, une cote aval relevée peut créer un remous.','Contrôler résidus et Froude ; V12 sans apport latéral.','V17 si apports ou tarage.'),
'Hydraulique V17': ('Mesurer cote aval au Q étudié ; pour tarage, couples Q/cote dans un même repère.','Cote 101,8 m dans un exemple fictif avec fond proche de 100 m ; ne pas recopier dans un autre repère.','Normal : hypothèse uniforme ; cote : mesure compatible ; tarage : interpolation dans le domaine. Alpha désactivé vaut 1.','Contrôler les états et exporter.'),
'Hydrologie': ('Télécharger débits journaliers de station représentative ; vérifier dates et unités.','5 jours valides sur 365 = 1,37 % de couverture.','Ne pas généraliser une fréquence annuelle ; jours manquants ≠ zéro.','V26 si relation station-tronçon justifiée.'),
'Hydromorphologie V13': ('Associer granulométrie, hydraulique compatible et observations de faciès.','Comparer la distribution de vitesses à Q constant.','Un changement de vitesse ne prouve pas à lui seul un gain écologique.','V18 ou objectifs V28.'),
'Sédiments V18': ('Mesurer D50 et distribution ; vérifier cohésion et domaine des lois.','D50 = 20 mm = 0,020 m dans une équation SI.','Capacité de charriage ≠ flux disponible ; ne pas additionner des lois alternatives.','V27 si flux et stock disponibles.'),
'Sédiments et sensibilité': ('Définir des plages de D50 ou Manning fondées sur mesures ou incertitudes.','Comparer 15, 20 et 25 mm à Q constant.','Changer un paramètre à la fois pour lire son effet.','Mesures puis analyse scientifique.'),
'Mesures de terrain': ('Associer date, section, Q, cote, incertitude et datum.','Calcul 101,25 m, observation 101,30 m : écart −0,05 m.','Réserver des mesures indépendantes pour la vérification.','Calage puis validation.'),
'Science V9': ('Choisir les plages selon les levés et incertitudes documentées.','200 tirages, graine 42 : exemple de reproductibilité, non nombre optimal.','P05/P50/P95 dépendent des distributions ; vérifier tirages invalides.','Rapport et validation indépendante.'),
'Validation V19': ('Importer référence analytique, modèle indépendant ou cotes mesurées aux mêmes Q, PK et datum.','Comparer erreur absolue et tolérance justifiée par la précision des mesures.','Le banc valide des situations numériques, non tout cours d’eau réel.','Contrôle qualité puis restitution.'),
'Évaluation V28': ('Choisir les objectifs selon diagnostic, espèces et usages ; renseigner unités.','Objectif fictif : vitesse moyenne Après au maximum 1,2 m/s.','Sans objectif, les compteurs ne sont pas des zéros de performance. Non évaluable ≠ échec.','Rapport ou approfondissement.'),
'Contrôle qualité V14': ('Recenser sources, repères, limites du solveur et observations de validation.','Changer Q après calcul invalide les résultats précédents.','Corriger les prérequis, recalculer, vérifier les exports.','Rapports et sauvegarde.'),
'Exports et sauvegarde': ('Sauvegarder JSON et identifier le périmètre de chaque fichier.','12 000 000 octets : limite métier JSON.','Le JSON conserve les hypothèses, pas la validité automatique des anciens résultats.','Rouvrir, contrôler provenance, recalculer.'),
'Documentation': ('Choisir la fiche de l’outil courant ; vérifier titre et unités.','La fiche Morphologie doit ouvrir l’atelier correspondant.','Les exemples fictifs ne sont pas des valeurs recommandées pour un site réel.','Ouvrir l’outil associé.'),
'Mode historique V5.2': ('Utiliser un jeu séparé et identifiable pour la comparaison historique.','Comparer un même profil et un même Q au moteur actuel.','Les résultats restent indépendants.','Retour au parcours courant V32.'),
}


def fiche_filename32(page):
    import unicodedata,re
    slug=re.sub(r'[^a-z0-9]+','_',unicodedata.normalize('NFKD',page).encode('ascii','ignore').decode().lower()).strip('_')
    return 'fluviorestore_v32_'+slug+'.html'


def lesson_sections32(page):
    return list(zip(('Comment obtenir et choisir les données','Exemple fictif commenté','Interpréter et contrôler','Étape suivante'),LESSONS32[page]))


if __name__=='__main__':
    run_workspace291()
