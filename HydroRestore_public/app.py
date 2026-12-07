from hydrorestore_core import *

NAV16=[
 ('Projet','folder_open',[('Accueil','Tableau de bord','home',True),('Guide V20','Guide de démarrage','menu_book',True),('Assistant V16','Nouveau projet','add',True),('Projet et topographie','Données & topographie','terrain',True),('Cartographie V15','Cartographie SIG','map',False)]),
 ('Restauration','edit',[('Éditeur de restauration','Atelier de restauration','edit',True)]),
 ('Modélisation','water',[('Diagnostic hydraulique','Hydraulique locale','water',True),('Tronçon V11','Tronçon fluvial','route',True),('Lignes eau V12','Lignes d’eau','show_chart',False),('Hydraulique V17','Hydraulique avancée','water',False),('Hydrologie','Hydrologie','monitoring',True),('Hydromorphologie V13','Hydromorphologie','landscape',False),('Sédiments V18','Transport sédimentaire','layers',False),('Sédiments et sensibilité','Sédiments & sensibilité','layers',False)]),
 ('Validation','science',[('Mesures de terrain','Mesures de terrain','straighten',False),('Science V9','Analyse scientifique','science',False),('Validation V19','Validation scientifique','science',False),('Contrôle qualité V14','Contrôle qualité','fact_check',True)]),
 ('Restitution','description',[('Exports et sauvegarde','Rapports & sauvegarde','download',True),('Documentation','Documentation','menu_book',True),('Mode historique V5.2','Mode historique V5.2','history',False)])]


EN20={'Projet':'Project','Restauration':'Restoration','Modélisation':'Modelling','Validation':'Validation','Restitution':'Reports & help','Tableau de bord':'Dashboard','Guide de démarrage':'Getting started','Nouveau projet':'New project','Données & topographie':'Data & topography','Cartographie SIG':'GIS mapping','Atelier de restauration':'Restoration editor','Hydraulique locale':'Local hydraulics','Tronçon fluvial':'River reach','Lignes d’eau':'Water surface profiles','Hydraulique avancée':'Advanced hydraulics','Hydrologie':'Hydrology','Hydromorphologie':'Hydromorphology','Transport sédimentaire':'Sediment transport','Sédiments & sensibilité':'Sediment & sensitivity','Mesures de terrain':'Field observations','Analyse scientifique':'Scientific analysis','Validation scientifique':'Scientific validation','Contrôle qualité':'Quality checks','Rapports & sauvegarde':'Reports & save','Documentation':'Documentation','Mode historique':'Legacy mode'}


def navigation16(st,page,go_to):
    language=st.sidebar.radio('Langue / Language',['Français','English'],horizontal=True,key='fr20_language')
    en=language=='English'
    st.sidebar.caption('WORKSPACE' if en else 'ESPACE DE TRAVAIL')
    mode=st.sidebar.radio('Mode' if en else 'Mode d’utilisation',['Débutant','Expert'],format_func=lambda x:'Beginner' if en and x=='Débutant' else x,horizontal=True,key='hr16_mode',index=0)
    st.sidebar.caption('English navigation and guide; detailed scientific tools remain in French.' if en else 'Expert : tous les modules. Le mode débutant simplifie uniquement la navigation.')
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
    if messages:st.warning('À recalculer : '+', '.join(messages)+'. Les paramètres du projet ont changé.')

def workspace():
    import streamlit as st
    st.set_page_config(page_title='FluvioRestore – Restauration écologique des cours d’eau',page_icon='🌿',layout='wide',menu_items={'About':'FluvioRestore V20 | Arthur ROCA | Outil exploratoire de restauration écologique des cours d’eau. Validation terrain nécessaire.'})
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
    st.markdown('<div class="hrhero"><svg width="42" height="42" viewBox="0 0 50 50" aria-hidden="true"><path d="M6 4 C42 -2 48 17 26 24 S1 39 44 47" fill="none" stroke="#77d7cb" stroke-width="6" stroke-linecap="round"/><path d="M10 19 Q0 6 6 3 Q19 5 10 19 M33 37 Q45 23 49 29 Q47 42 33 37" fill="#aed5a5"/></svg><div><div class="hrbrand">FluvioRestore</div><div class="hrsub">Comprendre, modéliser et restaurer les cours d’eau</div></div><span class="hrversion">V20.0</span></div>',unsafe_allow_html=True)
    if 'hr_page' not in st.session_state:st.session_state.hr_page='Accueil'
    def go_to(target):st.session_state.hr_page=target
    page=st.session_state.hr_page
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
    if page not in ('Accueil','Assistant V16','Guide V20'):
        stale_notice16(st,p,page)
    if page=='Guide V20':
        guide20(st,go_to)
    elif page=='Assistant V16':
        wizard16(st,p)
    elif page=='Accueil':
        welcome20(st,go_to)
        st.markdown('<div class="hrsection">Tableau de bord / Dashboard</div>' if st.session_state.get('fr20_language')=='English' else '<div class="hrsection">Tableau de bord</div>',unsafe_allow_html=True)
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
            if st.button('Préparer le diagnostic PDF',key='dashprepare16',type='primary',width='stretch',icon=':material/download:'):
                with st.spinner('Préparation du rapport…'):st.session_state['dashpdf16']=(scientific_signature(p),report_pdf(p,df))
            saved_pdf=st.session_state.get('dashpdf16')
            if saved_pdf and saved_pdf[0]==scientific_signature(p):st.download_button('Télécharger le diagnostic PDF',saved_pdf[1],'diagnostic_fluviorestore.pdf','application/pdf',key='dashboardpdf61',on_click='ignore')
        st.button('Créer un nouveau projet avec l’assistant',icon=':material/add:',on_click=go_to,args=('Assistant V16',),key='wizardhome16')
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
            fig=go.Figure(go.Scatter(x=d.date,y=d.Q,name='Débit',line=dict(color='#087f85')));fig.update_layout(yaxis_title='Q (m³/s)',height=300);st.plotly_chart(fig,width='stretch')
            qs=np.sort(d.Q.to_numpy())[::-1];fig=go.Figure(go.Scatter(x=100*np.arange(1,len(qs)+1)/(len(qs)+1),y=qs,line=dict(color='#087f85')));fig.update_layout(xaxis_title='Fréquence de dépassement empirique (%)',yaxis_title='Débit (m³/s)',height=300);st.plotly_chart(fig,width='stretch')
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
        st.download_button('Sauvegarder le projet JSON complet',workspace_bytes(p,st.session_state),'fluviorestore_projet.json','application/json');st.caption('Profils, paramètres, variantes, brouillon et journal, métadonnées, tronçon multi-sections, réglages longitudinaux V14 et dernière chronique chargée. Les analyses doivent être recalculées après ouverture. Ne pas partager de données confidentielles.')
        f=guarded_upload16(st,'Ouvrir un projet JSON',type='json')
        if f and st.button('Charger le projet'):
            try:
                loaded,state=read_workspace(f.getvalue())
                for k in ['variants9','variantsbase9','editor7','rawhyd10','metadata10','hyd6','hydresult6','hydreport9','cal9','mc9','calreport10','mcreport10','troncon11','tr11result','gvf12result','hm13result','hm13grainsettings','gvf14config','hm14config','gis15','gis15stations','config17saved','result17','config18saved','result18','reference19saved','result19','benchmark19','report20','zip20','dashpdf16','png16','localexports16_data']:st.session_state.pop(k,None)
                st.session_state.update(state);st.session_state.project6=loaded;st.session_state.rev6+=1;st.rerun()
            except Exception as e:st.error('Projet invalide : '+str(e))
        st.subheader('Exporter les résultats du projet courant')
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
    elif page=='Contrôle qualité V14':
        quality_page14(st,p)
    elif page=='Documentation':
        st.header('Méthodes, validation et guide utilisateur');st.write(LIMITS)
        st.markdown('**V20 :** nouvelle identité FluvioRestore, accueil public, navigation et guide français/anglais, exemples, confidentialité et téléchargements persistants dans la session. Les modules scientifiques détaillés restent en français. Anciennes sauvegardes HydroRestore compatibles.')
        st.button('Ouvrir le guide de démarrage',key='docguide20',on_click=go_to,args=('Guide V20',))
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
            tests=all_tests20();st.metric('Tests réussis',f'{tests.Réussi.sum()}/{len(tests)}');st.dataframe(tests,width='stretch',hide_index=True)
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
    saved=state.get('config17saved');cfg=saved[1] if saved and saved[0]==gid else config17(ss,{'mode':'cote','stage':suggest})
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
        weighted=st.checkbox('Calculer le coefficient de Coriolis alpha',value=cfg['weighted']);factor=st.number_input('Multiplicateur commun de Manning',.2,3.,float(cfg['factor']),step=.05)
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
    result=state.get('result17')
    if not result or result[0]!=signature17(data,p,result[1]):st.info('Lancer le calcul avec les paramètres actuels.');return
    rows=result[2];cfg=result[1];st.caption('Résultats des derniers réglages validés ; toute modification du formulaire doit être recalculée.')
    q=st.selectbox('Débit amont à afficher',list(rows.Q_amont.unique()),key='qshow17'+key);r=rows[rows.Q_amont==q];valid=r['État']=='OK';c=st.columns(3);c[0].metric('Sections résolues',f'{valid.sum()}/{len(r)}');c[1].metric('Alpha maximal',f'{r.Alpha.max():.3f}' if valid.any() else '—');c[2].metric('Débit aval (m³/s)',f'{r["Débit (m³/s)"].max():.2f}')
    if not valid.all():st.warning('Solution partielle : les sections non résolues sont signalées ; aucune interpolation à travers ces échecs.')
    st.plotly_chart(gvf_figure(r),width='stretch');fig=make_subplots(rows=2,cols=2,subplot_titles=['Coefficient alpha','Débit','Froude global','Vitesse moyenne'])
    for name,color in COLORS.items():
        v=r[r['Scénario']==name]
        for j,k in enumerate(['Alpha','Débit (m³/s)','Froude global','Vitesse (m/s)']):fig.add_scatter(x=v['PK (m)'],y=v[k],name=name,legendgroup=name,showlegend=j==0,line=dict(color=color),mode='lines+markers',row=j//2+1,col=j%2+1)
    fig.update_xaxes(title_text='PK (m)');fig.update_layout(height=490);st.plotly_chart(fig,width='stretch')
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
    ss=validate_troncon(data['sections']);gid=reach_geometry_id(data);key=gid[:12]+str(rev);saved=state.get('config18saved');g,r=(saved[1],saved[2]) if saved and saved[0]==gid else (sed18_defaults(ss,p),(.2,1.5,.2,1.))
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
                c=pd.read_csv(f,sep=None,engine='python');d=sediment_curve18(c);st.write({k:round(float(v),3) for k,v in zip(HM_GRAINS,d)});fig=go.Figure(go.Scatter(x=c.diametre_mm,y=c.passant_pct,mode='lines+markers'));fig.update_layout(xaxis_type='log',xaxis_title='Diamètre (mm)',yaxis_title='Passant cumulé (%)',height=280);st.plotly_chart(fig,width='stretch')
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
        st.plotly_chart(hm_figure(d,['Shields D50 / seuil','Contrainte granulaire (Pa)','Puissance spécifique (W/m²)']),width='stretch')
        fig=go.Figure()
        for (law,sc),_ in d[ok].groupby(['Loi','Scénario']):
            a=d[d.Scénario==sc].sort_values('PK (m)');fig.add_scatter(x=a['PK (m)'],y=a['Capacité (kg/s)'].where(a.Loi.eq(law)&a['État transport'].eq('OK')),name=f'{sc} · {law}',mode='markers',connectgaps=False)
        fig.update_layout(xaxis_title='PK (m)',yaxis_title='Capacité potentielle (kg/s)',height=380);st.plotly_chart(fig,width='stretch');st.caption('Lois et types de charge distincts ; ne pas sommer les capacités entre sections ou comparer charriage et charge totale.')
        st.dataframe(d[['Section','Scénario','Loi','Type de charge','État','État transport','Capacité (kg/s)','Shields D16 / seuil','Shields D50 / seuil','Shields D84 / seuil']].round(5),hide_index=True,width='stretch')
    with tabs[1]:
        st.caption('Premier débit amont testé atteignant le seuil, pas un débit critique exact. Les apports latéraux restent ceux du calcul V17.')
        st.dataframe(sed18_thresholds(rows),hide_index=True,width='stretch')
        sec=st.selectbox('Section à examiner',[x['section'] for x in ss],key='sedsec18'+key);fig=go.Figure()
        for name,color in COLORS.items():
            a=rows[(rows.Section==sec)&(rows.Scénario==name)].sort_values('Q_amont');fig.add_scatter(x=a.Q_amont,y=a['Shields D50 / seuil'],mode='lines+markers',name=name,line=dict(color=color),connectgaps=False)
        fig.add_hline(y=1,line_dash='dot');fig.update_layout(xaxis_title='Q amont (m³/s)',yaxis_title='Shields D50 / seuil',height=340);st.plotly_chart(fig,width='stretch')
    with tabs[2]:
        st.subheader('Gradients longitudinaux de capacité');st.dataframe(sed18_gradients(d).round(6),hide_index=True,width='stretch');st.caption('Capacité aval moins capacité amont ; ce gradient ne prédit pas l’érosion ou le dépôt effectif. Pas de bilan sédimentaire réel sans flux entrants et sortants mesurés ou modélisés.')
        st.subheader('Comparaison multicritère avant/après');st.dataframe(sed18_paired(d).round(5),hide_index=True,width='stretch');st.caption('Pas de score global : interpréter les écarts selon les objectifs du projet.')
    with tabs[3]:
        st.plotly_chart(hm_figure(d,['Débit majeur (%)','Surface dans les plages (%)','CV vitesse panneaux']),width='stretch')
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
            fig.update_layout(xaxis_title='PK (m)',yaxis_title='FluvioRestore − référence (mm)');st.plotly_chart(fig,use_container_width=True,key='bench19plot')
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
                    fig=go.Figure(go.Scatter(x=paired.cote_m,y=paired.modele_m,mode='markers',text=paired.section,name='Contrôles'));lo=min(paired.cote_m.min(),paired.modele_m.min());hi=max(paired.cote_m.max(),paired.modele_m.max());fig.add_scatter(x=[lo,hi],y=[lo,hi],mode='lines',name='Identité');fig.update_layout(xaxis_title='Référence (m)',yaxis_title='FluvioRestore (m)');st.plotly_chart(fig,use_container_width=True,key='compare19plot')
                st.download_button('Exporter la comparaison Excel',validation_excel19(saved),'validation_v19.xlsx',on_click='ignore');st.download_button('Exporter les appariements CSV',rows.to_csv(index=False),'appariements_v19.csv',on_click='ignore')
            elif state.get('result19'):st.warning('Comparaison obsolète : relancer le calcul.')
    with tab3:
        st.markdown('''**Protocole reproductible**\n\n1. Relever les profils en travers et la bathymétrie dans un référentiel commun ; préciser la date et les incertitudes.\n2. Documenter les débits (Hub’Eau, jaugeages, affluents) et les cotes observées simultanées.\n3. Définir les conditions aval et les rugosités ; réserver des points indépendants du calage.\n4. Dans HEC-RAS, construire le même tronçon 1D permanent fluvial, avec les mêmes distances, paramètres et conditions limites ; choisir la moyenne arithmétique des pentes de frottement si compatible.\n5. Exporter les cotes d’eau par section et débit et compléter le modèle CSV. Écarter les états non convergés.\n6. Comparer les résidus, le biais, la MAE, la RMSE et la couverture ; discuter les incertitudes et les écarts. Ne pas présenter une comparaison intermodèle comme une validation terrain.\n\n**Cas de terrain :** à définir selon les profils, les cotes et les débits réellement disponibles. Un MNT terrestre ne suffit pas à reconstruire la bathymétrie.''')
        st.markdown('[USACE — méthode des pas standards]('+VALID19_REF+')')



def welcome20(st,go_to):
    en=st.session_state.get('fr20_language')=='English'
    st.title('Ecological river restoration' if en else 'Restauration écologique des cours d’eau')
    st.write('FluvioRestore is an exploratory tool for river restoration, 1D hydraulics, hydrology, sediment mobility, GIS and scenario comparison.' if en else 'FluvioRestore est un outil de prédiagnostic pour la restauration écologique et hydromorphologique des cours d’eau : hydraulique 1D, hydrologie, sédiments, cartographie SIG et comparaison de scénarios.')
    st.caption('Arthur ROCA · Master 2 Sciences de l’eau · V20.0 · '+('Public release candidate' if en else 'Version candidate à la diffusion publique'))
    st.info('Exploratory modelling, not an engineering or ecological assessment. Field validation is still required.' if en else 'Modélisation exploratoire : les résultats ne remplacent ni une étude hydraulique réglementaire, ni un diagnostic écologique de terrain. La validation indépendante sur données réelles reste à réaliser.')
    st.button('Getting started' if en else 'Guide de démarrage et exemples',key='homeguide20',on_click=go_to,args=('Guide V20',),type='primary')


def guide20(st,go_to):
    en=st.session_state.get('fr20_language')=='English'
    st.header('Getting started' if en else 'Guide de démarrage')
    st.caption('English guide and navigation; detailed tools, tables and exports are currently in French.' if en else 'FluvioRestore V20 — anciennement HydroRestore. Les fichiers JSON historiques restent compatibles.')
    if en:
        st.markdown("""**1. Create a project.** Choose a single cross-section or a multi-section reach. Generated profiles are synthetic. Replace them with surveys and bathymetry.

**2. Define restoration scenarios.** Use the restoration editor to adjust geometry. Confirm a common vertical datum and units (m, m³/s, mm).

**3. Configure the reach.** Enter section chainages increasing downstream; use GIS mapping if coordinates are available. Switch to Expert mode for advanced tools.

**4. Model.** Set upstream flow, roughness and downstream boundary conditions in Advanced hydraulics. Run sediment transport after hydraulics. Check warnings and excluded states.

**5. Validate and export.** Compare against independent measurements, review quality checks and save the complete JSON project. Recompute after reopening.""")
    else:
        st.markdown("""**1. Créer le projet.** Choisir une section unique ou un tronçon. Les géométries générées sont fictives : les remplacer par des levés incluant la bathymétrie.

**2. Concevoir la restauration.** Modifier le profil dans l’atelier ; confirmer les repères communs et les unités (m, m³/s, mm).

**3. Configurer le tronçon.** Renseigner les PK croissants vers l’aval et les positions SIG si disponibles. Activer le mode Expert pour les modules avancés.

**4. Calculer.** Définir Q amont, les rugosités et la condition aval dans Hydraulique avancée. Calculer ensuite le transport sédimentaire. Examiner les avertissements et les états exclus.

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
    st.markdown('[Streamlit – Privacy policy](https://streamlit.io/privacy-policy) · [Hub’Eau](https://hubeau.eaufrance.fr/) · [IGN](https://www.ign.fr/)')
    st.subheader('Scientific limitations and feedback' if en else 'Limites scientifiques et retours')
    st.write('Steady 1D flow, potential sediment transport, no prediction of bed evolution or ecological response. Report a reproducible issue without confidential inputs.' if en else 'Écoulement 1D permanent, transport solide potentiel, sans prédiction d’évolution du fond ni de réponse biologique. Signaler les anomalies avec un exemple reproductible non confidentiel.')
    st.markdown('[GitHub – signaler une anomalie / report an issue](https://github.com/arthurroca66220-coder/HydroRestore/issues)')
    st.button('Scientific documentation' if en else 'Documentation scientifique',key='guidedoc20',on_click=go_to,args=('Documentation',))
    st.caption('FluvioRestore · Arthur ROCA. Conditions de réutilisation à préciser par l’auteur / reuse terms to be confirmed by the author.')

if __name__=='__main__':
    workspace()
