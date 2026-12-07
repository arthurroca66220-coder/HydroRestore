from app import validation, topo_tests, v6_tests
import pandas as pd
if __name__=='__main__':
    d=pd.concat([x()[['Test','Réussi']] for x in [validation,topo_tests,v6_tests]],ignore_index=True)
    print(d.to_string(index=False)); print(f'{d.Réussi.sum()}/{len(d)} tests réussis'); assert d.Réussi.all()
