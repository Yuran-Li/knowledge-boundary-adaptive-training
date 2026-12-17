from paths import *
def main():
    rows=[]
    for f in sorted((D/'formal').glob('*/batches/*/metrics.json')):
        arm=f.parents[2].name;m=js(f); grades=[g for gf in f.parent.glob('grades-*.json') for g in js(gf)]
        assert len(grades)==64
        rows.append(dict(arm=arm,round=m['round'],batch=m['batch'],all_draws=64,parseable=sum(g['grade'] in ('correct','incorrect') for g in grades),tokens=m['generated_tokens']))
    d=pd.DataFrame(rows).groupby(['arm','round']).sum(numeric_only=True);d['parse_rate']=d.parseable/d.all_draws;d['mean_length']=d.tokens/d.all_draws;d.drop(columns='batch').to_csv(A/'training_completion.csv')
if __name__=='__main__':main()
