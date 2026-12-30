import json
from pathlib import Path
for t in 'imdb yelp davidson hatexplain youtube sms'.split():
    try: r=json.load(open(Path(__file__).resolve().parent/f'out/out_{t}.json'))
    except Exception as e: print(t,e); continue
    print(f"\n## {t} n={r['n']} d={r['d']} pol={r['npol']} declared={r['declared']} null_changed={r['null_changed']}")
    for k,c in r['cond'].items():
        print(f" [{k}] top10={c['top10']} rho={c['rho']:.3f} polshare={c['polshare'][0]:.3f}->{c['polshare'][1]:.3f} ci={[round(x,3) for x in c['polshare_diff_ci']]} changed={c['changed']}(pol {c['changed_policy']}) big={c['big']}(pol {c['big_policy']})")
        for m,s in c.get('split',{}).items(): print(f"    {m}: gold-gold {s['gold']:.3f} gold-ann {s['ann']:.3f} diff {s['diff']:.3f} {[round(x,3) for x in s['ci']]}")
        if t in('imdb','yelp'): print('    ',[(m['w'],m['pol'],m['share'],m['rank']) for m in c['movers']])
