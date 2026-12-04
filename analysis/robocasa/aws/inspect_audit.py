from argparse import ArgumentParser
import json
from pathlib import Path
from collections import defaultdict

parser = ArgumentParser(description="Summarize the JSON produced by audit_runs.")
parser.add_argument("audit", type=Path)
audit = json.loads(parser.parse_args().audit.read_text())
runs=audit['runs']
print('Runs:',len(runs),'matched pairs:',len(audit['pairs']))

for n,r in sorted(runs.items(),key=lambda q:(q[1]['dataset'],q[1]['arch'],str(q[1].get('window')),str(q[1].get('stride')))):
    if r.get('incomplete'):
        print(n,'incomplete')
        continue
    m=r['metrics']
    h=r['history']
    print(f"{r['dataset']:8} {r['arch']:18} w={str(r['window']):4} s={str(r['stride']):4} "
          f"F1={100*m['macro_f1']:.2f} acc={100*m['accuracy']:.2f} "
          f"n={m['windows']:6d} train={r['manifest']['train']:6d} "
          f"seed={r['training'].get('seed')} epoch_best={int(h['peaked_f1']['epoch'])} "
          f"train_acc={h['peaked_f1']['train_accuracy']:.3f} val_acc={h['peaked_f1']['val_accuracy']:.3f} "
          f"val_loss={h['peaked_f1']['val_loss']:.3f}->{h['final']['val_loss']:.3f} "
          f"loss_aft_peak={r['val_loss_peak_after_best']:.3f} {n}")
    if r['window'] is None or r['stride'] is None:
        print('TIMING',r['timing'])
print('\nFixed-window and cross-architecture comparisons')
for pp in audit['pairs']:
    a,b=pp['a'],pp['b']
    aa,bb=runs[a],runs[b]
    if aa['arch']==bb['arch'] and aa['window']!=bb['window']:
        continue
    am,bm=pp['metrics_a'],pp['metrics_b']
    offsets=[am['windows'], bm['windows'],aa['metrics']['windows'],bb['metrics']['windows']]
    print(a,b,
          f"matched={pp['matched_episodes']} eps, n={offsets}, "
          f"F1={100*am['macro_f1']:.2f}->{100*bm['macro_f1']:.2f}, acc={100*am['accuracy']:.2f}->{100*bm['accuracy']:.2f}, "
          f"delta F1={100*pp['diff_macro_f1']:+.2f} | same params={aa['training']==bb['training'] and aa['model']==bb['model']}")
print('\nTraining parameter groups')
settings=defaultdict(list)
for name,r in runs.items():
    if r.get('incomplete'):
        continue
    settings[json.dumps({'model':r['model'],'training':r['training']},sort_keys=True)].append(name)
for key,names in settings.items():
    print(len(names),','.join(names),key)
