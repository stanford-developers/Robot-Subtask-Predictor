"""Build report-ready tables and figures exclusively from completed run artifacts."""
import os
os.environ.setdefault('MPLCONFIGDIR',os.path.join(os.environ.get('TEMP','.'),'cs230-matplotlib'))
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/visual_context'
LABELS={'majority':'Majority','elapsed_time':'Elapsed time','visual_T1':'GRU T=1',
        'visual_T10':'GRU T=10','visual_T100':'GRU T=100'}
ORDER=list(LABELS)
COLORS=['#777777','#b77800','#0072b2','#009e73','#cc79a7']


def save(fig,name):
    fig.savefig(OUT/'figures'/f'{name}.png',dpi=300,bbox_inches='tight')
    vector=OUT/'figures'/f'{name}.svg'
    fig.savefig(vector,bbox_inches='tight')
    # Matplotlib emits trailing blanks in multiline SVG path data. Newlines
    # already delimit those tokens, so stripping line tails preserves rendering.
    vector.write_text('\n'.join(line.rstrip() for line in vector.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
    plt.close(fig)


def main():
    if not (OUT/'completion.json').exists():
        raise RuntimeError('Refusing to report incomplete experiments')
    (OUT/'figures').mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','axes.labelsize':8,'legend.fontsize':7})
    comparison=pd.read_csv(OUT/'comparison.csv')
    primary=comparison.loc[(comparison.seed==42)|comparison.seed.isna()].copy()
    test=primary.loc[primary.split=='test']
    table=test.pivot(index='model',columns='region',values=['accuracy','macro_f1','support']).reindex(ORDER)
    table.to_csv(OUT/'primary_test_table.csv')
    headings=['Model','Overall accuracy','Overall macro-F1','Near accuracy','Near macro-F1',
              'Away accuracy','Away macro-F1','Before accuracy','After accuracy']
    markdown=['| '+' | '.join(headings)+' |','| '+' | '.join(['---']*len(headings))+' |']
    columns=[('accuracy','all'),('macro_f1','all'),('accuracy','within_1s'),('macro_f1','within_1s'),
             ('accuracy','outside_1s'),('macro_f1','outside_1s'),('accuracy','before_1s'),('accuracy','after_1s')]
    for name in ORDER:
        markdown.append('| '+' | '.join([LABELS[name]]+[f'{table.loc[name,column]:.4f}' for column in columns])+' |')
    (OUT/'primary_test_table.md').write_text('\n'.join(markdown)+'\n')
    regions=['all','within_1s','outside_1s']
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.8),sharey=True)
    for ax,metric in zip(axes,['accuracy','macro_f1']):
        for i,name in enumerate(ORDER):
            scores=test.loc[test.model==name].set_index('region').loc[regions,metric]
            ax.bar(np.arange(3)+(i-2)*.15,scores,width=.15,color=COLORS[i],label=LABELS[name])
        ax.set(xticks=np.arange(3),xticklabels=['Overall','Near\ntransition','Away'],ylim=(0,1.03),
               ylabel='Accuracy' if metric=='accuracy' else 'Macro-F1')
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1),ncol=5,frameon=False,
               columnspacing=.9,handlelength=1.4,handletextpad=.4)
    fig.tight_layout(rect=(0,0,1,.88));save(fig,'primary_comparison')
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.6),sharey=True)
    for ax,metric in zip(axes,['accuracy','macro_f1']):
        for i,name in enumerate(ORDER):
            scores=test.loc[test.model==name].set_index('region').loc[['before_1s','after_1s'],metric]
            ax.plot([0,1],scores,marker='o',markersize=3,color=COLORS[i],label=LABELS[name])
        ax.set(xticks=[0,1],xticklabels=['Before\n[-1, 0) s','After\n[0, +1] s'],ylim=(0,1.03),
               ylabel='Accuracy' if metric=='accuracy' else 'Macro-F1')
        if metric=='macro_f1':
            ax.axhline(2/3,color='#999999',linestyle=':',linewidth=.8)
            ax.set_title('Fixed 3-class F1: ceiling = 2/3 here',fontsize=8)
        ax.grid(axis='y',alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1),ncol=5,frameon=False,
               columnspacing=.9,handlelength=1.4,handletextpad=.4)
    fig.tight_layout(rect=(0,0,1,.84));save(fig,'before_after')
    # Before includes -1s, after includes zero and +1s; labels above are abbreviated.
    index=json.loads((OUT/'experiment_index.json').read_text())
    for row in index:
        window=int(row['model'].split('T')[1]);seed=row['seed'];tag=f'seed{seed}_T{window}'
        history=pd.read_csv(OUT/tag/'history.csv')
        fig,axes=plt.subplots(1,2,figsize=(6.8,2.2))
        for ax,metric in zip(axes,['loss','macro_f1']):
            for split,color in [('train','#0072b2'),('val','#d55e00')]:
                ax.plot(history.epoch,history[f'{split}_{metric}'],label=split,color=color)
            ax.axvline(row['selected_epoch'],color='#777777',linestyle='--',linewidth=.8)
            ax.set(xlabel='Epoch',ylabel='Weighted cross-entropy' if metric=='loss' else 'Macro-F1')
            ax.legend(frameon=False)
        fig.suptitle(f'GRU T={window}, seed={seed}; dashed line = selected epoch',fontsize=8)
        fig.tight_layout();save(fig,f'{tag}_learning')
        if seed==42:
            fig,axes=plt.subplots(1,2,figsize=(5.8,2.6))
            for ax,region in zip(axes,['all','within_1s']):
                cm=pd.read_csv(OUT/tag/f'test_{region}_confusion.csv',index_col=0).to_numpy()
                normalized=cm/np.maximum(1,cm.sum(axis=1,keepdims=True))
                ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
                for a in range(3):
                    for b in range(3):
                        ax.text(b,a,str(cm[a,b]),ha='center',va='center',color='white' if normalized[a,b]>.5 else 'black')
                ax.set(xticks=range(3),yticks=range(3),xticklabels=['Pick','Place','Press'],
                       yticklabels=['Pick','Place','Press'],xlabel='Predicted',ylabel='Actual',
                       title='Overall' if region=='all' else 'Within 1 second')
            fig.suptitle(f'GRU T={window}: test confusion counts (row-normalized colors)',fontsize=8)
            fig.tight_layout();save(fig,f'{tag}_confusion')
    seeds=pd.read_csv(OUT/'seed_summary.csv')
    def records(frame):
        return [{k:None if pd.isna(v) else v for k,v in row.items()} for row in frame.to_dict('records')]
    payload=dict(primary_seed=42,primary_results=records(primary),seed_results=records(seeds),
                 standard_deviation='sample SD (ddof=1), training-seed variation with fixed kitchens; not a confidence interval')
    (OUT/'aggregate_results.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    training=[]
    for row in index:
        window=int(row['model'].split('T')[1]);tag=f"seed{row['seed']}_T{window}"
        history=pd.read_csv(OUT/tag/'history.csv')
        training.append(dict(seed=row['seed'],window_frames=window,epochs_completed=len(history),
                             selected_epoch=row['selected_epoch'],training_seconds=row['training_seconds'],
                             checkpoint=row['checkpoint']))
    pd.DataFrame(training).sort_values(['seed','window_frames']).to_csv(OUT/'training_summary.csv',index=False)
    if seeds.seeds.min()>1:
        fig,axes=plt.subplots(1,2,figsize=(6.8,2.5))
        for ax,metric in zip(axes,['accuracy','macro_f1']):
            for region,color in zip(['all','within_1s','outside_1s'],['#777777','#d55e00','#0072b2']):
                rows=seeds.loc[(seeds.split=='test')&(seeds.region==region)].set_index('model').loc[ORDER[2:]]
                ax.errorbar([.05,.5,5],rows[f'{metric}_mean'],yerr=rows[f'{metric}_std'],
                            marker='o',markersize=3,capsize=3,
                            label={'all':'Overall','within_1s':'Near transition','outside_1s':'Away'}[region],color=color)
            ax.set(xscale='log',xticks=[.05,.5,5],xticklabels=['0.05','0.5','5'],xlabel='History (seconds)',
                   ylabel='Accuracy' if metric=='accuracy' else 'Macro-F1',ylim=(0,1.03))
            ax.legend(frameon=False)
        fig.suptitle('Mean +/- sample SD across training seeds; fixed kitchen split',fontsize=8)
        fig.tight_layout();save(fig,'seed_robustness')
    # Descriptive paired accuracy differences, not p-values or independence-based inference.
    differences=[]
    for seed in sorted(comparison.seed.dropna().unique()):
        for region in ['all','within_1s','outside_1s','before_1s','after_1s']:
            frame=comparison.loc[(comparison.seed==seed)&(comparison.split=='test')&(comparison.region==region)].set_index('model')
            for longer in [10,100]:
                if f'visual_T{longer}' in frame.index:
                    differences.append(dict(seed=int(seed),region=region,longer_window=longer,
                        accuracy_difference_vs_T1=frame.loc[f'visual_T{longer}','accuracy']-frame.loc['visual_T1','accuracy'],
                        macro_f1_difference_vs_T1=frame.loc[f'visual_T{longer}','macro_f1']-frame.loc['visual_T1','macro_f1']))
    pd.DataFrame(differences).to_csv(OUT/'paired_seed_differences.csv',index=False)
    print(table.round(4).to_string())


if __name__=='__main__':
    main()
