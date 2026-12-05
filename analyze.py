import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent
C=json.loads((ROOT/'config.json').read_text()); W=C['window_s']; T=C['duration_s']; Q=C['requests']
D=pd.read_csv(ROOT/'requests.csv.gz'); S=pd.read_csv(ROOT/'states.csv')
D['window']=(D.time//W).astype(int)*W
S['window']=(S.start//W).astype(int)*W
S['duration']=S.end-S.start; S['node_seconds']=S.active*S.duration; S['state_seconds']=S.state_size*S.node_seconds
scenarios=['stable','dynamic','mass_failure']; names=['Ping-pong','Tapestry']; labels=['Стабильная','Динамическая','Массовый отказ']
P=ROOT/'plots'; P.mkdir(exist_ok=True)
def summarize(d,s):
    good=d[d.success]; ok=d[d.target_active]
    result={'requests':len(d),'successful':len(good),'success_pct':100*d.success.mean(),'available_pct':100*d.target_active.mean(),'routing_success_pct':100*ok.success.mean(),'state_size':s.state_seconds.sum()/s.node_seconds.sum(),'maintenance_rate':s.maintenance_messages.sum()/s.node_seconds.sum(),'maintenance_total':s.maintenance_messages.sum(),'messages_all_mean':d.messages.mean()}
    for key in ['hops','latency','messages']:
        result[key+'_mean']=good[key].mean(); result[key+'_sd']=good[key].std(); result[key+'_median']=good[key].median(); result[key+'_p95']=good[key].quantile(.95)
    return result
rows=[]; windows=[]; recover=[]
for sc in scenarios:
    for alg in names:
        d=D[(D.scenario==sc)&(D.algorithm==alg)]; s=S[(S.scenario==sc)&(S.algorithm==alg)]
        rows.append(dict(scenario=sc,algorithm=alg,**summarize(d,s)))
        for w in range(0,T,W):
            windows.append(dict(scenario=sc,algorithm=alg,time=w,**summarize(d[d.window==w],s[s.window==w])))
summary=pd.DataFrame(rows); win=pd.DataFrame(windows)
for sc in ['dynamic','mass_failure']:
    start=0 if sc=='dynamic' else C['mass_start_s']
    for alg in names:
        baseline=summary[(summary.scenario=='stable')&(summary.algorithm==alg)].success_pct.iloc[0]; threshold=baseline*C['recovery_threshold']
        x=win[(win.scenario==sc)&(win.algorithm==alg)&(win.time>=start)].sort_values('time'); good=x.success_pct.to_numpy()>=threshold
        candidates=np.flatnonzero(good[:-1]&good[1:]); confirmed=None if len(candidates)==0 else int(x.time.iloc[candidates[0]+1]+W)
        recover.append(dict(scenario=sc,algorithm=alg,shock_s=start,threshold_pct=threshold,confirmed_s=confirmed,recovery_s=None if confirmed is None else confirmed-start,censored_at_s=T-start if confirmed is None else None))
rec=pd.DataFrame(recover)
summary.to_csv(ROOT/'summary.csv',index=False); win.to_csv(ROOT/'windows.csv',index=False); rec.to_csv(ROOT/'recovery.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
colors=['#cf8b33','#337bb5']
metrics=[('hops_mean','Хопы успешного поиска','хопы','hops'),('latency_mean','Задержка успешного поиска','мс','latency'),('state_size','Размер активной таблицы маршрутизации','записей на узел','state'),('messages_mean','Сообщения успешного поиска','сообщений','messages'),('success_pct','Доля успешных поисков','%','success'),('maintenance_rate','Стоимость поддержки','сообщ./(узел·с)','maintenance')]
for key,title,unit,slug in metrics:
    fig,ax=plt.subplots(figsize=(8,3.8)); x=np.arange(3)
    for j,alg in enumerate(names):
        z=summary[summary.algorithm==alg].set_index('scenario').loc[scenarios]
        bars=ax.bar(x+(j-.5)*.34,z[key],.34,color=colors[j],label=alg)
        ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
    ax.set_xticks(x,labels); ax.set_ylabel(unit); ax.set_title(title); ax.legend(loc='upper right'); ax.grid(axis='y',alpha=.2);
    if key=='messages_mean': ax.set_yscale('log'); ax.set_ylim(1,10000)
    else: ax.set_ylim(0,ax.get_ylim()[1]*1.17)
    fig.tight_layout(); fig.savefig(P/(slug+'_summary.png')); plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(8,6.6),sharex=True)
    for ax,sc,label in zip(axs,scenarios,labels):
        for j,alg in enumerate(names):
            z=win[(win.scenario==sc)&(win.algorithm==alg)]; ax.plot((z.time+W/2)/60,z[key],color=colors[j],label=alg,lw=1.3)
        if sc=='mass_failure': ax.axvspan(15,20,color='gray',alpha=.15)
        ax.set_title(label,loc='left',fontsize=10); ax.set_ylabel(unit,fontsize=9); ax.grid(alpha=.2)
        if key=='messages_mean': ax.set_yscale('log')
        if key=='maintenance_rate': ax.set_ylim(bottom=0, top=max(0.1,ax.get_ylim()[1]))
    axs[0].legend(loc='upper right'); axs[-1].set_xlabel('Модельное время, мин'); fig.suptitle(title+' во времени (окна 30 с)'); fig.tight_layout(); fig.savefig(P/(slug+'_time.png')); plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(9,3.2),sharey=True)
for ax,sc,label in zip(axs,scenarios,labels):
    for j,alg in enumerate(names):
        d=D[(D.scenario==sc)&(D.algorithm==alg)&D.success]; f=d.hops.value_counts(normalize=True).sort_index(); ax.bar(f.index+(j-.5)*.36,100*f.values,.36,color=colors[j],label=alg)
    ax.set_title(label); ax.set_xlabel('Хопы'); ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Доля успешных запросов, %'); axs[-1].legend(fontsize=8); fig.tight_layout(); fig.savefig(P/'hops_distribution.png'); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3.5));
for j,alg in enumerate(names):
    z=rec[rec.algorithm==alg].set_index('scenario').loc[['dynamic','mass_failure']]; vals=z.recovery_s.fillna(z.censored_at_s); b=ax.bar(np.arange(2)+(j-.5)*.34,vals,.34,color=colors[j],label=alg)
    for bar,(_,row) in zip(b,z.iterrows()):
        if pd.isna(row.recovery_s): bar.set_hatch('//'); label=f'>{int(row.censored_at_s)}'
        else: label=str(int(row.recovery_s))
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),label,ha='center',va='bottom',fontsize=9)
ax.set_xticks([0,1],['Динамическая','Массовый отказ']); ax.set_ylabel('секунды после отказа'); ax.set_title('Восстановление: два последовательных окна ≥ 99%'); ax.legend(); ax.set_ylim(0,ax.get_ylim()[1]*1.15); fig.tight_layout(); fig.savefig(P/'recovery_summary.png'); plt.close(fig)
print(summary.round(3).to_string(index=False)); print(rec.to_string(index=False)); print('All plots generated')

# Compact figures for the report.
compact_metrics = [
    ('hops_mean', 'Хопы'),
    ('latency_mean', 'Задержка, мс'),
    ('messages_mean', 'Сообщения'),
    ('state_size', 'Записей на узел'),
    ('success_pct', 'Успешность, %'),
    ('maintenance_rate', 'Служебных / (узел·с)')
]
plt.rcParams['figure.dpi'] = 180
fig, axs = plt.subplots(3, 2, figsize=(8, 8.5))
x = np.arange(3)
for ax, (key, title) in zip(axs.flat, compact_metrics):
    for j, alg in enumerate(names):
        z = summary[summary.algorithm == alg].set_index('scenario').loc[scenarios, key]
        ax.bar(x + (j - .5) * .34, z, .34, color=colors[j], label=alg)
    ax.set_title(title)
    ax.set_xticks(x, labels, fontsize=8)
    ax.grid(axis='y', alpha=.2)
    if key == 'messages_mean':
        ax.set_yscale('log')
        ax.set_ylim(1, 10000)
handles, legend_labels = axs[0, 0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc='upper center', ncol=2)
fig.tight_layout(rect=(0, 0, 1, .95))
fig.savefig(P / 'compact_summary.png')
plt.close(fig)

for part in range(2):
    fig, axs = plt.subplots(3, 3, figsize=(10, 6.6), sharex=True)
    for i, (key, title) in enumerate(compact_metrics[part * 3:part * 3 + 3]):
        for j, (scenario, label) in enumerate(zip(scenarios, labels)):
            ax = axs[i, j]
            for k, alg in enumerate(names):
                z = win[(win.scenario == scenario) & (win.algorithm == alg)]
                ax.plot((z.time + W / 2) / 60, z[key], color=colors[k], label=alg, lw=1)
            if scenario == 'mass_failure':
                ax.axvspan(C['mass_start_s'] / 60, C['mass_end_s'] / 60, color='gray', alpha=.15)
            if i == 0:
                ax.set_title(label)
            if j == 0:
                ax.set_ylabel(title, fontsize=9)
            if i == 2:
                ax.set_xlabel('Время, мин')
            if key == 'messages_mean':
                ax.set_yscale('log')
            ax.grid(alpha=.2)
    handles, legend_labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper center', ncol=2)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(P / f'compact_time{part + 1}.png')
    plt.close(fig)
