def plot_result(result,path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,5));
    for tid,t in result['tracks'].items(): ax[0].plot(t['pos'][:,0],t['pos'][:,1],label=str(tid))
    ax[0].set_title('Top-down trajectories'); ax[0].legend(ncol=4,fontsize=7)
    short=result.get('mode')=='short_following_candidate'
    for w in result['windows']: ax[1].plot(w.get('end',w['start']) if short else w['start'],w['score'],'k.',ms=2)
    ax[1].axhline(6,color='r'); ax[1].set_title('Short following evidence' if short else 'Causal accumulator'); ax[1].set_xlabel('time (s)'); fig.tight_layout(); fig.savefig(path); plt.close(fig)
