"""Error-preserving transcoder patches after the clean minimal-pair behavior gate."""
import numpy as np
from safetensors.numpy import load_file

def encode(weights,x):
    pre=x@weights['w_enc']+weights['b_enc']
    return np.where(pre>weights['threshold'],np.maximum(pre,0),0)

def tests(sess,cfg,run,hook,layer,kind,positions,dev_pos,assets,inputs,branches,
          dev_branches,comparison,eligible,receiver_margin):
    """Select features by discovery activation contrast; test zero-tuning on holdout."""
    w=load_file(assets/'transcoder'/f'{layer:02d}'/'params.safetensors')
    seq=np.arange(len(inputs))
    partner=seq^1
    dev_i=np.arange(len(dev_pos))
    pre=branches['input',layer][seq,positions]
    pre_dev=dev_branches['input',layer][dev_i,dev_pos]
    z=encode(w,pre)
    z_dev=encode(w,pre_dev)
    delta=z[partner]-z
    edit_dev=np.abs(z_dev[(dev_i^1)]-z_dev)[::2]
    strength=edit_dev.mean(axis=0)*np.count_nonzero(edit_dev,axis=0)/len(edit_dev)
    top=np.argsort(-strength,kind='stable')[:8]
    top=top[strength[top]>0]
    receiver=branches[layer][seq,positions]
    # No decoder bias or replacement of the true MLP. Preserve the recipient error
    # m_B - decode(z_B), exactly, by adding only the difference in decoded latents.
    d=w['w_dec']
    patches={'all_transcoder_latents':delta@d,'discovery_top8':delta[:,top]@d[top]}
    correct=comparison[seq,seq%2]; wrong=comparison[seq,1-seq%2]
    items=[]
    for name,effect in patches.items():
        scores,_=run(sess,cfg,inputs,hook,(layer,positions,receiver+effect))
        donor_after=scores[seq,wrong]-scores[seq,correct]
        signed=donor_after+receiver_margin
        stat=signed[eligible]
        items.append({'layer':layer,'position':kind,'patch':name,'eligible_n':int(eligible.sum()),
                      'median':float(np.median(stat)),'mean':float(np.mean(stat)),
                      'donor_direction':int((stat>0).sum()),'flips':int((donor_after[eligible]>0).sum()),
                      'signed_logit_margin_changes':signed.tolist()})
    features=[{'feature':int(i),'discovery_mean_abs_latent_change':float(edit_dev[:,i].mean()),
               'discovery_pairs_active_in_contrast':int(np.count_nonzero(edit_dev[:,i]))} for i in top]
    return items,features
