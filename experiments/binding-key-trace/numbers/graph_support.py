"""Combined local Gemma head graft, edge mask, and greedy inference helpers."""
import numpy as np
import onnx
from onnx import TensorProto as TP, helper as H, numpy_helper as NH

LAYERS=(11,12)
HEADS={11:2,12:1}
UNITS={'en':dict(day='days',week='weeks',hour='hours',month='months'),
       'bg':dict(day='дни',week='седмици',hour='часа',month='месеца')}


def combined_graph(source,dest,cfg):
    """Retain the original mask; optionally set chosen logits to -inf and patch pre-o_proj head slices."""
    m=onnx.load(str(source),load_external_data=False)
    g=m.graph
    head=g.node[-1]
    assert head.name=='/lm_head/MatMul'
    src=head.input[0]; head.input[0]='rep_answer_hidden'
    g.node.insert(len(g.node)-1,H.make_node('GatherND',[src,'last_indices'],[head.input[0]]))
    width=cfg['num_attention_heads']*cfg['head_dim']
    del g.output[:]
    g.output.append(H.make_tensor_value_info('logits',TP.FLOAT,['b',cfg['vocab_size']]))
    g.input.append(H.make_tensor_value_info('last_indices',TP.INT64,['b',2]))
    g.initializer.append(NH.from_array(np.array(-np.inf,np.float32),'rep_negative_infinity'))
    taps={}
    for l in LAYERS:
        lookup={n.name:(i,n) for i,n in enumerate(g.node)}
        parents={o:n for n in g.node for o in n.output}
        i,n=lookup[f'/model/layers.{l}/self_attn/Softmax']
        assert n.op_type=='Softmax' and parents[n.input[0]].op_type=='Add'
        old=n.input[0]; n.input[0]=f'rep_scores_{l}'
        g.node.insert(i,H.make_node('Where',[f'rep_edge_{l}','rep_negative_infinity',old],[n.input[0]]))
        taps[l]={'prob':n.output[0]}
        g.input.append(H.make_tensor_value_info(f'rep_edge_{l}',TP.BOOL,['b','heads','q','k']))
        g.output.append(H.make_tensor_value_info(n.output[0],TP.FLOAT,['b','heads','q','k']))
        lookup={n.name:(i,n) for i,n in enumerate(g.node)}
        i,n=lookup[f'/model/layers.{l}/self_attn/o_proj/MatMul']
        orig=n.input[0]
        reshape=parents[orig]
        transpose=parents[reshape.input[0]]
        perm=next(list(a.ints) for a in transpose.attribute if a.name=='perm')
        assert reshape.op_type=='Reshape' and transpose.op_type=='Transpose' and perm==[0,2,1,3]
        assert parents[transpose.input[0]].op_type=='MatMul'
        assert list(next(a for a in g.initializer if a.name==n.input[1]).dims)==[width,cfg['hidden_size']]
        rep=f'rep_heads_{l}'
        n.input[0]=rep
        g.node.insert(i,H.make_node('Where',[f'rep_enable_{l}',f'rep_values_{l}',orig],[rep]))
        g.input.append(H.make_tensor_value_info(f'rep_enable_{l}',TP.BOOL,['b','t',width]))
        g.input.append(H.make_tensor_value_info(f'rep_values_{l}',TP.FLOAT,['b',1,width]))
        for output in (orig,rep):
            g.output.append(H.make_tensor_value_info(output,TP.FLOAT,['b','t',width]))
        taps[l].update(raw=orig,replacement=rep)
    onnx.save(m,str(dest))
    return taps


class Runner:
    def __init__(self, sess,cfg,taps,inputs):
        self.sess=sess
        self.taps=taps
        self.b=len(inputs); self.w=max(map(len,inputs))
        self.h=cfg['num_attention_heads']; self.d=cfg['head_dim']
        self.idx=np.arange(self.b)
        self.last=np.array([len(x)-1 for x in inputs],dtype=np.int64)
        ids=np.full((self.b,self.w),cfg['pad_token_id'],np.int64)
        pos=np.zeros_like(ids); mask=np.zeros_like(ids)
        for i,x in enumerate(inputs):
            ids[i,:len(x)]=x; pos[i,:len(x)]=np.arange(len(x));mask[i,:len(x)]=1
        self.base=dict(input_ids=ids,position_ids=pos,attention_mask=mask,
                       last_indices=np.column_stack([self.idx,self.last]))
        for node in sess.get_inputs():
            if node.name.startswith('past_key_values.'):
                self.base[node.name]=np.zeros((self.b,cfg['num_key_value_heads'],0,self.d),np.float32)
        allowed={n.name for n in sess.get_inputs()}
        self.base={k:v for k,v in self.base.items() if k in allowed}

    def run(self, patches=None, edges=None, captures=False, verify=False):
        patches=patches or {};edges=edges or {}
        feed=self.base.copy()
        request=['logits']
        for l,t in self.taps.items():
            enable=np.zeros((self.b,self.w,self.h*self.d),bool)
            vals=np.zeros((self.b,1,self.h*self.d),np.float32)
            block=np.zeros((self.b,self.h,self.w,self.w),bool)
            if l in patches:
                heads,source=patches[l]
                vals[:,0]=source
                for h in heads:
                    enable[self.idx,self.last,h*self.d:(h+1)*self.d]=True
            if l in edges:
                heads,keys=edges[l]
                keys=np.asarray(keys)
                if keys.ndim==1:
                    keys=keys[:,None]
                assert keys.ndim==2 and keys.shape[0]==self.b
                assert np.all((keys>=0)&(keys<self.last[:,None]))
                for h in heads:
                    block[self.idx[:,None],h,self.last[:,None],keys]=True
            feed.update({f'rep_enable_{l}':enable,f'rep_values_{l}':vals,f'rep_edge_{l}':block})
            if captures or verify:
                request += [t['raw'],t['prob']]
            if verify:
                request += [t['replacement']]
        outs=dict(zip(request,self.sess.run(request,feed)))
        if not (verify or captures):
            return outs['logits'],{},{}
        acts={l:outs[t['raw']][self.idx,self.last] for l,t in self.taps.items()}
        probs={l:outs[t['prob']] for l,t in self.taps.items()}
        if verify:
            for l,t in self.taps.items():
                enable,val,block=[feed[f'rep_{c}_{l}'] for c in ('enable','values','edge')]
                assert np.array_equal(outs[t['replacement']],np.where(enable,val,outs[t['raw']]))
                a=probs[l]
                assert a.shape==block.shape and np.isfinite(a).all() and np.count_nonzero(a[block])==0
                assert np.max(np.abs(a[self.idx,:,self.last,:].sum(axis=-1)-1))<5e-6
        return outs['logits'],acts,probs


def greedy(sess,cfg,taps,inputs,tok,limit=9):
    raw=[[] for _ in inputs]
    tokens=[list(x) for x in inputs]
    stop=[False]*len(inputs)
    for _ in range(limit):
        logits,_,_=Runner(sess,cfg,taps,tokens).run()
        for i,t in enumerate(logits.argmax(axis=-1)):
            if stop[i]:
                continue
            if t==cfg['eos_token_id']:
                stop[i]=True
                continue
            raw[i].append(int(t)); tokens[i].append(int(t))
            if '\n' in tok.decode(raw[i],skip_special_tokens=True).lstrip():
                stop[i]=True
        if all(stop):
            break
    return [tok.decode(x,skip_special_tokens=True) for x in raw]


