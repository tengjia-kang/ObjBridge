"""Portable single-cell / sequential-matrix training and full-gallery export."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
METHOD_ROOT={'chan':'Comparison/CHAN','crcl':'Comparison/CRCL/crcl-roma-adaptation',
 'esa':'Comparison/ESA','rcl_sgraf':'Comparison/RCL/RCL-SGRAF','vsepp':'Comparison/vsepp','vse_infty':'Comparison/vse_infty','roma':'RoMa'}
DATASETS=('scanrefer','scenedepict','sr3d','nr3d')


def commands(a,cell):
    d,m,e=cell['dataset'],cell['method'],cell['encoder']; loader='scenedepict' if d=='sr3d' else d
    data=(a.data_root/'compat_views/sr3d_as_scenedepict') if d=='sr3d' else a.data_root
    base=ROOT/'baselines'/METHOD_ROOT[m];out=a.output/d/m/e
    env={'OBJBRIDGE_ROOT':str(ROOT),'PYTHONPATH':str(ROOT),'PYTHON_BIN':sys.executable,
      'CUDA_VISIBLE_DEVICES':a.gpu,'GPU_ID':a.gpu,'DATA_ROOT':str(data),'VOCAB_PATH':str(a.vocab_root),
      'BERT_PATH':str(a.bert_path or ''),'WORKERS':str(a.workers),'AUTO_RESUME':'1' if a.resume else '0',
      'OUTPUT_ROOT':str(out),'RUN_ROOT':str(out),'SAVE_PATH':str(out),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    opts=cell.get('training_options',{})
    # Explicit frozen checkpoint values override evolving native launch defaults.
    for key,keys in {'num_epochs':['NUM_EPOCHS'],'learning_rate':['LEARNING_RATE'],'batch_size':['BATCH_SIZE'],
      'lr_update':['LR_UPDATE','LR_UPDATE_OVERRIDE'],'early_stop_patience':['EARLY_STOP_PATIENCE'],
      'precomp_enc_type':['PRECOMP_ENC_TYPE'],'bert_learning_rate':['BERT_LEARNING_RATE']}.items():
        if key in opts and opts[key] is not None:
            for var in keys:env[var]=str(opts[key])
    result=[]
    if m=='roma':
        script='train_roma_bert_full_protocol.py' if e=='bert' else 'train_roma_full_protocol.py'
        cmd=[sys.executable,str(ROOT/'tools'/script),'--dataset',loader,'--roma-data-root',str(data),'--output-dir',str(out),'--device','cuda:0','--workers',str(a.workers)]
        if e=='bert':cmd+=['--bert-path',str(a.bert_path),'--batch-size','8']
        else:cmd+=['--vocab-path',str(a.vocab_root/('nr3d_vocab.json' if d=='nr3d' else 'my_data_vocab.json'))]
        for key,flag in [('learning_rate','learning-rate'),('word_dim','word-dim'),('embed_size','embed-size'),('num_layers','num-layers'),('grad_clip','grad-clip')]:
            if key in opts: cmd+=['--'+flag,str(opts[key])]
        if a.action=='export':
            cmd+=['--resume',str(a.checkpoint),'--eval-only','--epochs','0','--eval-split',a.split,'--coarse-split',a.split,'--coarse-jsonl',str(a.ranking_output)+'.unaligned','--top-k',str(2**31-1)]
            result.append(cmd)
            result.append([sys.executable,str(ROOT/'tools/align_coarse_keys_to_queries.py'),'--coarse-jsonl',str(a.ranking_output)+'.unaligned','--queries-jsonl',str(a.queries),'--output-jsonl',str(a.ranking_output)])
        else:
            resume_path=a.checkpoint or (out/'model_best.pth' if a.resume else None)
            if resume_path:cmd+=['--resume',str(resume_path)]
            result.append(cmd)
    elif a.action=='train':
        if a.checkpoint:env['RESUME_CHECKPOINT']=str(a.checkpoint)
        result.append(['bash',str(base/'scripts/train_roma.sh'),loader,e])
    elif m=='chan':
        result.append([sys.executable,str(ROOT/'tools/export_chan_coarse_to_jsonl.py'),'--checkpoint',str(a.checkpoint),'--data-root',str(data),'--split',a.split,'--query-jsonl',str(a.queries),'--output-jsonl',str(a.ranking_output),'--metadata-json',str(a.ranking_output)+'.metadata.json','--top-k',str(2**31-1),'--vocab-path',str(a.vocab_root),'--bert-path',str(a.bert_path or ''),'--workers',str(a.workers)])
    else:
        name={'crcl':'CRCL','esa':'ESA_'+e.upper(),'rcl_sgraf':'RCL_SGRAF','vsepp':'VSEPP','vse_infty':'VSE_INFTY'}[m]
        result.append([sys.executable,str(ROOT/'tools/export_comparison_hoar_coarse.py'),'--method',name,'--checkpoint',str(a.checkpoint),'--dataset',loader,'--data-root',str(data),'--split',a.split,'--vocab-path',str(a.vocab_root),'--query-jsonl',str(a.queries),'--output-jsonl',str(a.ranking_output),'--metadata-json',str(a.ranking_output)+'.metadata.json','--top-k',str(2**31-1),'--device','cuda:0','--workers',str(a.workers)])
    return env,result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('train','export'));p.add_argument('--dataset',choices=DATASETS);p.add_argument('--method',choices=METHOD_ROOT);p.add_argument('--encoder',choices=('bigru','bert'))
    p.add_argument('--all',action='store_true',help='Sequential training of all 56 cells')
    for key in ('data-root','vocab-root','output'):p.add_argument('--'+key,type=lambda s:Path(s).expanduser().resolve(),required=True)
    for key in ('bert-path','checkpoint','queries','ranking-output'):p.add_argument('--'+key,type=lambda s:Path(s).expanduser().resolve())
    p.add_argument('--split',choices=('val','test'),default='val');p.add_argument('--gpu',required=True,help='Explicit physical GPU index or UUID; no automatic assignment')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--resume',action='store_true');p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if a.all:
        if a.action!='train' or any((a.dataset,a.method,a.encoder,a.checkpoint)):p.error('--all is only for training without single-cell selectors/checkpoint')
    elif not all((a.dataset,a.method,a.encoder)):p.error('select --dataset, --method, --encoder (or --all)')
    if a.action=='export' and not all((a.checkpoint,a.queries,a.ranking_output)):p.error('export requires --checkpoint --queries --ranking-output')
    if a.execute and (a.encoder=='bert' or a.all) and not a.bert_path:p.error('BERT requires --bert-path')
    cells=json.loads((ROOT/'configs/training_matrix.json').read_text())['cells']
    selected=[c for c in cells if a.all or (c['dataset'],c['method'],c['encoder'])==(a.dataset,a.method,a.encoder)]
    for cell in selected:
        env,cmds=commands(a,cell)
        print(json.dumps({'cell':[cell[k] for k in ('dataset','method','encoder')],'environment':env,'commands':cmds,'execute':a.execute}),flush=True)
        if not a.execute:continue
        for path in (a.data_root,a.vocab_root,ROOT/'baselines'/METHOD_ROOT[cell['method']]):
            if not path.is_dir():raise FileNotFoundError(f'{path}: supply assets or run tools.fetch_baselines')
        if cell['dataset']=='sr3d' and not Path(env['DATA_ROOT']).is_dir():
            raise FileNotFoundError('Create SR3D compatibility view with tools.prepare_sr3d_comparison_view first')
        if a.checkpoint and not a.checkpoint.is_file():raise FileNotFoundError(a.checkpoint)
        # Do not allow inherited scheduling/training overrides to change the recipe.
        child={k:v for k,v in os.environ.items() if not (k in {'NUM_EPOCHS','BATCH_SIZE','LEARNING_RATE','EARLY_STOP_PATIENCE','AUTO_RESUME','RESUME_CHECKPOINT','RESUME_RESET_EPOCH','RESUME_LR_SCALE','RESET_BEST_ON_RESUME'} or k.startswith(('LR_','BERT_','PRECOMP_')))}
        child.update(env)
        receipt=a.output/cell['dataset']/cell['method']/cell['encoder']/'launch.json'
        receipt.parent.mkdir(parents=True,exist_ok=True)
        receipt.write_text(json.dumps({'cell':cell,'environment':env,'commands':cmds},indent=2)+'\n')
        for cmd in cmds:subprocess.run(cmd,env=child,cwd=ROOT,check=True)
if __name__=='__main__':main()
