"""Web/CLI adapters for the current noise-free CART training route."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import torch
from .cart_data import load_sessions,manifest,preprocess,preprocessing_current
from .cart_initialization import attach_ik,prepare_ik
from .cart_protocol import CART_MIN_TRAIN_WINDOWS
from .cart_training import windows,predict_trajectory
from .cart_fast import PreparedBatch,prepare_windows
from .cart_wrist import FloatingCartHand
from .cart_palm_alignment import PalmAlignedNetwork
from .cart_reach_loss import ReachObjective
from retarget.baseline.geort.training import atomic_json


def training_batch(usable,requested):
    if type(requested) is not int or not 1<=requested<=512:
        raise ValueError('micro-batch 必须为 1–512')
    if usable<CART_MIN_TRAIN_WINDOWS:
        raise ValueError(f'检查时间轴和 IK 后，只有 {usable} 个有效训练窗口；至少需要 {CART_MIN_TRAIN_WINDOWS} 个')
    micro_batch=min(requested,usable)
    return micro_batch,min(8192,usable)//micro_batch*micro_batch


def train(root,train_ids,validation_ids,run_id,epochs=1000,*,
          policy_width=384,decoder_width=744,micro_batch=64,
          project='cart',entity=None,base_url=None,mode='offline',check=lambda:None,progress=None):
    if not torch.cuda.is_available():raise ValueError('CART 训练需要可用的 CUDA GPU')
    if not train_ids or set(train_ids)&set(validation_ids):
        raise ValueError('请至少选择一段训练录制；独立验证可选')
    root=Path(root).resolve()
    for key in train_ids+validation_ids:
        check();path,metadata=manifest(root,key)
        if progress:progress('preparing',dataset=key)
        if not preprocessing_current(path,metadata):preprocess(root,key,progress=progress,check=check)
        prepare_ik(root,key,check=check,progress=progress)
    sessions,source=load_sessions(root,train_ids,'train')
    attach_ik(root,sessions)
    micro_batch,effective_batch=training_batch(len(windows(sessions,16,1)),micro_batch)
    del sessions
    if validation_ids:
        validation,other=load_sessions(root,validation_ids,'validation')
        if source!=other:raise ValueError('训练与验证必须使用相同设备和标定')
        attach_ik(root,validation)
        if not windows(validation,16,16):raise ValueError('验证录制没有具备有效 IK 的连续窗口')
        del validation
    torch.cuda.empty_cache()
    check()
    folder=root/'models'/run_id
    folder.mkdir(parents=True,exist_ok=False)
    ref=dict(train_ids=train_ids,validation_ids=validation_ids,seed=714,
        tracking=dict(project=project,entity=entity,base_url=base_url,mode=mode))
    reference=folder/'reference_config.json';atomic_json(reference,ref)
    script=Path(__file__).resolve().parents[1]/'scripts'/'train_cart_reach_policy.py'
    cmd=[sys.executable,'-u',str(script),
         '--root',str(root),'--reference-config',str(reference),'--run-id',run_id,'--epochs',str(epochs),
         '--unbounded-wrist','--effective-batch',str(effective_batch),'--micro-batch',str(micro_batch),
         '--policy-width',str(policy_width),'--decoder-width',str(decoder_width)]
    cmd+=['--objective','contact-priority','--tactile-encoder','pointnet','--single-step','--on-policy-state-depth','16',
          '--initial-noise-rad','0','--step-noise-rad','0']
    child=subprocess.Popen(cmd,start_new_session=True,env={**os.environ,'OMP_NUM_THREADS':'1'})
    last=None
    try:
        while child.poll() is None:
            check();path=folder/'status.json'
            if progress and path.exists():
                raw=path.read_text()
                if raw!=last:
                    state=json.loads(raw);progress(state.get('phase','training'),policy_updates=state.get('policy_updates',0),model=run_id);last=raw
            time.sleep(.5)
        if child.returncode:
            failure=folder/'failure_rank0.json'
            if failure.is_file():raise RuntimeError(json.loads(failure.read_text())['error'])
            raise RuntimeError(f'CART 训练退出（{child.returncode}），请查看 process.log')
        status=json.loads((folder/'status.json').read_text())
        if status['status']!='finished':raise InterruptedError('CART training stopped')
    except BaseException:
        (folder/'STOP_REQUESTED').write_text('Parent job cancelled\n')
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(child.pid,signal.SIGTERM)
        raise
    return folder


def load_current_policy(folder,device='cpu'):
    folder=Path(folder)
    path=folder/'best.pth'
    if not path.exists():path=folder/'resume.pth'
    saved=torch.load(path,map_location='cpu',weights_only=False);config=saved['config']
    hand=FloatingCartHand(device);network=config.get('policy_network',{})
    model=PalmAlignedNetwork(hand.low,hand.high,alignment=config['palm_alignment'],
        width=network.get('width',128),decoder_width=network.get('decoder_width',256),
        tactile_encoder=config.get('tactile_encoder','dense'),tactile_groups=config.get('tactile_groups')).to(device)
    model.load_state_dict(saved['model'],strict=True);model.eval()
    model.set_attention_precision('bfloat16' if str(device).startswith('cuda') else 'float32')
    return model,hand,config


def evaluate(root,model_id,dataset_ids,check=lambda:None):
    from .cart_card_cost import attach_card_targets
    root=Path(root);folder=root/'models'/model_id
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    model,hand,config=load_current_policy(folder,device)
    if set(dataset_ids)&set(config['train_ids']):raise ValueError('训练集不能作为独立验证集')
    sessions,_=load_sessions(root,dataset_ids,'validation',require_complete=True)
    priority=config.get('objective')=='contact-priority'
    attach_ik(root,sessions);attach_card_targets(root,sessions,device,check,semantic_charts=priority)
    batches=windows(sessions,16,16);prepare_windows(sessions,batches,device)
    if priority:
        import numpy as np
        from .cart_open_loop import detail_arrays,summarize_trace
        from .cart_priority_loss import PriorityContactObjective
        objective=PriorityContactObjective(hand,patch_radius_mm=config['loss']['patch_radius_mm'])
    else:
        objective=ReachObjective(hand)
    totals={};count=0;traces=[]
    with torch.no_grad():
        for start in range(0,len(batches),16):
            check();batch=PreparedBatch(batches[start:start+16],device)
            tr=predict_trajectory(model,objective,batch,step_noise_rad=0.)
            if priority:
                detail=objective.trajectory_details(tr)
                traces.append(detail_arrays(objective,detail))
            else:
                _,parts=objective.trajectory_loss(tr)
                for k,v in parts.items():totals[k]=totals.get(k,0.)+float(v)*len(batch)
            count+=len(batch)
    if not count:raise ValueError('没有完整的验证窗口')
    metrics=summarize_trace({key:np.concatenate([trace[key] for trace in traces]) for key in traces[0]},tuple(detail['primary'])) if priority else {k:v/count for k,v in totals.items()}
    result=dict(model=model_id,datasets=dataset_ids,windows=count,metrics=metrics,
                geometry='native semantic palmar mesh and signed solid distances' if priority else 'native semantic palmar mesh',
                evaluation='16-step noise-free heldout windows')
    atomic_json(folder/'evaluation.json',result);return result
