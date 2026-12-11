"""Replay recorded EMF/tactile without robot feedback or in-segment IK resets."""
from collections import defaultdict
import numpy as np
import torch
from .cart_fast import PreparedBatch
from .cart_training import continuous_segments, predict_trajectory
from retarget.baseline.geort.training import atomic_json


TRACE_FIELDS = ('active','sdf_mm','pad_mm','tangent_mm','normal_cosine','normal_valid','witness_local_m',
    'semantic_offset_mm','penetration_max_mm','velocity','acceleration','velocity_valid','acceleration_valid','sustained','drift_mm')


def detail_arrays(objective, detail):
    values = {key:detail[key] for key in TRACE_FIELDS}
    values.update(detail['primary'],restored=objective.restored(detail),style_bone=detail['bone'])
    return {key:value.detach().cpu().numpy() for key,value in values.items()}


def _fraction(mask):
    return float(mask.mean()) if mask.size else None


def _quantile(values, amount):
    return float(np.quantile(values,amount)) if values.size else None


def _episode_summary(trace):
    coverage,complete,drop_counts = [],[],[]
    longest_frames,longest_ms = 0,0.
    maintained,eligible = 0,0
    for segment in np.unique(trace['segment']):
        indices = trace['segment']==segment
        stamps = trace['timestamp_ms'][indices]
        for active,restored in zip(trace['active'][indices].T,trace['restored'][indices].T):
            preceding_contact = restored[:-1]&active[1:]
            eligible += int(preceding_contact.sum())
            maintained += int((preceding_contact&restored[1:]).sum())
            transitions = np.flatnonzero(np.diff(np.r_[False,active,False]))
            for start,end in transitions.reshape(-1,2):
                episode = restored[start:end]
                coverage.append(episode.mean())
                complete.append(episode.all())
                drops = np.flatnonzero(np.diff(np.r_[False,~episode,False])).reshape(-1,2)
                drop_counts.append(len(drops))
                for drop_start,drop_end in drops:
                    longest_frames = max(longest_frames,int(drop_end-drop_start))
                    first = start+drop_start
                    stop = start+drop_end
                    terminal_dt = stamps[-1]-stamps[-2] if len(stamps)>1 else 0.
                    stop_ms = stamps[stop] if stop<len(stamps) else stamps[-1]+terminal_dt
                    longest_ms = max(longest_ms,float(stop_ms-stamps[first]))
    return dict(contact_episodes=len(coverage),episode_mean_recall=float(np.mean(coverage)) if coverage else None,
        episode_complete_fraction=_fraction(np.asarray(complete)),dropout_runs=int(sum(drop_counts)),
        sustained_contact_fraction=maintained/eligible if eligible else None,
        longest_dropout_frames=longest_frames,longest_dropout_ms=longest_ms)


def summarize_trace(trace, primary_keys):
    active = trace['active']
    signed = trace['sdf_mm'][active]
    normal = trace['normal_valid']
    angles = np.degrees(np.arccos(trace['normal_cosine'][normal]))
    band_error_mm = np.maximum(signed,0)+np.maximum(-2.-signed,0)
    result = {key:float(np.mean(trace[key])) for key in primary_keys}
    result.update(total=sum(result.values()),style_bone=float(np.mean(trace['style_bone'])),
        frames=len(active),active_anchors=int(active.sum()),contact_recall=_fraction(trace['restored'][active]),
        contact_band_fraction=_fraction((signed>=-2.)&(signed<=0.)),
        contact_aligned_recall=_fraction(trace['restored'][normal]&(angles<=30.)),
        contact_band_p95_error_mm=_quantile(band_error_mm,.95),
        contact_normal_p95_deg=_quantile(angles,.95),semantic_offset_max_mm=_quantile(trace['semantic_offset_mm'][active],1.),
        hold_drift_p95_mm=_quantile(trace['drift_mm'][trace['sustained']],.95),
        penetration_max_mm=float(trace['penetration_max_mm'].max()),
        penetration_over_2mm_frame_fraction=_fraction(trace['penetration_max_mm']>2.))
    for key,units in (('velocity','s'),('acceleration','s2')):
        values = trace[key][trace[key+'_valid']]
        result[f'joint_{key}_p95_rad_{units}'] = _quantile(np.abs(values[:,:20]).ravel(),.95)
        result[f'wrist_{key}_p95_mm_{units}'] = _quantile(np.linalg.norm(values[:,20:23],axis=-1)*1000,.95)
        result[f'wrist_angular_{key}_p95_rad_{units}'] = _quantile(np.linalg.norm(values[:,23:],axis=-1),.95)
    return result


@torch.no_grad()
def evaluate_open_loop(model, objective, sessions, stores, folder, label, update, *, chunk_size=64, check=lambda:None):
    training = model.training
    model.eval()
    arrays = defaultdict(list)
    segments = []
    primary_keys = ()
    try:
        for dataset_index,(meta,rows,_) in enumerate(sessions):
            store = stores[meta['id']]
            for start,end in continuous_segments(rows):
                check()
                seed = next((index for index in range(start,end-10) if rows[index].get('ik_valid') is True),None)
                segment = len(segments)
                segments.append(dict(dataset=meta['id'],segment=segment,start_index=start,stop_index=end,
                    seed_index=seed,frames=0 if seed is None else end-seed-10))
                if seed is None:
                    continue
                history = []
                command = store.initial_states[seed]
                for cursor in range(seed,end-10,chunk_size):
                    check()
                    length = min(chunk_size,end-10-cursor)
                    indices = list(range(cursor,cursor+length+10))
                    window = dict(store=store,indices=indices,rows=rows[cursor:cursor+length+10],
                        length=length,initial_q=command)
                    batch = PreparedBatch([window],objective.hand.device)
                    trajectory = predict_trajectory(model,objective,batch,step_noise_rad=0.)
                    if history:
                        trajectory.previous_command = history[-1][0]
                    if len(history)>1:
                        trajectory.older_command,trajectory.older_rows = history[-2]
                    detail = objective.trajectory_details(trajectory)
                    primary_keys = tuple(detail['primary'])
                    values = detail_arrays(objective,detail)
                    values.update(commands_q26=torch.cat(trajectory.commands).cpu().numpy(),segment=np.full(length,segment),
                        dataset_index=np.full(length,dataset_index),frame_index=np.arange(cursor+1,cursor+length+1),
                        timestamp_ms=store.cpu_stamps[cursor+1:cursor+length+1])
                    for key,value in values.items():
                        arrays[key].append(value)
                    history = (history+[(value,pending[1]) for value,pending in zip(trajectory.commands,trajectory.pending)])[-2:]
                    command = history[-1][0][0]
    finally:
        model.train(training)
    report = dict(update=update,mode='recorded_inputs_autoregressive_no_robot_feedback',
        datasets=[meta['id'] for meta,_,_ in sessions],segments=segments,
        recorded_frames=sum(len(rows) for _,rows,_ in sessions))
    if arrays:
        trace = {key:np.concatenate(values) for key,values in arrays.items()}
        trace_path = folder/f'open_loop_{label}.npz'
        temp = trace_path.with_suffix('.tmp')
        with temp.open('wb') as output:
            np.savez_compressed(output,**trace)
        temp.replace(trace_path)
        report.update(trace=trace_path.name,metrics={**summarize_trace(trace,primary_keys),**_episode_summary(trace)})
        report['per_dataset'] = {}
        for index,dataset in enumerate(report['datasets']):
            selected = trace['dataset_index']==index
            if selected.any():
                subset = {key:value[selected] for key,value in trace.items()}
                report['per_dataset'][dataset] = {**summarize_trace(subset,primary_keys),**_episode_summary(subset)}
            else:
                report['per_dataset'][dataset] = dict(frames=0)
    else:
        report.update(trace=None,metrics=dict(frames=0))
    report['unscored_frames'] = report['recorded_frames']-report['metrics']['frames']
    atomic_json(folder/f'open_loop_{label}.json',report)
    return report['metrics']
