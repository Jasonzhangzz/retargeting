"""CART contact-first loss and a task-priority adjoint on emitted q26."""
import math
import torch
from torch.nn.functional import normalize
from .cart_priority_geometry import OWNERS, SemanticContactGeometry, local_points
from .cart_wrist import relative_rotation


VERSION = 'semantic_sdf_contact_priority_v1'
SPEC = dict(version=VERSION, signed_band_mm=[-2.,0.], patch_radius_mm=5.,
    tangent_slack_mm=1., hold_slack_mm=.5, normal_reference_deg=30.,
    weight_tangent=.2, weight_native_gap=.25, weight_normal=.5, weight_hold=.4, weight_penetration=.5,
    weight_velocity=.03, weight_acceleration=.15, weight_bone=.25,
    coordinate_scale=[.1,.002,.05], reference_dt_s=1/120, min_dt_s=.001,
    rank_tolerance=1e-5, sdf_trial_weight=0., sdf_trial_radius=.25)


def band_error(distance_mm):
    return distance_mm.relu()+(-2.-distance_mm).relu()


def project_style(style, primary, tolerance=SPEC['rank_tolerance']):
    """Project in scaled coordinates; rows are per-pose loss gradients, not a sum."""
    norms = primary.norm(dim=-1,keepdim=True)
    rows = primary/norms.clamp_min(1.e-12)
    basis = []
    for row in rows.unbind(1):
        if basis:
            orthogonal = torch.stack(basis,1)
            for _ in range(2):
                row = row-(orthogonal*torch.einsum('bkd,bd->bk',orthogonal,row)[...,None]).sum(1)
        length = row.norm(dim=-1,keepdim=True)
        basis.append(torch.where(length>tolerance,row/length.clamp_min(tolerance),0.))
    orthogonal = torch.stack(basis,1)
    projected = style-(orthogonal*torch.einsum('bkd,bd->bk',orthogonal,style)[...,None]).sum(1)
    rank = (orthogonal.square().sum(-1)>.5).sum(-1)
    leak = torch.einsum('bkd,bd->bk',rows,projected).abs().amax(-1)/style.norm(dim=-1).clamp_min(1.e-12)
    return projected,rank,leak


def timestamps(rows, reference):
    return torch.tensor([row['timestamp_ms'] for row in rows],device=reference.device,dtype=torch.float64)


def motion_delta(current, previous):
    return torch.cat((current[:,:23]-previous[:,:23],relative_rotation(current[:,23:],previous[:,23:])),-1)


def _continuous_history(trajectory):
    history = []
    if hasattr(trajectory,'older_command'):
        history.append((trajectory.older_command,trajectory.older_rows))
    if hasattr(trajectory,'previous_command') and getattr(trajectory,'warmup_steps',1)>0:
        history.append((trajectory.previous_command,trajectory.pending[0][4]))
    rows,previous_rows,older_rows = [],[],[]
    previous,older,velocity_valid,acceleration_valid = [],[],[],[]
    for command,pending in zip(trajectory.commands,trajectory.pending):
        current_rows = pending[1]
        last = history[-1] if history else (command,current_rows)
        before = history[-2] if len(history)>1 else last
        rows.extend(current_rows)
        previous_rows.extend(last[1])
        older_rows.extend(before[1])
        previous.append(last[0].detach())
        older.append(before[0].detach())
        velocity_valid.extend([bool(history)]*len(command))
        acceleration_valid.extend([len(history)>1]*len(command))
        history = [last,(command,current_rows)] if history else [(command,current_rows)]
    device = trajectory.commands[0].device
    return (rows,torch.cat(previous),previous_rows,torch.cat(older),older_rows,
        torch.tensor(velocity_valid,device=device),torch.tensor(acceleration_valid,device=device))


class PriorityContactObjective:
    command_smoothing = False

    def __init__(self, hand, *, patch_radius_mm=SPEC['patch_radius_mm'], bone_weight=SPEC['weight_bone'],
                 sdf_trial_weight=SPEC['sdf_trial_weight']):
        self.hand = hand
        self.geometry = SemanticContactGeometry(hand,patch_radius_mm)
        self.spec = dict(SPEC,patch_radius_mm=patch_radius_mm,weight_bone=bone_weight,sdf_trial_weight=sdf_trial_weight)
        self.normal_weight = self.spec['weight_normal']/(1-math.cos(math.radians(self.spec['normal_reference_deg'])))

    @staticmethod
    def _targets(rows, field):
        return torch.stack([row['_card_targets'][field] for row in rows])

    def _contact_query(self, frames, rows):
        positions,rotations = (value[:,OWNERS] for value in frames[:2])
        targets = self._targets(rows,'anchor_position')
        mask = self._targets(rows,'mask').bool()
        return local_points(targets,positions,rotations),rotations,mask

    def anchor_signed_mm(self, states, rows):
        local,_,mask = self._contact_query(self.hand.frames(states),rows)
        return self.geometry.anchor_distance(local,mask)*1000,mask

    def action_scale(self, states):
        finger,translation,rotation = self.spec['coordinate_scale']
        return states.new_tensor([finger]*20+[translation]*3+[rotation]*3)

    def details(self, states, context):
        rows,previous,previous_rows,older,older_rows,has_velocity,has_acceleration = context
        frames = self.hand.frames(states)
        local,rotations,mask = self._contact_query(frames,rows)
        desired = self._targets(rows,'anchor_normal')
        normal_valid = mask&(desired.norm(dim=-1)>1.e-6)
        desired = normalize(desired,dim=-1)
        local_desired = (rotations.transpose(-1,-2)@desired[...,None]).squeeze(-1)
        hit,normal,patch_distance = self.geometry.patch(local,local_desired,self._targets(rows,'chart'),mask,self.normal_weight)
        delta = (local-hit)*1000
        pad_distance = (delta*normal).sum(-1)
        tangent = (delta-pad_distance[...,None]*normal).norm(dim=-1)
        cosine = (local_desired*normal).sum(-1).clamp(-1,1)
        signed = self.geometry.anchor_distance(local,mask)*1000
        force = self._targets(rows,'force').clamp_min(0).masked_fill(~mask,0)
        rho = 1+.5*force/force.amax(-1,keepdim=True).clamp_min(1.e-12)
        importance = rho.square()*mask
        distance = (importance*(band_error(pad_distance).square()+
            self.spec['weight_native_gap']*signed.relu().square()+
            self.spec['weight_tangent']*(tangent-self.spec['tangent_slack_mm']).relu().square())).sum(-1)
        alignment = self.normal_weight*(importance*normal_valid*(1.-cosine)).sum(-1)
        tactile_penetration, tactile_maximum = self.geometry.tactile_penetration(*frames[:2],rows)
        anchor_penetration = ((-2.-signed).relu().square()*mask).sum(-1)
        penetration = self.spec['weight_penetration']*(anchor_penetration+tactile_penetration)

        previous_local,previous_rotations,previous_mask = self._contact_query(self.hand.frames(previous),previous_rows)
        previous_normal = normalize(self._targets(previous_rows,'anchor_normal'),dim=-1)
        previous_normal = (previous_rotations.transpose(-1,-2)@previous_normal[...,None]).squeeze(-1)
        displacement = (local-previous_local)*1000
        drift = (displacement-(displacement*previous_normal).sum(-1,keepdim=True)*previous_normal).norm(dim=-1)
        sustained = mask&previous_mask&has_velocity[:,None]
        hold = self.spec['weight_hold']*(importance*sustained*(drift-self.spec['hold_slack_mm']).relu().square()).sum(-1)

        dt = (timestamps(rows,states)-timestamps(previous_rows,states)).to(states.dtype).mul(.001).clamp_min(self.spec['min_dt_s'])
        past_dt = (timestamps(previous_rows,states)-timestamps(older_rows,states)).to(states.dtype).mul(.001).clamp_min(self.spec['min_dt_s'])
        velocity = motion_delta(states,previous)/dt[:,None]*has_velocity[:,None]
        past_velocity = motion_delta(previous,older)/past_dt[:,None]
        acceleration = (velocity-past_velocity)/(.5*(dt+past_dt))[:,None]*has_acceleration[:,None]
        scale = self.action_scale(states)
        tau = self.spec['reference_dt_s']
        smooth_velocity = self.spec['weight_velocity']*(velocity*(tau/scale)).square().sum(-1)
        smooth_acceleration = self.spec['weight_acceleration']*(acceleration*(tau*tau/scale)).square().sum(-1)
        chain = frames[2][:,1:].reshape(-1,5,4,3)
        bones = normalize(chain[:,:,1:]-chain[:,:,:-1],dim=-1)
        desired_bones = normalize(self._targets(rows,'directions'),dim=-1)
        bone = .5*(bones-desired_bones).square().sum(-1).mean((-1,-2))
        primary = dict(contact_distance=distance,contact_normal=alignment,contact_hold=hold,
            penetration=penetration,smooth_velocity=smooth_velocity,smooth_acceleration=smooth_acceleration)
        return dict(primary=primary,bone=bone,active=mask,sdf_mm=signed,pad_mm=pad_distance,tangent_mm=tangent,
            normal_cosine=cosine,normal_valid=normal_valid,witness_local_m=hit,semantic_offset_mm=patch_distance*1000,
            penetration_max_mm=torch.maximum(tactile_maximum,(-signed).relu().amax(-1)),
            velocity=velocity,acceleration=acceleration,velocity_valid=has_velocity,acceleration_valid=has_acceleration,
            sustained=sustained,drift_mm=drift)

    @staticmethod
    def restored(detail):
        return detail['active']&(detail['sdf_mm']>=-2.)&(detail['sdf_mm']<=0.)&(
            band_error(detail['pad_mm'])<=.25)&(detail['tangent_mm']<=2.)

    def metrics(self, detail):
        parts = {name:value.mean() for name,value in detail['primary'].items()}
        mask = detail['active']
        normal = detail['normal_valid']
        sustained = detail['sustained']
        parts.update(total=sum(parts.values()),style_bone=detail['bone'].mean(),
            contact_recall=self.restored(detail).sum()/mask.sum().clamp_min(1),
            active_anchors_per_frame=mask.float().sum(-1).mean(),
            contact_band_error_mm=(band_error(detail['sdf_mm'])*mask).sum()/mask.sum().clamp_min(1),
            contact_normal_mean_deg=(detail['normal_cosine'].acos()*normal).sum()/normal.sum().clamp_min(1)*(180/math.pi),
            hold_drift_mm=(detail['drift_mm']*sustained).sum()/sustained.sum().clamp_min(1),
            penetration_max_mm=detail['penetration_max_mm'].max())
        return parts

    def trajectory_details(self, trajectory):
        return self.details(torch.cat(trajectory.commands),_continuous_history(trajectory))

    def trajectory_loss(self, trajectory):
        if not torch.is_grad_enabled():
            parts = self.metrics(self.trajectory_details(trajectory))
            return parts['total'],parts
        if len(trajectory.commands)!=1:
            raise ValueError('Contact-priority training requires one differentiable step after detached warmup')
        command = trajectory.commands[0]
        states = command.detach().requires_grad_()
        context = _continuous_history(trajectory)
        detail = self.details(states,context)
        scale = self.action_scale(states)
        gradients = {key:torch.autograd.grad(value.sum(),states,retain_graph=True)[0]*scale
            if value.requires_grad else torch.zeros_like(states) for key,value in detail['primary'].items()}
        primary = torch.stack(list(gradients.values()),1)
        bone = torch.autograd.grad(detail['bone'].sum(),states)[0]*scale
        projected,rank,leak = project_style(bone,primary)
        update = primary.sum(1)+self.spec['weight_bone']*projected
        parts = {name:value.detach() for name,value in self.metrics(detail).items()}
        trial_weight = self.spec['sdf_trial_weight']
        if trial_weight:
            with torch.no_grad():
                guide = gradients['contact_distance']+gradients['penetration']
                trial_step = -self.spec['sdf_trial_radius']*normalize(guide,dim=-1)
                trial = states+trial_step*scale
                trial[:,:20] = trial[:,:20].clamp(self.hand.low,self.hand.high)
                trial_detail = self.details(trial,context)
                improve = sum(trial_detail['primary'].values())<sum(detail['primary'].values())
                improve &= (trial_detail['primary']['contact_distance']+trial_detail['primary']['penetration']
                    <detail['primary']['contact_distance']+detail['primary']['penetration'])
                improve &= trial_detail['penetration_max_mm']<=detail['penetration_max_mm']+1.e-4
                improve &= ~(self.restored(detail)&~self.restored(trial_detail)).any(-1)
                actual = (states-trial)/scale*improve[:,None]
                update = update+trial_weight*actual
                parts['sdf_trial_acceptance'] = improve.float().mean()
        loss = parts['total']+((command-command.detach())*(update.detach()/scale)).sum(-1).mean()
        parts.update(total=loss,nullspace_rank=rank.float().mean(),nullspace_leak=leak.max(),
            style_retained=(projected.norm(dim=-1)/bone.norm(dim=-1).clamp_min(1.e-12)).mean())
        return loss,parts
