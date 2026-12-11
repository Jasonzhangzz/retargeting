from types import SimpleNamespace
import numpy as np
import torch
import trimesh
import warp as wp

from moxian_web.cart_open_loop import evaluate_open_loop
from moxian_web.cart_priority_geometry import SemanticContactGeometry
from moxian_web.cart_priority_loss import PriorityContactObjective, band_error, project_style
from moxian_web.cart_training import RolloutTrajectory


def test_signed_band_and_nullspace_preserve_each_priority_gradient():
    distances = torch.tensor([-4.,-2.,-1.,0.,1.5],requires_grad=True)
    loss = band_error(distances).square().sum()
    torch.testing.assert_close(torch.autograd.grad(loss,distances)[0],torch.tensor([-4.,0.,0.,0.,3.]))
    style = torch.tensor([[3.,4.,5.],[1.,2.,3.],[3.,4.,5.]])
    rows = torch.tensor([[[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.]],
        [[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]],[[1.,2.,3.],[2.,4.,6.],[1.,2.,3.000001]]])
    projected,rank,leak = project_style(style,rows)
    assert rank.tolist()==[2,0,1]
    torch.testing.assert_close(projected[:2],torch.tensor([[0.,0.,5.],[1.,2.,3.]]))
    assert float(leak.max())<1.e-6


class BoxHand:
    device = 'cpu'
    low = -torch.ones(20)
    high = torch.ones(20)

    def __init__(self):
        mesh = trimesh.creation.box(extents=[.04,.04,.02])
        triangles = mesh.triangles[mesh.face_normals[:,2]>.9]
        bases = np.broadcast_to(np.eye(3)[:,[1,2,0]],(21,3,3))
        self.surface = SimpleNamespace(bases=bases,complete_contact_surface=lambda owner:dict(triangles=triangles))
        solid = wp.Mesh(points=wp.array(mesh.vertices,dtype=wp.vec3,device='cpu'),
            indices=wp.array(mesh.faces.ravel().astype(np.int32),dtype=int,device='cpu'),support_winding_number=True)
        self.solid = solid
        self.collision = SimpleNamespace(mesh_ids=wp.array([solid.id]*21,dtype=wp.uint64,device='cpu'),
            lower=wp.array([mesh.bounds[0]]*21,dtype=wp.vec3,device='cpu'),
            upper=wp.array([mesh.bounds[1]]*21,dtype=wp.vec3,device='cpu'))

    @staticmethod
    def tensor(values):
        return torch.as_tensor(np.asarray(values),dtype=torch.float32)

    def frames(self,q):
        positions = q[:,None,20:23]+100*torch.arange(21)[None,:,None]*q.new_tensor([1.,0.,0.])
        rotations = torch.eye(3).expand(len(q),21,3,3)
        from moxian_web.cart_wrist import so3_exp
        direction = so3_exp(q[:,23:])[:,:,0]
        landmarks = torch.cat((positions[:,:1],direction[:,None]*torch.arange(1,21)[None,:,None]),1)
        return positions,rotations,landmarks


def targets(stamp, depth=.001, valid=True, epoch=0, x=.001):
    positions = torch.zeros(16,3)
    positions[0] = torch.tensor([x,0.,.01+depth])
    normals = torch.zeros_like(positions)
    normals[0,2] = 1.
    active = torch.zeros(16,dtype=torch.bool)
    active[0] = valid
    directions = torch.tensor([0.,1.,0.]).expand(5,3,3)
    return dict(timestamp_ms=stamp,stream_epoch=epoch,ik_valid=True,
        _card_targets=dict(anchor_position=positions,anchor_normal=normals,mask=active,force=active.float(),
            directions=directions,chart=torch.full((16,2),.5)),
        _cart_active_points=positions[active])


def test_native_sdf_gradients_guard_other_links_and_keep_the_witness_bounded():
    hand = BoxHand()
    geometry = SemanticContactGeometry(hand,5.)
    points = torch.zeros(3,16,3)
    points[:,0] = torch.tensor([[.001,0.,.011],[.001,0.,.007],[.018,0.,.011]])
    points.requires_grad_()
    desired = torch.zeros_like(points)
    desired[...,2] = 1.
    mask = torch.zeros(3,16,dtype=torch.bool)
    mask[:,0] = True
    hits,_,offsets = geometry.patch(points,desired,torch.full((3,16,2),.5),mask,1.)
    assert float(offsets.max())<=.005001 and hits[2,0,0]<.006
    signed = geometry.anchor_distance(points,mask)
    torch.testing.assert_close(signed[:,0]*1000,torch.tensor([1.,-3.,1.]),atol=1.e-5,rtol=0)
    slope = torch.autograd.grad(signed.sum(),points)[0]
    torch.testing.assert_close(slope[:,0,2],torch.ones(3))
    step = torch.zeros_like(points)
    step[:,0,2] = .00001
    numeric = (geometry.anchor_distance(points+step,mask)-geometry.anchor_distance(points-step,mask))/(2.e-5)
    torch.testing.assert_close(slope[...,2],numeric,atol=1.e-4,rtol=0)

    positions = torch.zeros(1,21,3)
    positions[0] = torch.arange(21)[:,None]*torch.tensor([.1,0.,0.])
    positions.requires_grad_()
    rotations = torch.eye(3).expand(1,21,3,3)
    loss,maximum = geometry.tactile_penetration(positions,rotations,[dict(_cart_active_points=torch.tensor([[.101,0.,.007]]))])
    torch.testing.assert_close(maximum,torch.tensor([3.]))
    torch.testing.assert_close(loss,torch.ones(1))
    gradient = torch.autograd.grad(loss.sum(),positions)[0]
    assert gradient[0,1,2]>0 and gradient[0,0].eq(0).all()


def test_priority_training_supplies_bone_gradient_without_altering_sdf_direction():
    hand = BoxHand()
    before = torch.zeros(1,26)
    command = before.clone().requires_grad_()
    first,second = targets(0.),targets(10.)
    trajectory = RolloutTrajectory([(command,[second],before,None,[first])],[{}],commands=[command])
    trajectory.previous_command = before
    objective = PriorityContactObjective(hand,bone_weight=0.,sdf_trial_weight=.05)
    reference,parts = objective.trajectory_loss(trajectory)
    reference_gradient = torch.autograd.grad(reference,command)[0]
    assert float(parts['sdf_trial_acceptance'])==1.
    objective.spec['weight_bone'] = .25
    loss,parts = objective.trajectory_loss(trajectory)
    gradient = torch.autograd.grad(loss,command)[0]
    torch.testing.assert_close(reference_gradient[:,20:23],gradient[:,20:23])
    assert reference_gradient[0,22]<0 and gradient[0,25]<0
    assert parts['nullspace_leak']<1.e-6 and parts['style_retained']>.99


def test_open_loop_carries_commands_and_temporal_losses_across_chunks(tmp_path):
    class Policy(torch.nn.Module):
        def initial_state(self,q):
            return q
        def forward(self,q,future_emf,**kwargs):
            delta = torch.zeros_like(q)
            delta[:,20] = (1.+future_emf[:,0,0])*.00001
            return delta
        def apply_delta(self,q,delta):
            return q+delta

    model = Policy()
    objective = PriorityContactObjective(BoxHand())
    rows = [targets(index*8.,depth=-.001,epoch=int(index>=21)) for index in range(40)]
    rows[0]['ik_valid'] = False
    initial = torch.zeros(len(rows),26)
    initial[:,20] = torch.arange(len(rows))*.0001
    stamps = np.asarray([row['timestamp_ms'] for row in rows])
    class Store:
        pass
    store = Store()
    store.values = dict(future_emf=torch.arange(len(rows),dtype=torch.float32)[:,None])
    store.stamps,store.cpu_stamps,store.initial_states = torch.from_numpy(stamps),stamps,initial
    args = (model,objective,[({'id':'train'},rows,{})],{'train':store},tmp_path)
    metrics = evaluate_open_loop(*args,'small',0,chunk_size=3)
    evaluate_open_loop(*args,'large',0,chunk_size=100)
    evaluate_open_loop(*args,'single',0,chunk_size=1)
    with np.load(tmp_path/'open_loop_small.npz') as small,np.load(tmp_path/'open_loop_large.npz') as large,np.load(tmp_path/'open_loop_single.npz') as single:
        for field in small.files:
            np.testing.assert_allclose(small[field],large[field],atol=1.e-8)
            np.testing.assert_allclose(single[field],large[field],atol=1.e-8)
        assert small['frame_index'].tolist()==list(range(2,12))+list(range(22,31))
        assert not small['velocity_valid'][[0,10]].any()
        assert small['acceleration_valid'][2] and small['acceleration_valid'][3]
    assert model.training
    assert metrics['contact_episodes']==2 and metrics['episode_complete_fraction']==1.
