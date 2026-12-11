"""Bounded anatomical pad witnesses and native, negative-inside solid SDF."""
import numpy as np
import torch
import warp as wp


OWNERS = (0, *(2+4*finger+segment for finger in range(5) for segment in range(3)))


@wp.func
def _pad_score(point: wp.vec3, hit: wp.vec3, normal: wp.vec3, desired: wp.vec3,
               centre: wp.vec3, normal_weight: float):
    delta = (point-hit)*1000.
    depth = wp.dot(delta,normal)
    violation = wp.max(depth,0.)+wp.max(-2.-depth,0.)
    tangent = wp.max(wp.length(delta-depth*normal)-1.,0.)
    angle = 1.-wp.clamp(wp.dot(normal,desired),-1.,1.)
    return violation*violation+.2*tangent*tangent+normal_weight*angle+10000.*wp.length_sq(hit-centre)


@wp.kernel(enable_backward=False)
def _patch_query(meshes: wp.array(dtype=wp.uint64), points: wp.array2d(dtype=wp.vec3),
        normals: wp.array2d(dtype=wp.vec3), seeds: wp.array2d(dtype=wp.vec3),
        active: wp.array2d(dtype=wp.bool), radius: float, normal_weight: float,
        hits: wp.array2d(dtype=wp.vec3), directions: wp.array2d(dtype=wp.vec3),
        offsets: wp.array2d(dtype=float), invalid: wp.array(dtype=int)):
    pose,region = wp.tid()
    if not active[pose,region]:
        return
    mesh = meshes[region]
    seed = seeds[pose,region]
    source = points[pose,region]
    desired = normals[pose,region]
    base = wp.mesh_query_point_no_sign(mesh,seed,2.)
    if not base.result:
        wp.atomic_add(invalid,0,1)
        return
    centre = wp.mesh_eval_position(mesh,base.face,base.u,base.v)
    centre_normal = wp.mesh_eval_face_normal(mesh,base.face)
    hit = centre
    normal = centre_normal
    score = _pad_score(source,hit,normal,desired,centre,normal_weight)
    delta = source-centre
    tangent = delta-wp.dot(delta,centre_normal)*centre_normal
    for sample in range(5):
        scale = 1.-.2*float(sample)
        probe = centre+tangent*wp.min(scale,scale*radius/wp.max(wp.length(tangent),1.e-9))
        if sample==0:
            probe = source
        candidate = wp.mesh_query_point_no_sign(mesh,probe,2.)
        if candidate.result:
            trial = wp.mesh_eval_position(mesh,candidate.face,candidate.u,candidate.v)
            trial_normal = wp.mesh_eval_face_normal(mesh,candidate.face)
            if wp.length_sq(trial-centre)<=radius*radius and wp.dot(trial_normal,centre_normal)>.5:
                trial_score = _pad_score(source,trial,trial_normal,desired,centre,normal_weight)
                if trial_score<score:
                    score = trial_score
                    hit = trial
                    normal = trial_normal
    hits[pose,region] = hit
    directions[pose,region] = normal
    offsets[pose,region] = wp.length(hit-centre)


@wp.struct
class _SignedPoint:
    distance: float
    normal: wp.vec3
    valid: int


@wp.func
def _signed_point(mesh: wp.uint64, point: wp.vec3):
    field = _SignedPoint()
    nearest = wp.mesh_query_point_sign_winding_number(mesh,point,2.)
    if nearest.result:
        hit = wp.mesh_eval_position(mesh,nearest.face,nearest.u,nearest.v)
        delta = point-hit
        length = wp.length(delta)
        field.distance = nearest.sign*length
        field.normal = wp.mesh_eval_face_normal(mesh,nearest.face)
        if length>1.e-7:
            field.normal = delta*(nearest.sign/length)
        field.valid = 1
    return field


@wp.kernel(enable_backward=False)
def _anchor_sdf(meshes: wp.array(dtype=wp.uint64), owners: wp.array(dtype=int),
        local: wp.array2d(dtype=wp.vec3), active: wp.array2d(dtype=wp.bool),
        distances: wp.array2d(dtype=float), normals: wp.array2d(dtype=wp.vec3),
        invalid: wp.array(dtype=int)):
    pose,region = wp.tid()
    if active[pose,region]:
        field = _signed_point(meshes[owners[region]],local[pose,region])
        distances[pose,region] = field.distance
        normals[pose,region] = field.normal
        if field.valid==0:
            wp.atomic_add(invalid,0,1)


@wp.kernel(enable_backward=False)
def _tactile_sdf(meshes: wp.array(dtype=wp.uint64), lower: wp.array(dtype=wp.vec3),
        upper: wp.array(dtype=wp.vec3), points: wp.array(dtype=wp.vec3), poses: wp.array(dtype=int),
        positions: wp.array2d(dtype=wp.vec3), rotations: wp.array2d(dtype=wp.mat33),
        depths: wp.array2d(dtype=float), normals: wp.array2d(dtype=wp.vec3),
        invalid: wp.array(dtype=int)):
    sample,owner = wp.tid()
    pose = poses[sample]
    point = wp.transpose(rotations[pose,owner])*(points[sample]-positions[pose,owner])
    low = lower[owner]
    high = upper[owner]
    if point[0]<low[0] or point[0]>high[0] or point[1]<low[1] or point[1]>high[1] or point[2]<low[2] or point[2]>high[2]:
        return
    field = _signed_point(meshes[owner],point)
    if field.valid==0:
        wp.atomic_add(invalid,0,1)
    elif field.distance<0.:
        depths[sample,owner] = -field.distance
        normals[sample,owner] = field.normal


def _wp(value, dtype):
    return wp.from_torch(value.detach().contiguous(),dtype=dtype)


def local_points(points, position, rotation):
    return (rotation.transpose(-1,-2)@(points-position)[...,None]).squeeze(-1)


class SemanticContactGeometry:
    def __init__(self, hand, radius_mm):
        self.hand = hand
        self.device = hand.device
        self.radius = radius_mm/1000
        self.meshes = []
        axes,low,high,base = [],[],[],[]
        for owner in OWNERS:
            triangles = np.asarray(hand.surface.complete_contact_surface(owner)['triangles'],np.float32)
            vertices = triangles.reshape(-1,3)
            self.meshes.append(wp.Mesh(points=wp.array(vertices,dtype=wp.vec3,device=self.device),
                indices=wp.array(np.arange(len(vertices),dtype=np.int32),dtype=int,device=self.device)))
            chart = hand.surface.bases[owner][:,[2,0]]
            projected = vertices@chart
            normal = hand.surface.bases[owner][:,1]
            axes.append(chart)
            low.append(projected.min(0))
            high.append(projected.max(0))
            base.append(normal*(vertices@normal).max())
        self.mesh_ids = wp.array([mesh.id for mesh in self.meshes],dtype=wp.uint64,device=self.device)
        self.owners = wp.array(OWNERS,dtype=int,device=self.device)
        self.axes,self.low,self.high,self.base = (hand.tensor(values) for values in (axes,low,high,base))

    def _check(self, invalid):
        if int(wp.to_torch(invalid)[0]):
            raise ValueError('Native CART contact/SDF query failed')

    def patch(self, points, desired, charts, active, normal_weight):
        chart = torch.lerp(self.low,self.high,charts)
        seeds = (self.axes@chart[...,None]).squeeze(-1)+self.base
        shape = points.shape[:2]
        hits = wp.zeros(shape,dtype=wp.vec3,device=self.device)
        normals = wp.zeros_like(hits)
        offsets = wp.zeros(shape,dtype=float,device=self.device)
        invalid = wp.zeros(1,dtype=int,device=self.device)
        wp.launch(_patch_query,shape,inputs=[self.mesh_ids,_wp(points,wp.vec3),_wp(desired,wp.vec3),
            _wp(seeds,wp.vec3),_wp(active,wp.bool),self.radius,normal_weight,hits,normals,offsets,invalid],device=self.device)
        self._check(invalid)
        return tuple(wp.to_torch(value) for value in (hits,normals,offsets))

    def anchor_distance(self, local, active):
        shape = local.shape[:2]
        distances = wp.zeros(shape,dtype=float,device=self.device)
        normals = wp.zeros(shape,dtype=wp.vec3,device=self.device)
        invalid = wp.zeros(1,dtype=int,device=self.device)
        wp.launch(_anchor_sdf,shape,inputs=[self.hand.collision.mesh_ids,self.owners,_wp(local,wp.vec3),
            _wp(active,wp.bool),distances,normals,invalid],device=self.device)
        self._check(invalid)
        return wp.to_torch(distances)+((local-local.detach())*wp.to_torch(normals)).sum(-1)

    def tactile_penetration(self, positions, rotations, rows):
        clouds = [row['_cart_active_points'] for row in rows]
        counts = [len(cloud) for cloud in clouds]
        points = torch.cat(clouds)
        zero = positions[:,0,0]*0
        if not len(points):
            return zero,zero
        count = torch.tensor(counts,device=self.device)
        poses = torch.arange(len(rows),device=self.device,dtype=torch.int32).repeat_interleave(count,output_size=len(points))
        shape = (len(points),positions.shape[1])
        depths = wp.zeros(shape,dtype=float,device=self.device)
        normals = wp.zeros(shape,dtype=wp.vec3,device=self.device)
        invalid = wp.zeros(1,dtype=int,device=self.device)
        collision = self.hand.collision
        wp.launch(_tactile_sdf,shape,inputs=[collision.mesh_ids,collision.lower,collision.upper,_wp(points,wp.vec3),
            _wp(poses,wp.int32),_wp(positions,wp.vec3),_wp(rotations,wp.mat33),depths,normals,invalid],device=self.device)
        self._check(invalid)
        depths = wp.to_torch(depths)*1000
        maximum = torch.zeros_like(zero).scatter_reduce_(0,poses.long(),depths.amax(-1),reduce='amax')
        sample,owners = (depths>2.).nonzero(as_tuple=True)
        pose = poses[sample].long()
        local = local_points(points[sample],positions[pose,owners],rotations[pose,owners])
        violation = depths[sample,owners]-2.-1000*((local-local.detach())*wp.to_torch(normals)[sample,owners]).sum(-1)
        squared = violation.square()
        mean = zero.index_add(0,pose,squared)/count.clamp_min(1)
        worst = torch.zeros_like(zero).scatter_reduce(0,pose,squared,reduce='amax')
        return .5*(mean+worst), maximum
