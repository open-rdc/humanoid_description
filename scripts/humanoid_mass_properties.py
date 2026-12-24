"""Uniform-density mesh approximation for provisional simulation mass properties."""
import numpy as np


def uniform_mass_properties(vertices, faces, mass, allow_surface=False):
    import trimesh
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError('Mass must be finite and positive')
    mesh=trimesh.Trimesh(vertices=np.asarray(vertices),faces=np.asarray(faces),process=True)
    mesh.fix_normals(multibody=True)
    if mesh.is_watertight:
        if mesh.volume < 0:mesh.invert()
        if mesh.volume <= 0:raise ValueError('Mesh volume must be positive')
        mesh.density=mass/mesh.volume
        com=np.asarray(mesh.center_mass)
        inertia=np.asarray(mesh.moment_inertia)
        assumption='uniform_volume_density'
        volume=float(mesh.volume)
    else:
        if not allow_surface:
            raise ValueError('A closed mesh is required unless surface approximation is explicitly allowed')
        # Uniform thin shell: exact first/second moments of the triangles.
        triangles=np.asarray(mesh.triangles)
        areas=np.asarray(mesh.area_faces)
        if areas.sum()<=0:raise ValueError('Mesh surface area must be positive')
        weights=areas/areas.sum()
        com=(triangles.mean(axis=1)*weights[:,None]).sum(axis=0)
        outer=np.einsum('nki,nkj->nij',triangles,triangles)
        sums=triangles.sum(axis=1)
        second=((outer+np.einsum('ni,nj->nij',sums,sums))/12*weights[:,None,None]).sum(axis=0)
        covariance=second-np.outer(com,com)
        inertia=mass*(np.trace(covariance)*np.eye(3)-covariance)
        assumption='uniform_surface_density_thin_shell'
        volume=None
    eigenvalues,eigenvectors=np.linalg.eigh(inertia)
    if not np.isfinite(com).all() or not np.isfinite(inertia).all() or eigenvalues.min() <= 0:
        raise ValueError('Invalid mass properties')
    if np.linalg.det(eigenvectors)<0:eigenvectors[:,0]*=-1
    return {'center_of_mass':com,'inertia_tensor':inertia,'principal_inertia':eigenvalues,
            'principal_axes':eigenvectors,'volume':volume,
            'mass':float(mass),'watertight':bool(mesh.is_watertight),'assumption':assumption}
