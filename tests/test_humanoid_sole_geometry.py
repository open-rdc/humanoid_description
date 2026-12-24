import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from humanoid_sole_geometry import convex_support_vertices,padded_foot_support_vertices,verify_support_extrema


class SoleGeometryTests(unittest.TestCase):
    def test_support_matches_original_mesh_under_many_rotations(self):
        rng=np.random.default_rng(2);p=rng.normal(size=(150,3))
        hull=convex_support_vertices(p)
        directions=rng.normal(size=(200,3))
        np.testing.assert_allclose((p@directions.T).min(axis=0),(hull@directions.T).min(axis=0),atol=1e-12)
        self.assertLessEqual(len(hull),len(p))

    def test_bbox_can_create_false_low_corner_but_support_cannot(self):
        p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,.2],[1,0,.2],[0,1,.2]])
        direction=np.array([-1.,-1.,0.])
        self.assertEqual((convex_support_vertices(p)@direction).min(),-1)
        self.assertLess(np.array([1,1,0])@direction,(p@direction).min())

    def test_padding_and_flat_meshes_preserve_extrema(self):
        p=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[.5,.5,0]])
        q=np.array([[0,0,0],[0,0,1],[1,0,0]])
        padded,counts=padded_foot_support_vertices([p,q])
        self.assertEqual(padded.shape[0],2)
        self.assertLess(verify_support_extrema([p,q],padded),1e-12)
        self.assertEqual(len(counts),2)

    def test_invalid_geometry_rejected(self):
        with self.assertRaises(ValueError):convex_support_vertices([])
        with self.assertRaises(ValueError):convex_support_vertices([[float('nan'),0,0]])
        p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
        with self.assertRaises(ValueError):verify_support_extrema([p],np.zeros((1,1,3)))


if __name__=='__main__':unittest.main()
