import unittest
from src.energy import Costs, standard_mlp_cost, pareto_indices

class EnergyTests(unittest.TestCase):
    def test_mlp_dense(self):
        self.assertAlmostEqual(Costs().energy_uj(203264), .9350144)
        self.assertAlmostEqual(standard_mlp_cost(4, .3245), 3.695944192)
        self.assertAlmostEqual(standard_mlp_cost(4, .3245, cached=True), .926228992)
    def test_pareto(self):
        self.assertEqual(pareto_indices([(80,.1), (81,.2), (87,.3), (86,.9)]), [0,1,2])
        self.assertEqual(pareto_indices([(1,1),(1,1)]), [0,1])
    def test_invalid(self):
        with self.assertRaises(ValueError): Costs(ac_pj=-1)
        with self.assertRaises(ValueError): Costs().energy_uj(-1)
        with self.assertRaises(ValueError): standard_mlp_cost(0, .2)

if __name__ == "__main__":
    unittest.main()
