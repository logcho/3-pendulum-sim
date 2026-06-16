import unittest
import numpy as np
from scipy.integrate import solve_ivp
from src.circular_coupled import CircularSprings

class TestCircularSprings(unittest.TestCase):
    def setUp(self):
        # Identical masses and springs
        self.cs = CircularSprings(m=(1.0, 1.0, 1.0), k=(3.0, 3.0, 3.0), alpha=(2.0*np.pi/3.0, 2.0*np.pi/3.0, 2.0*np.pi/3.0))

    def test_matrices_properties(self):
        M, K = self.cs.get_linear_matrices()
        self.assertEqual(M.shape, (3, 3))
        self.assertEqual(K.shape, (3, 3))
        # K should be symmetric
        self.assertTrue(np.allclose(K, K.T))
        # M should be diagonal
        self.assertTrue(np.allclose(M, np.diag(np.diag(M))))
        # Row sums of K must be exactly 0 (constant translation mode)
        self.assertTrue(np.allclose(np.sum(K, axis=1), 0.0))
        self.assertTrue(np.allclose(np.sum(K, axis=0), 0.0))

    def test_normal_modes(self):
        eigenvalues, frequencies, eigenvectors = self.cs.solve_normal_modes()
        self.assertEqual(len(eigenvalues), 3)
        self.assertEqual(len(frequencies), 3)
        self.assertEqual(eigenvectors.shape, (3, 3))
        
        # First eigenvalue should be exactly 0 (translation mode)
        self.assertAlmostEqual(eigenvalues[0], 0.0, places=6)
        
        # Verify rigid rotation mode eigenvector is [1, 1, 1] (in-phase uniform translation)
        v0 = eigenvectors[:, 0]
        # Normalize so max is 1.0
        v0_norm = v0 / np.max(np.abs(v0))
        np.testing.assert_allclose(v0_norm, np.array([1.0, 1.0, 1.0]), atol=1e-5)
        
        # Verify the other two eigenvalues are degenerate and equal to 3*k/m = 3*3.0/1.0 = 9.0 rad^2/s^2
        # (frequency = sqrt(9) / (2*pi) = 3 / (2*pi) ~ 0.477465 Hz)
        self.assertAlmostEqual(eigenvalues[1], 9.0, places=5)
        self.assertAlmostEqual(eigenvalues[2], 9.0, places=5)
        
        expected_f = 3.0 / (2.0 * np.pi)
        self.assertAlmostEqual(frequencies[1], expected_f, places=5)
        self.assertAlmostEqual(frequencies[2], expected_f, places=5)

    def test_energy_conservation(self):
        # Excite with a combination of relative positions and velocities
        theta_eq = np.array([0.0, 2.0*np.pi/3.0, 4.0*np.pi/3.0])
        theta0 = theta_eq + np.radians([10.0, -8.0, 5.0])
        omega0 = [0.1, -0.15, 0.05]
        y0 = np.concatenate((theta0, omega0))
        
        t_span = (0.0, 5.0)
        sol = solve_ivp(self.cs.nonlinear_derivative, t_span, y0, rtol=1e-9, atol=1e-9)
        
        E_init = self.cs.get_total_energy(y0)
        for i in range(sol.y.shape[1]):
            E_current = self.cs.get_total_energy(sol.y[:, i])
            relative_error = abs(E_current - E_init) / abs(E_init)
            self.assertLess(relative_error, 1e-6)

    def test_rigid_rotation_mode(self):
        # Displace system but give all masses equal initial velocities, no initial displacements
        theta_eq = np.array([0.0, 2.0*np.pi/3.0, 4.0*np.pi/3.0])
        omega_rot = 0.5 # 0.5 rad/s rigid rotation
        
        y0 = np.concatenate((theta_eq, [omega_rot, omega_rot, omega_rot]))
        
        t_span = (0.0, 4.0)
        t_eval = np.linspace(0.0, 4.0, 50)
        sol = solve_ivp(self.cs.nonlinear_derivative, t_span, y0, t_eval=t_eval, rtol=1e-9, atol=1e-9)
        
        # System should rotate uniformly: theta_i(t) = theta_eq_i + omega_rot * t
        for idx, t in enumerate(t_eval):
            expected_theta = theta_eq + omega_rot * t
            # Wrap to [0, 2*pi] to compare
            actual_theta = sol.y[:3, idx]
            diff = (actual_theta - expected_theta + np.pi) % (2 * np.pi) - np.pi
            np.testing.assert_allclose(diff, 0.0, atol=1e-5)
            
            # Velocities should remain constant at omega_rot
            np.testing.assert_allclose(sol.y[3:, idx], omega_rot, atol=1e-5)

if __name__ == '__main__':
    unittest.main()
