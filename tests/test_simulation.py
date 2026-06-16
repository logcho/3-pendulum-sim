import unittest
import numpy as np
from scipy.integrate import solve_ivp
from src.coupled_pendulums import CoupledPendulums
from src.triple_pendulum import TriplePendulum

class TestCoupledPendulums(unittest.TestCase):
    def setUp(self):
        self.cp = CoupledPendulums(m=(1.0, 1.0, 1.0), l=(1.0, 1.0, 1.0), k=(2.0, 2.0), g=9.81, D=(1.0, 1.0))

    def test_matrices_shape(self):
        M, K = self.cp.get_linear_matrices()
        self.assertEqual(M.shape, (3, 3))
        self.assertEqual(K.shape, (3, 3))
        self.assertTrue(np.allclose(M, M.T))
        self.assertTrue(np.allclose(K, K.T))

    def test_normal_modes(self):
        eigenvalues, frequencies, eigenvectors = self.cp.solve_normal_modes()
        self.assertEqual(len(eigenvalues), 3)
        self.assertEqual(len(frequencies), 3)
        self.assertEqual(eigenvectors.shape, (3, 3))
        
        # All frequencies should be positive
        self.assertTrue(np.all(frequencies > 0))
        
        # Verify first mode is in-phase (all components have same sign)
        v0 = eigenvectors[:, 0]
        self.assertTrue(np.all(v0 > 0) or np.all(v0 < 0))
        
        # Verify frequency of first mode is close to sqrt(g/l)/(2*pi)
        expected_f0 = np.sqrt(9.81 / 1.0) / (2 * np.pi)
        self.assertAlmostEqual(frequencies[0], expected_f0, places=4)

    def test_energy_conservation(self):
        # Displace slightly and integrate
        theta0 = np.radians([10.0, -5.0, 8.0])
        omega0 = [0.0, 0.0, 0.0]
        y0 = np.concatenate((theta0, omega0))
        
        t_span = (0, 5.0)
        sol = solve_ivp(self.cp.nonlinear_derivative, t_span, y0, rtol=1e-9, atol=1e-9)
        
        E_init = self.cp.get_total_energy(y0)
        
        # Verify energy conservation at each step
        for i in range(sol.y.shape[1]):
            E_current = self.cp.get_total_energy(sol.y[:, i])
            # Energy error should be very small
            relative_error = abs(E_current - E_init) / abs(E_init)
            self.assertLess(relative_error, 1e-6)

    def test_normal_mode_oscillation(self):
        # Initialize in Mode 2
        eigenvalues, frequencies, eigenvectors = self.cp.solve_normal_modes()
        mode_idx = 1
        freq = frequencies[mode_idx]
        v_mode = eigenvectors[:, mode_idx]
        
        # Initial angle is 0.05 * normalized eigenvector
        theta0 = 0.05 * (v_mode / np.max(np.abs(v_mode)))
        omega0 = [0.0, 0.0, 0.0]
        y0 = np.concatenate((theta0, omega0))
        
        # Integrate linear system
        t_span = (0, 3.0)
        t_eval = np.linspace(0, 3.0, 100)
        sol = solve_ivp(self.cp.linear_derivative, t_span, y0, t_eval=t_eval, rtol=1e-9, atol=1e-9)
        
        # For a single normal mode i, theta(t) should be theta(0) * cos(omega * t)
        omega = 2 * np.pi * freq
        for idx, t in enumerate(t_eval):
            expected_theta = theta0 * np.cos(omega * t)
            actual_theta = sol.y[:3, idx]
            np.testing.assert_allclose(actual_theta, expected_theta, atol=1e-5)


class TestTriplePendulum(unittest.TestCase):
    def setUp(self):
        self.tp = TriplePendulum(m=(1.0, 1.0, 1.0), l=(1.0, 1.0, 1.0), g=9.81)

    def test_matrices_shape(self):
        M, K = self.tp.get_linear_matrices()
        self.assertEqual(M.shape, (3, 3))
        self.assertEqual(K.shape, (3, 3))
        self.assertTrue(np.allclose(M, M.T))
        self.assertTrue(np.allclose(K, K.T))

    def test_normal_modes(self):
        eigenvalues, frequencies, eigenvectors = self.tp.solve_normal_modes()
        self.assertEqual(len(eigenvalues), 3)
        self.assertEqual(len(frequencies), 3)
        self.assertEqual(eigenvectors.shape, (3, 3))
        
        # All frequencies should be positive
        self.assertTrue(np.all(frequencies > 0))
        
        # Verify first mode is in-phase (all components have same sign)
        v0 = eigenvectors[:, 0]
        self.assertTrue(np.all(v0 > 0) or np.all(v0 < 0))

    def test_energy_conservation(self):
        # Displace slightly and integrate
        theta0 = np.radians([15.0, -10.0, 12.0])
        omega0 = [0.0, 0.0, 0.0]
        y0 = np.concatenate((theta0, omega0))
        
        t_span = (0, 5.0)
        sol = solve_ivp(self.tp.nonlinear_derivative, t_span, y0, rtol=1e-9, atol=1e-9)
        
        E_init = self.tp.get_total_energy(y0)
        
        # Verify energy conservation at each step
        for i in range(sol.y.shape[1]):
            E_current = self.tp.get_total_energy(sol.y[:, i])
            # Energy error should be very small
            relative_error = abs(E_current - E_init) / abs(E_init)
            self.assertLess(relative_error, 1e-6)

    def test_normal_mode_oscillation(self):
        # Initialize in Mode 1
        eigenvalues, frequencies, eigenvectors = self.tp.solve_normal_modes()
        mode_idx = 0
        freq = frequencies[mode_idx]
        v_mode = eigenvectors[:, mode_idx]
        
        # Initial angle is 0.02 * normalized eigenvector (keep small for linear regime)
        theta0 = 0.02 * (v_mode / np.max(np.abs(v_mode)))
        omega0 = [0.0, 0.0, 0.0]
        y0 = np.concatenate((theta0, omega0))
        
        # Integrate linear system
        t_span = (0, 3.0)
        t_eval = np.linspace(0, 3.0, 100)
        sol = solve_ivp(self.tp.linear_derivative, t_span, y0, t_eval=t_eval, rtol=1e-9, atol=1e-9)
        
        omega = 2 * np.pi * freq
        for idx, t in enumerate(t_eval):
            expected_theta = theta0 * np.cos(omega * t)
            actual_theta = sol.y[:3, idx]
            np.testing.assert_allclose(actual_theta, expected_theta, atol=1e-5)

if __name__ == '__main__':
    unittest.main()
