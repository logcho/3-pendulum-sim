import numpy as np
import scipy.linalg as la

class CircularSprings:
    """
    Models three masses sliding on a frictionless circular ring of radius R.
    The masses are connected in a loop by three springs.
    The coordinate of each mass is its angular position theta_i (in radians).
    The springs connect:
      - Spring 12: mass 1 to mass 2 (rest angle alpha12)
      - Spring 23: mass 2 to mass 3 (rest angle alpha23)
      - Spring 31: mass 3 to mass 1 (rest angle alpha31)
    The sum of rest angles alpha12 + alpha23 + alpha31 should be 2*pi.
    """
    def __init__(self, m=(1.0, 1.0, 1.0), k=(3.0, 3.0, 3.0), alpha=(2.0*np.pi/3.0, 2.0*np.pi/3.0, 2.0*np.pi/3.0), R=1.0):
        """
        Parameters:
        -----------
        m : tuple of float
            Masses (m1, m2, m3) in kg.
        k : tuple of float
            Spring constants (k12, k23, k31) in N/m.
        alpha : tuple of float
            Rest angles (alpha12, alpha23, alpha31) in radians.
        R : float
            Radius of the circular ring in meters.
        """
        self.m = np.array(m, dtype=float)
        self.k = np.array(k, dtype=float)
        self.alpha = np.array(alpha, dtype=float)
        self.R = R
        
        # Ensure rest angles sum to 2*pi
        total_alpha = np.sum(self.alpha)
        if not np.isclose(total_alpha, 2.0 * np.pi):
            # Scale them to sum to 2*pi if there's a slight discrepancy
            self.alpha = self.alpha * (2.0 * np.pi / total_alpha)

    def get_linear_matrices(self):
        """
        Computes the mass matrix M and stiffness matrix K for the linearized system.
        The state coordinates are angular displacements from equilibrium q_i = R * delta_theta_i.
        
        M d^2(q)/dt^2 + K q = 0
        """
        m1, m2, m3 = self.m
        k12, k23, k31 = self.k

        # Mass matrix (diagonal in arc displacement coordinates)
        M = np.diag([m1, m2, m3])

        # Stiffness matrix in arc coordinates
        K = np.zeros((3, 3))
        K[0, 0] = k12 + k31
        K[0, 1] = -k12
        K[0, 2] = -k31

        K[1, 0] = -k12
        K[1, 1] = k12 + k23
        K[1, 2] = -k23

        K[2, 0] = -k31
        K[2, 1] = -k23
        K[2, 2] = k23 + k31

        return M, K

    def solve_normal_modes(self):
        """
        Solves the generalized eigenvalue problem:
            K * v = omega^2 * M * v
            
        Note: The first eigenvalue will be 0, representing the rigid rotation mode.
        
        Returns:
        --------
        eigenvalues : ndarray (3,)
            Omega^2 values sorted in ascending order.
        frequencies : ndarray (3,)
            Normal mode frequencies in Hertz (Hz), f = omega / (2 * pi).
        eigenvectors : ndarray (3, 3)
            Normalized eigenvectors as columns.
        """
        M, K = self.get_linear_matrices()
        
        # Solve generalized eigenvalue problem
        eigenvalues, eigenvectors = la.eigh(K, M)
        
        # Clip negative eigenvalues to 0 (the rigid rotation mode might be slightly negative due to numerical noise)
        eigenvalues = np.clip(eigenvalues, 0, None)
        frequencies = np.sqrt(eigenvalues) / (2 * np.pi)
        
        # Normalize eigenvectors such that v.T @ M @ v = I
        for i in range(3):
            scale = np.sqrt(eigenvectors[:, i].T @ M @ eigenvectors[:, i])
            eigenvectors[:, i] /= scale

        return eigenvalues, frequencies, eigenvectors

    def get_positions(self, theta):
        """
        Computes 2D Cartesian coordinates (x, y) of the three masses.
        """
        R = self.R
        x = R * np.cos(theta)
        y = R * np.sin(theta)
        return x, y

    def get_angle_differences(self, theta):
        """
        Computes the positive clockwise angle differences between adjacent masses:
          - diff12 = (theta2 - theta1) mod 2*pi
          - diff23 = (theta3 - theta2) mod 2*pi
          - diff31 = (theta1 - theta3) mod 2*pi
        """
        t1, t2, t3 = theta
        
        diff12 = (t2 - t1) % (2.0 * np.pi)
        diff23 = (t3 - t2) % (2.0 * np.pi)
        diff31 = (t1 - t3) % (2.0 * np.pi)
        
        return np.array([diff12, diff23, diff31])

    def linear_derivative(self, t, state):
        """
        Computes the state derivative for the linearized system.
        state = [d_theta1, d_theta2, d_theta3, omega1, omega2, omega3] (displacements from equilibrium)
        """
        d_theta = state[:3]
        omega = state[3:]

        M, K = self.get_linear_matrices()
        
        # d2(q)/dt^2 = -M^-1 K q
        # Since state coordinates are angles, and arc displacement is q = R * d_theta:
        # R * d2_theta = -M^-1 K (R * d_theta) => d2_theta = -M^-1 K d_theta
        d2theta = -la.solve(M, K @ d_theta)

        return np.concatenate((omega, d2theta))

    def nonlinear_derivative(self, t, state):
        """
        Computes the state derivative for the exact non-linear system.
        state = [theta1, theta2, theta3, omega1, omega2, omega3] (absolute angles)
        """
        theta = state[:3]
        omega = state[3:]

        m1, m2, m3 = self.m
        k12, k23, k31 = self.k
        a12, a23, a31 = self.alpha

        # Compute differences
        diffs = self.get_angle_differences(theta)
        d12, d23, d31 = diffs

        # Angular accelerations:
        # m_i * R^2 * \ddot{theta}_i = - \partial V / \partial \theta_i
        # R^2 cancels out:
        # \ddot{theta}_1 = k12 * (d12 - a12) / m1 - k31 * (d31 - a31) / m1
        d2theta1 = (k12 * (d12 - a12) - k31 * (d31 - a31)) / m1
        d2theta2 = (k23 * (d23 - a23) - k12 * (d12 - a12)) / m2
        d2theta3 = (k31 * (d31 - a31) - k23 * (d23 - a23)) / m3

        return np.array([omega[0], omega[1], omega[2], d2theta1, d2theta2, d2theta3])

    def get_total_energy(self, state):
        """
        Computes the total mechanical energy (T + V) of the circular spring system.
        state = [theta1, theta2, theta3, omega1, omega2, omega3]
        """
        theta = state[:3]
        omega = state[3:]
        
        m1, m2, m3 = self.m
        k12, k23, k31 = self.k
        a12, a23, a31 = self.alpha
        R = self.R

        # Kinetic energy: T = 0.5 * R^2 * sum(m_i * omega_i^2)
        T = 0.5 * R**2 * (m1 * omega[0]**2 + m2 * omega[1]**2 + m3 * omega[2]**2)

        # Potential energy: V = 0.5 * R^2 * sum(k_ij * (diff_ij - alpha_ij)^2)
        diffs = self.get_angle_differences(theta)
        d12, d23, d31 = diffs
        
        V = 0.5 * R**2 * (k12 * (d12 - a12)**2 + 
                          k23 * (d23 - a23)**2 + 
                          k31 * (d31 - a31)**2)

        return T + V
