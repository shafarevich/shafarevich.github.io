import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ellipj  # Jacobi elliptic functions

# Define the Jacobi elliptic function equations
def jacobi_equations(t, a, b, c, k, m):
    """
    Returns the angular velocity components using Jacobi elliptic functions
    t: time array
    a, b, c: amplitude parameters (depend on initial conditions and moments of inertia)
    k: frequency parameter
    m: modulus parameter (0 ≤ m ≤ 1)
    """
    sn, cn, dn, _ = ellipj(t * k, m)
    omega_1 = a * cn
    omega_2 = b * sn
    omega_3 = c * dn
    return omega_1, omega_2, omega_3

# Time vector
t = np.linspace(0, 10, 500)

# Example parameters (you'll need to adjust these based on your specific case)
a, b, c = 1, 1.2, 0.8  # Amplitudes
k = 1                  # Frequency parameter
m = 0.5                # Modulus parameter (must be between 0 and 1)

# Calculate omega values
omega_1, omega_2, omega_3 = jacobi_equations(t, a, b, c, k, m)

# Plotting
plt.figure(figsize=(12, 7))
plt.plot(t, omega_1, label='ω₁(t) = a·cn(kt, m)', linewidth=2)
plt.plot(t, omega_2, label='ω₂(t) = b·sn(kt, m)', linewidth=2)
plt.plot(t, omega_3, label='ω₃(t) = c·dn(kt, m)', linewidth=2)
plt.xlabel('Time (t)', fontsize=12)
plt.ylabel('Angular Velocity Components', fontsize=12)
plt.title('Jacobi Elliptic Function Solution for ω(t)', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()