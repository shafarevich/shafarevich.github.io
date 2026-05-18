import numpy as np
from scipy.special import ellipj
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Required for 3D plotting
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.proj3d import proj_transform
from mpl_toolkits.mplot3d.art3d import Line3DCollection


# Vectorized ω calculation
def omega_vectorized(t, a, b, c, k, m):
    sn, cn, dn, _ = ellipj(k * t, m)
    return np.column_stack([a*cn, b*sn, c*dn])

# Parameters
a, b, c = 1.0, 1.5, 0.8
k, m = 1.2, 0.7
t = np.linspace(0, 5000, 450000)

# Compute trajectory
ω_traj = omega_vectorized(t, a, b, c, k, m)

# Create 3D plot
fig = plt.figure(figsize=(10, 8))
# ax = fig.add_subplot(111, projection='3d')  # Note: '111' means single subplot

# # Plot trajectory with time-based coloring
# sc = ax.scatter(
#     ω_traj[:,0], ω_traj[:,1], ω_traj[:,2], 
#     c=t, cmap='viridis', s=2, alpha=0.7
# )
# ax.plot(ω_traj[:,0], ω_traj[:,1], ω_traj[:,2], 'k-', lw=0.5, alpha=0.3)
# ax.set_xlabel('ω₁ (rad/s)')
# ax.set_ylabel('ω₂ (rad/s)')
# ax.set_zlabel('ω₃ (rad/s)')
# ax.set_title('Angular Velocity Trajectory (Jacobi Elliptic Solution)')

# # Add colorbar for time
# cbar = plt.colorbar(sc, ax=ax, shrink=0.7)
# cbar.set_label('Time (s)')

# # Ensure this line is present to display the plot!
# plt.show()

# Quaternion integration using ω(t)
def integrate_orientation(t, ω_traj):
    q = np.zeros((len(t), 4))
    q[0] = [1, 0, 0, 0]  # Initial orientation (no rotation)
    
    for i in range(1, len(t)):
        dt = t[i] - t[i-1]
        ω = ω_traj[i]
        
        # Quaternion derivative (from previous explanation)
        qdot = 0.5 * np.array([
            -ω[0]*q[i-1,1] - ω[1]*q[i-1,2] - ω[2]*q[i-1,3],
             ω[0]*q[i-1,0] + ω[2]*q[i-1,2] - ω[1]*q[i-1,3],
             ω[1]*q[i-1,0] - ω[2]*q[i-1,1] + ω[0]*q[i-1,3],
             ω[2]*q[i-1,0] + ω[1]*q[i-1,1] - ω[0]*q[i-1,2]
        ])
        q[i] = q[i-1] + qdot * dt
        q[i] /= np.linalg.norm(q[i])  # Normalize
    
    return q

# Compute orientation history
q_traj = integrate_orientation(t, ω_traj)

# Convert quaternions to rotation vectors for visualization
θ_traj = np.zeros((len(t), 3))
for i in range(len(t)):
    angle = 2 * np.arccos(q_traj[i,0])
    axis = q_traj[i,1:4] / np.sin(angle/2)
    θ_traj[i] = angle * axis

# Plot the orientation trajectory (static path)
ax = fig.add_subplot(111, projection='3d')
ax.plot(θ_traj[:,0], θ_traj[:,1], θ_traj[:,2], lw=1)
ax.set_xlabel('θ₁'); ax.set_ylabel('θ₂'); ax.set_zlabel('θ₃')
ax.set_title('Orientation Trajectory (Integrated)')

def update_view(i, ax, θ_traj):
    vec = θ_traj[i]
    r = np.linalg.norm(vec)
    if r < 1e-6:
        return ax,  # Avoid division by zero at the start
    azim = np.degrees(np.arctan2(vec[1], vec[0]))
    elev = np.degrees(np.arcsin(vec[2]/r))
    ax.view_init(elev=elev, azim=azim)
    return ax,

# Create the fly-around animation
ani = animation.FuncAnimation(
    fig, update_view, frames=range(0, len(θ_traj), 5),  # Adjust step for speed
    fargs=(ax, θ_traj), interval=250, blit=False

)

# Show the animation
plt.show()