import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.proj3d import proj_transform

# Configuration parameter
#show_only_first_frame = True  # Set to False to run full animation
show_only_first_frame = False  # Set to False to run full animation

# Helper functions
def normalize_vector(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v

def reflect_vector(v, normal):
    return v - 2 * np.dot(v, normal) * normal

# Set up hexacube "d"
offsets_d = np.array([
    #[-2, 0, 0],
    #[-1, 0, 0],
    #[-1, -2, 4],
    #[-1, -2, 2],
    #[-1, -2, 3],
    #[-4, 0, 0],
    #[-3, 0, 0],
    [-2, 0, 0],
    [-1, 0, 0],
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [2, 1, 0],
    [2, 1, 1],
    [2, 1, 2],
    #[3, 1, 1],
    #[3, 2, 1],
    #[3, 23, 2],  # Added sixth cube
    #[3, 3, 1],
    #[3, 3, 2],
    #[3, 0, 2],
    [2, 2, 2],
    [2, 2, 1]  
])

# Create hexacube "D" as a mirror of "d" across the yz-plane
offsets_D = np.copy(offsets_d)
offsets_D[:, 0] *= -1  # Mirror across x-axis

# Center of mass calculations
com_d_initial = offsets_d.mean(axis=0)
offsets_d_centered = offsets_d - com_d_initial
#center_d = offsets_d_centered
com_D_initial = offsets_D.mean(axis=0)
offsets_D_centered = offsets_D - com_D_initial
#center_D = offsets_D_centered

# Recalculate inertia tensors and principal axes for hexacube
I_d = np.zeros((3, 3))
R_m = np.diag([-1,1,1])
for r in offsets_d_centered:
    I_d += np.dot(r, r) * np.eye(3) - np.outer(r, r)
I_D = R_m @ I_d @ R_m
eigvals_d, eigvecs_d = np.linalg.eigh(I_d)
E_d = eigvecs_d * eigvals_d[np.newaxis, :]  # Principal axes for "d"
E_D = R_m @ E_d
#E_D = np.diag([-1, 1, 1]) @ E_d @ np.diag([-1, 1, 1])

# Quaternion functions
def normalize_quat(q):
    return q / np.linalg.norm(q)

def quat_mult(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def integrate_quat(q, omega, dt):
    omega_quat = np.array([0.0, *omega])
    dq = quat_mult(q, omega_quat) * 0.5
    return normalize_quat(q + dq * dt)

def quat_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ])

print(E_d)
θ_d_initial_q = (1,0,0,0) # zero intial roatio, but what is the format?
θ_d_initial_M = quat_to_rotmat(θ_d_initial_q)
print(θ_d_initial_M )
θ_D_initial_M = θ_d_initial_M
#raise SystemExit

# I_D = np.zeros((3, 3))
# for r in offsets_D_centered:
#     I_D += np.dot(r, r) * np.eye(3) - np.outer(r, r)
#eigvals_D, eigvecs_D = np.linalg.eigh(I_D)
#E_D = eigvecs_D  # Principal axes for "D"
#E_D = E_d @ np.diag([-1, 1, 1])  # Reflect across yz-plane (flip x axis)



# Ensure proper mirror relationship between principal axes
#E_D = E_d.copy()
#E_D[:, 0] *= -1  # Flip the x-components of the principal axes

# Mirror plane and positions
mirror_normal = np.array([1, 0, 0])
separation_offset = 2.2  # Reduced from 2.5 to bring pentacubes closer
initial_offset_d = np.array([separation_offset, 0, 0])
initial_offset_D = np.array([-separation_offset, 0, 0])

# Angular velocities (properly mirrored pseudovectors)
omega_body_d = np.array([.44, 1.288, -3.76])
# The reflected angular velocity in the body frame of D needs to account for the reflected axes
#omega_body_D = np.array([omega_body_d[0], omega_body_d[1], omega_body_d[2]])
omega_body_D = np.array([omega_body_d[0], -omega_body_d[1], -omega_body_d[2]])  # this one is for the model, it is correctly transformed
reversed_omega_body_D = -omega_body_D   # this one is for me to see, it's easier to compare against omega_body_d beacuse it's a pure reflection. I can eyeball this one better. It isn't used really otherwise.
omega_trail_d = []


# Build cube mesh
def build_pentacube_mesh(offsets, principal_axes):
    cube_verts = 0.5 * np.array([
        [-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
        [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]
    ])
    faces = np.array([
        [0,1,2,3], [4,5,6,7], [0,1,5,4],
        [1,2,6,5], [2,3,7,6], [3,0,4,7]
    ])
    all_verts = []
    all_faces = []
    for i, offset in enumerate(offsets):
        verts = cube_verts + offset
        verts_rotated = verts @ principal_axes.T   #Here's a good place to start changing to θ_d_initial_M
        all_verts.append(verts_rotated)
        all_faces.append(faces + 8 * i)
    return np.vstack(all_verts), np.vstack(all_faces)

# Initial quaternions - now aligned with principal axes
q_d_initial = np.array([1.0, 0.0, 0.0, 0.0])  # No initial rotation
q_D_initial = np.array([1.0, 0.0, 0.0, 0.0])  # No initial rotation

# Build meshes - this already includes the principal axes rotation
verts_d, faces_d = build_pentacube_mesh(offsets_d_centered, θ_d_initial_M)
verts_D, faces_D = build_pentacube_mesh(offsets_D_centered, θ_D_initial_M)

# Mirror plane drawing function
def draw_mirror(ax, size=3):
    y = np.linspace(-size, size, 2)
    z = np.linspace(-size, size, 2)
    Y, Z = np.meshgrid(y, z)
    X = np.zeros_like(Y)
    ax.plot_surface(X, Y, Z, alpha=0.2, color='gray')

def draw_axes(ax, rotation_matrix, origin, length=1.0):
    # X-axis (red)
    draw_vector(ax, rotation_matrix[:, 0], origin, color='r', length=.21)
    # Y-axis (green)
    draw_vector(ax, rotation_matrix[:, 1], origin, color='g', length=.21)
    # Z-axis (blue)
    draw_vector(ax, rotation_matrix[:, 2], origin, color='b', length=.21)


# Animation setup
dt = 0.05
steps = 500
q_d = q_d_initial.copy()
q_D = q_D_initial.copy()

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

def draw_vector(ax, v, origin, color='r', length=0.5):
    ax.quiver(origin[0], origin[1], origin[2], v[0], v[1], v[2],
              length=length, color=color, arrow_length_ratio=0.1)

def draw_first_frame():
    ax.clear()
    draw_mirror(ax)

    cube_verts = 0.5 * np.array([
        [-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
        [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]
    ])
    faces = np.array([
        [0,1,2,3], [4,5,6,7], [0,1,5,4],
        [1,2,6,5], [2,3,7,6], [3,0,4,7]
    ])

    rotated_verts_d_all = []
    for offset in offsets_d_centered:
        rotated_verts = (cube_verts + offset) @ θ_d_initial_M.T + com_d_initial + initial_offset_d
        rotated_verts_d_all.append(rotated_verts)
    rotated_verts_d_stacked = np.vstack(rotated_verts_d_all)
    center_d = com_d_initial + initial_offset_d
    #draw_vector(ax, omega_body_d @ np.linalg.inv(E_d), center_d, color='r', length=1.0) # Transform omega to world frame
    draw_vector(ax, omega_body_d, center_d, color='orange', length=1.0) # Transform omega to world frame

    reflected_verts_D_all = []
    for offset in offsets_d_centered:  # Use original offsets and then reflect
        rotated_verts = (cube_verts + offset) @ θ_d_initial_M.T # Rotate by original principal axes
        reflected_rotated_verts = rotated_verts * np.array([-1, 1, 1]) # Reflect across yz-plane
        translated_reflected_verts = reflected_rotated_verts + com_D_initial + initial_offset_D
        reflected_verts_D_all.append(translated_reflected_verts)
    reflected_verts_D_stacked = np.vstack(reflected_verts_D_all)
    center_D = com_D_initial + initial_offset_D
    #draw_vector(ax, omega_body_D @ np.linalg.inv(E_D), center_D, color='g'θ_d_initial_M, length=1.0) # Transform omega to world frame
    draw_vector(ax, reversed_omega_body_D, center_D, color='b', length=1.0) # Transform omega to world frame


    # Draw hexacube 'd'
    start_index = 0
    for _ in range(len(offsets_d)):
        poly3d_d = [[rotated_verts_d_stacked[i] for i in faces[face_index] + start_index] for face_index in range(6)]
        ax.add_collection3d(Poly3DCollection(poly3d_d, facecolors='darkmagenta', edgecolors='k', linewidths=0.5, alpha=0.8))
        start_index += 8

    # Draw hexacube 'D'
    start_index = 0
    for _ in range(len(offsets_D)):
        poly3d_D = [[reflected_verts_D_stacked[i] for i in faces[face_index] + start_index] for face_index in range(6)]
        ax.add_collection3d(Poly3DCollection(poly3d_D, facecolors='mediumorchid', edgecolors='k', linewidths=0.5, alpha=0.8))
        start_index += 8

    ax.set_xlim(-6, 6)
    ax.set_ylim(-3, 3)
    ax.set_zlim(-3, 3)
    ax.set_box_aspect([6, 3, 3])
    ax.set_title("Initial Frame (Paused)")

def init():
    if show_only_first_frame:
        draw_first_frame()
    return []

def animate(i):
    if show_only_first_frame:
        return []  # Don't update anything when paused

    global q_d, q_D

    ax.clear()
    draw_mirror(ax)

    R_d = quat_to_rotmat(q_d)
    R_D = quat_to_rotmat(q_D)
    
    # Current positions
    rotated_verts_d = verts_d @ R_d.T + com_d_initial + initial_offset_d
    rotated_verts_D = verts_D @ R_D.T + com_D_initial + initial_offset_D
    
    # Draw hexacubes
    for j in range(len(offsets_d)):
        poly3d = [[rotated_verts_d[vert] for vert in faces_d[face_index]] for face_index in range(j * 6, (j + 1) * 6)]
        ax.add_collection3d(Poly3DCollection(poly3d, facecolors='darkmagenta', edgecolors='k', linewidths=0.5, alpha=0.8))

    for j in range(len(offsets_D)):
        poly3d = [[rotated_verts_D[vert] for vert in faces_D[face_index]] for face_index in range(j * 6, (j + 1) * 6)]
        ax.add_collection3d(Poly3DCollection(poly3d, facecolors='mediumorchid', edgecolors='k', linewidths=0.5, alpha=0.8))

    ax.set_xticks(range(-6,7))
    ax.set_xlim(-6, 6)
    ax.set_ylim(-3, 3)
    ax.set_zlim(-3, 3)
    ax.set_box_aspect([6, 3, 3])
    ax.set_title(f"Frame {i+1}/{steps}")


    # Compute current world-frame angular velocity from body frame
    omega_world_d = R_d @ omega_body_d
    omega_world_D = R_D @ omega_body_D

    # Angular momentum in world frame
    center_d = com_d_initial + initial_offset_d
    center_D = com_D_initial + initial_offset_D
    L_body_d = I_d @ omega_body_d
    L_body_D = I_D @ omega_body_D
    L_world_d = R_d @ L_body_d
    L_world_D= R_D @ L_body_D
    print(L_world_d)
    print(L_world_D)
    draw_vector(ax, L_world_d, center_d, color='cyan', length=1.0)
    draw_vector(ax, L_world_D, center_D, color='r', length=1.0)

    # Trail for omega vector
    omega_tip = center_d + omega_world_d
    omega_trail_d.append(omega_tip)
    if len(omega_trail_d) > 100:
        omega_trail_d.pop(0)
    trail = np.array(omega_trail_d)
    ax.plot(trail[:,0], trail[:,1], trail[:,2], color='orange', linewidth=1)

   # draw_axes(ax, E_d, center_d, length=2.5)
   # draw_axes(ax, -E_d * np.array([1, -1, -1]), center_D, length=2.5)  # Reflect principal axes correctly


    draw_axes(ax, R_d @ E_d, center_d, length=.75)
    draw_axes(ax, R_D @ E_D, center_D, length=.75)

    draw_vector(ax, omega_world_d, center_d, color='orange', length=.10)
    draw_vector(ax, omega_world_D, center_D, color='b', length=.10)

    omega_tip = center_d + omega_world_d
    omega_trail_d.append(omega_tip)

    # Keep trail length reasonable
    if len(omega_trail_d) > 100:
        omega_trail_d.pop(0)

    # Draw the trail
    trail = np.array(omega_trail_d)
    ax.plot(trail[:,0], trail[:,1], trail[:,2], color='orange', linewidth=1)


    # Update orientations
    q_d = integrate_quat(q_d, omega_body_d, dt)
    q_D = integrate_quat(q_D, omega_body_D, dt)
    R_d = quat_to_rotmat(q_d)
    R_D = quat_to_rotmat(q_D)


    return []

# Create animation
if show_only_first_frame:
    # Just show static first frame
    draw_first_frame()
    plt.show()
else:
    # Run full animation
    animate(0)
    ani = animation.FuncAnimation(
        fig, animate, frames=steps,
        #init_func=init,
        interval=200,
        blit=False,
    )
    plt.show()