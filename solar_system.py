import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter

# Physical constants

G = 6.673e-11
m_sun = 1.989e30
m_earth = 5.972e24
m_moon = 7.348e22

# Simulation parameters

dt = 3 * 3600          # 3 hours per physics step
steps_per_frame = 4    # 12 hours of simulation per animation frame

# Initial positions and velocities

pos_sun = np.array([0.0, 0.0], dtype=float)
vel_sun = np.array([0.0, 0.0], dtype=float)

pos_earth = np.array([1.496e11, 0.0], dtype=float)
vel_earth = np.array([0.0, 29783.0], dtype=float)

# Moon starts 384,400 km from Earth
pos_moon = pos_earth + np.array([3.844e8, 0.0])

# Moon's velocity relative to Earth ≈ 1022 m/s
vel_moon = vel_earth + np.array([0.0, 1022.0])


# Calculate acceleration

def compute_accelerations(p_sun, p_earth, p_moon):

    # Vectors between bodies
    r_se = p_earth - p_sun
    r_sm = p_moon - p_sun
    r_em = p_moon - p_earth

    # Distances
    d_se = np.linalg.norm(r_se)
    d_sm = np.linalg.norm(r_sm)
    d_em = np.linalg.norm(r_em)

    # Sun acceleration
    a_sun = (
        G * m_earth * r_se / d_se**3
        + G * m_moon * r_sm / d_sm**3
    )

    # Earth acceleration
    a_earth = (
        -G * m_sun * r_se / d_se**3
        + G * m_moon * r_em / d_em**3
    )

    # Moon acceleration
    a_moon = (
        -G * m_sun * r_sm / d_sm**3
        -G * m_earth * r_em / d_em**3
    )

    return a_sun, a_earth, a_moon

# Velocity Verlet integration

def physics_step():

    global pos_sun, pos_earth, pos_moon
    global vel_sun, vel_earth, vel_moon

    # Accelerations at current positions
    a_sun, a_earth, a_moon = compute_accelerations(
        pos_sun,
        pos_earth,
        pos_moon
    )

    # Update positions
    pos_sun += vel_sun * dt + 0.5 * a_sun * dt**2
    pos_earth += vel_earth * dt + 0.5 * a_earth * dt**2
    pos_moon += vel_moon * dt + 0.5 * a_moon * dt**2

    # Accelerations at new positions
    new_a_sun, new_a_earth, new_a_moon = compute_accelerations(
        pos_sun,
        pos_earth,
        pos_moon
    )

    # Update velocities
    vel_sun += 0.5 * (a_sun + new_a_sun) * dt
    vel_earth += 0.5 * (a_earth + new_a_earth) * dt
    vel_moon += 0.5 * (a_moon + new_a_moon) * dt


# Create two-panel figure

fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(14, 7)
)

fig.patch.set_facecolor("black")

# LEFT PANEL: Sun-Earth-Moon system

ax1.set_xlim(-2e11, 2e11)
ax1.set_ylim(-2e11, 2e11)

ax1.set_aspect("equal")

ax1.set_facecolor("black")

ax1.grid(
    color="gray",
    linestyle="--",
    linewidth=0.5,
    alpha=0.3
)

ax1.set_title(
    "Sun-Earth-Moon System",
    color="white"
)

# RIGHT PANEL: Earth-Moon system

# 1 million km wide viewing window
zoom = 6e8

ax2.set_xlim(-zoom, zoom)
ax2.set_ylim(-zoom, zoom)

ax2.set_aspect("equal")

ax2.set_facecolor("black")

ax2.grid(
    color="gray",
    linestyle="--",
    linewidth=0.5,
    alpha=0.3
)

ax2.set_title(
    "Earth-Moon System",
    color="white"
)

# LEFT PANEL PLOTS

(sun_plot,) = ax1.plot(
    [],
    [],
    "yo",
    markersize=16,
    label="Sun"
)

(earth_plot,) = ax1.plot(
    [],
    [],
    "bo",
    markersize=6,
    label="Earth"
)

(moon_plot,) = ax1.plot(
    [],
    [],
    "wo",
    markersize=3,
    label="Moon"
)

(earth_trail,) = ax1.plot(
    [],
    [],
    "b-",
    alpha=0.4,
    linewidth=1
)

(moon_trail,) = ax1.plot(
    [],
    [],
    "w--",
    alpha=0.3,
    linewidth=0.7
)

# RIGHT PANEL PLOTS

(earth_zoom,) = ax2.plot(
    [],
    [],
    "bo",
    markersize=10,
    label="Earth"
)

(moon_zoom,) = ax2.plot(
    [],
    [],
    "wo",
    markersize=5,
    label="Moon"
)

(moon_zoom_trail,) = ax2.plot(
    [],
    [],
    "w--",
    alpha=0.5,
    linewidth=1
)

# Legends

ax1.legend(
    loc="upper right",
    facecolor="darkgray",
    edgecolor="none"
)

ax2.legend(
    loc="upper right",
    facecolor="darkgray",
    edgecolor="none"
)

# Trail data

earth_x_data = []
earth_y_data = []

moon_x_data = []
moon_y_data = []

moon_relative_x = []
moon_relative_y = []

# Initialization

def init():

    # Left panel
    sun_plot.set_data(
        [pos_sun[0]],
        [pos_sun[1]]
    )

    earth_plot.set_data([], [])
    moon_plot.set_data([], [])

    earth_trail.set_data([], [])
    moon_trail.set_data([], [])

    # Right panel
    earth_zoom.set_data([], [])
    moon_zoom.set_data([], [])

    moon_zoom_trail.set_data([], [])

    return (
        sun_plot,
        earth_plot,
        moon_plot,
        earth_trail,
        moon_trail,
        earth_zoom,
        moon_zoom,
        moon_zoom_trail
    )

# Animation update

def update(frame):

    # Advance physics

    for _ in range(steps_per_frame):
        physics_step()

    # Store Sun-Earth-Moon positions

    earth_x_data.append(pos_earth[0])
    earth_y_data.append(pos_earth[1])

    moon_x_data.append(pos_moon[0])
    moon_y_data.append(pos_moon[1])

    # Calculate Moon position relative to Earth

    moon_relative = pos_moon - pos_earth

    moon_relative_x.append(moon_relative[0])
    moon_relative_y.append(moon_relative[1])

    # Limit trail lengths

    if len(earth_x_data) > 400:
        earth_x_data.pop(0)
        earth_y_data.pop(0)

    if len(moon_x_data) > 100:
        moon_x_data.pop(0)
        moon_y_data.pop(0)

    if len(moon_relative_x) > 200:
        moon_relative_x.pop(0)
        moon_relative_y.pop(0)

    
    # LEFT PANEL
    

    sun_plot.set_data(
        [pos_sun[0]],
        [pos_sun[1]]
    )

    earth_plot.set_data(
        [pos_earth[0]],
        [pos_earth[1]]
    )

    moon_plot.set_data(
        [pos_moon[0]],
        [pos_moon[1]]
    )

    earth_trail.set_data(
        earth_x_data,
        earth_y_data
    )

    moon_trail.set_data(
        moon_x_data,
        moon_y_data
    )
    
    # RIGHT PANEL

    # Earth is always at the center
    earth_zoom.set_data(
        [0],
        [0]
    )

    # Moon relative to Earth
    moon_zoom.set_data(
        [moon_relative[0]],
        [moon_relative[1]]
    )

    moon_zoom_trail.set_data(
        moon_relative_x,
        moon_relative_y
    )

    # Return all animated objects
    
    return (
        sun_plot,
        earth_plot,
        moon_plot,
        earth_trail,
        moon_trail,
        earth_zoom,
        moon_zoom,
        moon_zoom_trail
    )

# Create animation

ani = animation.FuncAnimation(
    fig,
    update,
    init_func=init,
    frames=730,
    interval=20,
    blit=True
)

plt.tight_layout()

writer = PillowWriter(fps=30)

ani.save(
    "sun_earth_moon_simulation.gif",
    writer=writer
)

plt.show()
