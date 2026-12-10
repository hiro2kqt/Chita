"""Single source of truth for the tripod robot model.

Version history: see releases/<version>/REPORT.md.

Every number that describes the physical robot lives here, with its source and
confidence. build.py turns it into MJCF; validate.py checks the result.
Edit this file, then run the loop (see README.md).

Units: SI (m, kg, N, Nm, rad, s, V, A) unless a name says otherwise.
Confidence tags: [spec] datasheet/retailer, [est] engineering estimate,
[meas] measured on hardware (none yet), [TODO] must be measured.
"""

from dataclasses import dataclass, field

G = 9.81
VERSION = "0.1.0"


# --------------------------------------------------------------------------
# Actuator: Feetech HD-1910-C001 (dual-shaft TTL bus servo, coreless, 1:320)
# Sources: Eckstein shop page (9 kg.cm @4.8 V, 34x20x23 mm, 30 g, 4-8.4 V),
# openelab / evelta listings (speed 0.137/0.109/0.088 s/60deg at 4.8/6/7.4 V,
# stall current 1.2/1.6/2.0 A, 10 kg.cm @6 V). No official Feetech datasheet
# retrieved yet.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Servo:
    name: str = "HD-1910-C001"
    size: tuple = (0.034, 0.020, 0.023)  # [spec] L x W x H; shaft along H
    shaft_from_end: float = 0.010         # [est] shaft centre to near short end
    mass: float = 0.030                   # [spec]
    v_nominal: float = 7.4                # 2S LiPo nominal; max rated 8.4 V [spec]
    stall_torque: float = 0.98            # [spec] 10 kg.cm @6 V; used as peak.
    # 7.4 V stall torque is not published; NOT extrapolated (conservative).
    no_load_speed: float = 11.9           # [spec] 0.088 s/60deg @7.4 V -> rad/s
    stall_current: float = 2.0            # [spec] @7.4 V
    idle_current: float = 0.03            # [est] electronics + holding, no load
    continuous_torque: float = 0.35       # [est] ~1/3 stall for hobby servos [TODO]
    armature: float = 0.002               # [est] reflected rotor inertia, as XL330 [TODO]
    damping: float = 0.05                 # [est] viscous, Nm.s/rad [TODO]
    frictionloss: float = 0.03            # [est] high-ratio metal gearbox [TODO]
    kp: float = 3.0                       # [est] firmware position gain, Nm/rad [TODO]
    backlash_deg: float = 1.0             # [est] metal gears; not modelled yet [TODO]
    latency_s: tuple = (0.010, 0.030)     # [est] bus + firmware delay range [TODO]


SERVO = Servo()


# --------------------------------------------------------------------------
# Materials (FDM printed)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    name: str
    density: float          # kg/m3, solid
    fill: float             # effective solid fraction of printed parts [est]
    allow_stress: float     # Pa, design allowable for printed parts [est]
    heat_limit_c: float     # glass transition / softening [spec-ish]


PLA = Material("PLA", 1240, 0.6, 15e6, 55)
PETG = Material("PETG", 1270, 0.6, 12e6, 75)
MATERIAL = PETG  # servo brackets warm up; PETG keeps stiffness above PLA's Tg


# --------------------------------------------------------------------------
# Electronics and power (lumped in the body)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Component:
    name: str
    mass: float
    size: tuple    # box L x W x H
    pos: tuple     # in body frame (centre)
    note: str = ""


BATTERY = Component("battery_2s_1000mAh", 0.070, (0.070, 0.035, 0.018), (-0.005, 0, 0.030),
                    "[est] 2S LiPo 1000 mAh 35C; 8.4 V full = servo max")
BATTERY_CAPACITY_AH = 1.0
BATTERY_C_RATING = 35      # continuous discharge; must cover all servos stalled
ELECTRONICS = [
    Component("mcu_esp32s3", 0.010, (0.040, 0.025, 0.008), (0.030, 0, 0.010), "[est] controller"),
    Component("bus_adapter", 0.008, (0.030, 0.020, 0.008), (0.030, 0.0, -0.002), "[est] TTL half-duplex"),
    Component("imu_bno085", 0.003, (0.020, 0.015, 0.003), (0.0, 0.0, 0.010), "[est] IMU at body centre"),
    Component("buck_5v", 0.008, (0.025, 0.020, 0.008), (-0.035, 0.0, 0.010), "[est] logic supply"),
    Component("power_switch_fuse", 0.010, (0.020, 0.015, 0.012), (-0.040, 0.025, 0.010), "[est]"),
]
WIRING_MASS_PER_SERVO = 0.003   # [est] bus cable + connectors per servo
WIRING_MASS_BODY = 0.015        # [est] main harness, battery leads
FASTENERS_PER_JOINT = 0.004     # [est] screws, horn, idler bearing


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Body:
    size: tuple = (0.110, 0.080, 0.036)   # outer box L x W x H
    wall: float = 0.0016                   # shell thickness


@dataclass(frozen=True)
class Leg:
    # Microduck-style joint order: hip yaw -> hip roll -> hip pitch -> knee -> ankle pitch.
    # Hip offsets follow Microduck's packing for the same servo footprint.
    yaw_to_roll: float = 0.026     # vertical, yaw axis (body bottom) to roll axis
    roll_to_pitch: float = 0.022   # vertical, roll axis to pitch axis
    thigh: float = 0.0525          # pitch axis to knee axis
    shank: float = 0.0525          # knee axis to ankle axis
    ankle_to_sole: float = 0.016   # ankle axis to sole
    foot: tuple = (0.060, 0.034, 0.004)  # foot plate L x W x H
    plate: tuple = (0.015, 0.003)  # link side plates: width, thickness (x2 per link)
    # Joint ranges (rad). Yaw is wide for the biped <-> spider switch.
    ranges: dict = field(default_factory=lambda: {
        "hip_yaw": (-1.8, 1.8),
        "hip_roll": (-0.5, 0.5),
        "hip_pitch": (-2.3, 1.6),
        "knee": (0.0, 2.6),
        "ankle_pitch": (-1.5, 1.5),
    })


BODY = Body()
LEG = Leg()

# Leg mounts: hip-yaw axis origin on the body surface (body frame, m) and the
# leg frame orientation (quat w x y z). In its own frame each leg hangs along
# -z, faces +x, and the hip yaw axis is +z. ankle False = no ankle servo (the
# shank ends in a fixed point tip).
# All three hang under the body with a vertical hip yaw axis, so turning the
# side legs' hip yaw ~90 deg switches them from biped (sagittal) to spider
# (lateral) without extra motors. The rear leg faces backward (tail / 3rd leg).
# (A front-corner layout for a vertical humanoid stance was tried 2026-12-10
# and dropped: it loses the spider stance.)
MOUNTS = {
    "left": dict(pos=(0.018, 0.034, -0.018), quat=(1.0, 0.0, 0.0, 0.0), ankle=True),
    "right": dict(pos=(0.018, -0.034, -0.018), quat=(1.0, 0.0, 0.0, 0.0), ankle=True),
    "rear": dict(pos=(-0.040, 0.0, -0.018), quat=(0.0, 0.0, 0.0, 1.0), ankle=False),
}

# Point tip for legs without an ankle: printed cap with a TPU/rubber end.
TIP_RADIUS = 0.008   # [est]
TIP_MASS = 0.004     # [est]

# Contact
FOOT_FRICTION = 0.9     # [est] TPU/rubber sole on wood/lino; randomise in training
FLOOR_FRICTION = 1.0


# --------------------------------------------------------------------------
# Poses, in joint space. trunk_pitch: body pitch about +y (+pi/2 = nose down).
# Per limb: yaw, roll, pitch, knee (rad); ankle "flat" = solved so the foot is
# level. balance: hip pitch of these limbs shifted so the CoM is over their
# soles. touch: hip pitch of these limbs solved so their sole just reaches the
# floor (after the other limbs are placed).
# --------------------------------------------------------------------------
H = 1.5707963
POSES = {
    # Biped stand: side legs slightly bent, rear leg folded up and back (tail).
    "STAND": dict(trunk_pitch=0.0, balance=("left", "right"), limbs={
        "left": dict(pitch=-0.35, knee=0.7),
        "right": dict(pitch=-0.35, knee=0.7),
        "rear": dict(pitch=-1.9, knee=0.6),
    }),
    # Spider crawl: side hips yawed out, thighs up, shanks down; rear leg back.
    "SPIDER": dict(trunk_pitch=0.0, limbs={
        "left": dict(yaw=H - 0.45, pitch=-2.0, knee=1.6),
        "right": dict(yaw=-(H - 0.45), pitch=-2.0, knee=1.6),
        "rear": dict(pitch=-2.0, knee=1.6),
    }),
}
BIPED_POSE = "STAND"     # used by the single-support (running) check
TRIPOD_POSE = "SPIDER"     # used by the lift-one-leg check

# Validation thresholds
TARGET_MASS = 1.0           # kg, upper bound for this servo class
# Running load cases on one foot, mid-stance and braking peaks happen at
# different times (typical running ground-reaction profiles) [est]:
RUN_PEAK_FACTOR = 2.5       # mid-stance: force toward the CoM, x body weight
RUN_BRAKE_VERTICAL = 1.5    # early stance: vertical force, x body weight
RUN_BRAKE_RATIO = 0.3       # early stance: braking force / vertical force
