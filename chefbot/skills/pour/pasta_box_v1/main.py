"""Side-grasp an upright rectangular pasta carton and tip its far lip over a supported sieve."""
import numpy as np

import cookkit as K
import bowl_motion as M
from carton_clearance import CartonClearance

UP = np.array([0., 0., 1.])


def carton_geometry(found, thickness, base_xy):
    pts = np.asarray(found["points"])
    top, bottom = found["top"], found["bottom"]
    height = top - bottom
    body = pts[(pts[:, 2] > bottom + .2 * height) & (pts[:, 2] < top - .2 * height), :2]
    if len(body) < 40 or not .10 < height < .37:
        return None
    center = np.median(body, axis=0)
    values, vectors = np.linalg.eigh(np.cov((body - center).T))
    if values[1] < 2 * values[0]:
        return None
    along, across = vectors[:, 1], vectors[:, 0]
    if np.dot(along, center - base_xy) < 0:
        along = -along
    if np.dot(across, center - found["cam"]["cam_to_odom"][:2, 3]) < 0:
        across = -across
    ends = np.percentile((body - center) @ along, [2, 98])
    sides = np.percentile((body - center) @ across, [2, 98])
    length = ends[1] - ends[0]
    if not max(.075, thickness * 1.3) < length < .23 or np.diff(sides).item() > thickness + .02:
        return None
    # The visible broad face supplies the near wall even when the rear wall is occluded.
    center = center + along * ends.mean() + across * (sides[0] + thickness / 2)
    forward = np.r_[along, 0.]
    grip = np.r_[center, bottom + .55 * height] - (.5 * length - .024) * forward
    lip = np.r_[center, top] + .5 * length * forward
    return grip, lip, forward, height


def pour_pose(R, grip_to_lip, forward, rim, height, theta):
    rotation = K.turn(np.cross(UP, forward), theta)
    lip = np.array(rim["center"], float)
    lip[2] = rim["top"] + max(.035, height * max(0., np.cos(theta)) + .035)
    return K.flange_for(rotation @ R, lip - rotation @ grip_to_lip)


def select_mesh_target(robot, rim, thickness):
    """Intersect the selected image ray with the rim plane, ignoring water depth."""
    for _ in range(3):
        reply = robot.request_review("Point to the center of the open mesh inside the sieve rim.",
                                     ["point", "return"], cameras=("wrist", "pole"))
        if reply["action"] != "point":
            return None
        origin = np.asarray(reply["origin"], float)
        direction = np.asarray(reply["direction"], float)
        if direction[2] >= -.08:
            continue
        distance = (rim["top"] - origin[2]) / direction[2]
        point = origin + distance * direction
        # Leave room for both ends of the dispensing edge and tracking error.
        if 0 < distance < 2 and np.linalg.norm(point[:2] - rim["center"][:2]) + thickness / 2 + .02 < rim["radius"]:
            return dict(rim, center=point.tolist())
    return None


def plan_pour(state, R, delta, forward, rim, height, thickness, tilt_deg, surface_z, path_clear=None):
    root = np.linalg.inv(K.planar(*state["base_pose_odom"]))
    joints = np.asarray(state["arm_q"])
    if np.max(abs(M.fk(joints) - root @ state["flange_pose_odom"])) > .025:
        return None
    angles = np.linspace(0., np.deg2rad(tilt_deg), int(np.ceil(tilt_deg / 3)) + 1)
    # Each diagonal tips toward a corner on the same open end. Pivot on that
    # corner so the low point of the mouth stays over the mesh.
    for diagonal in (0, 55, -55):
        direction = K.turn(UP, np.deg2rad(diagonal)) @ forward
        corner = delta + np.sign(diagonal) * thickness / 2 * np.cross(UP, forward)
        poses = [root @ pour_pose(R, corner, direction, rim, height, a) for a in angles]
        plan = M.plan(joints, poses, surface_z=surface_z, path_clear=path_clear)
        if plan is not None:
            return diagonal, plan
    return None


def plan_lift(start, target):
    pose = M.fk(start)
    path = [np.asarray(start)]
    # Keep the measured grasp orientation through the vertical lift.
    for z in np.linspace(pose[2, 3], target, max(2, int(np.ceil(abs(target-pose[2, 3])/.006))+1))[1:]:
        pose[2, 3] = z
        q = M.solve(pose, path[-1])
        if q is None or np.any(q <= M.LIMITS[:, 0]+.06) or np.any(q >= M.LIMITS[:, 1]-.06):
            return None
        path.append(q)
    return path


def run(robot, box_thickness_m=.045, grasp_force_n=12., tilt_deg=120., hold_s=2.):
    if not (.018 <= box_thickness_m <= .063 and 5 <= grasp_force_n <= 25
            and 90 <= tilt_deg <= 135 and .5 <= hold_s <= 6):
        return {"ok": False, "reason": "carton dimensions or pour settings outside supported range"}
    cameras = ("wrist", "pole")

    def approved(question):
        return robot.request_review(question, ["approve", "return"], cameras=cameras)["action"] == "approve"

    def stopped(reason):
        robot.request_review(reason + ". Inspect the current pose and grasp before recovery.",
                             ["return"], cameras=cameras)
        return {"ok": False, "reason": reason}

    state = robot.proprio()
    if state.get("gripper_closed_cmd") and state["gripper_width_m"] > K.EMPTY_W:
        return {"ok": False, "reason": "pickup requires an empty hand; existing grasp retained"}
    base = np.array(state["base_pose_odom"][:2])
    obs = K.look(robot, tag="pasta_setup")
    rim = K.find_container(robot, "mesh sieve strainer", obs)
    if rim is None or not box_thickness_m / 2 + .025 < rim["radius"] < .25:
        return stopped("Sieve rim missing or too narrow")
    pot = K.find_container(robot, "pot supporting the mesh sieve", obs, near_xy=rim["center"][:2])
    if (pot is None or not .04 < pot["radius"] < .30
            or np.linalg.norm(np.subtract(pot["center"][:2], rim["center"][:2])) > pot["radius"]):
        return stopped("Could not locate the supporting pot beneath the sieve")
    geometry = None
    for found in K.find(robot, "upright cardboard pasta box", obs):
        geometry = carton_geometry(found, box_thickness_m, base)
        if geometry is not None:
            break
    if geometry is None:
        return stopped("Carton faces and upright mouth could not be located")
    grip, lip, forward, height = geometry
    robot.log("carton grasp", grip.tolist(), "far lip", lip.tolist(), "sieve center", rim["center"])
    if not approved("Confirm empty hand, one upright open pasta box with the far short lip open, "
                    "and a supported empty sieve with a clear carry path."):
        return {"ok": False, "reason": "setup unconfirmed"}
    target = select_mesh_target(robot, rim, box_thickness_m)
    if target is None:
        return {"ok": False, "reason": "could not verify landing point inside mesh"}
    R = K.near_turn(robot, K.hand_frame(forward, np.cross(UP, forward)))
    pre = grip - .085 * forward
    opened = K.open_hand(robot)
    for _ in range(20):
        if opened["gripper_width_m"] >= box_thickness_m + .008:
            break
        opened = K.hold(robot, .2, 0)
    if opened["gripper_width_m"] < box_thickness_m + .008:
        return stopped("Gripper did not open wide enough")
    for label, point in (("pregrasp", pre), ("carton_grasp", grip)):
        if not K.move(robot, K.flange_for(R, point), 0, label=label)["reached"]:
            return stopped("Carton approach incomplete")
    grasp = K.grasp(robot, grasp_force_n)
    # A completed open command can briefly remain in telemetry after grasp().
    for _ in range(12):
        status = grasp.get("gripper_status") or {}
        if grasp["gripper_closed_cmd"] and not status.get("busy", True) and status.get("result") in (
                "held", "empty", "failed", "refused"):
            break
        grasp = K.hold(robot, .2, 1)
    width = grasp["gripper_width_m"]

    min_width = .55 * box_thickness_m
    if ((grasp.get("gripper_status") or {}).get("result") == "held"
            and .4 * box_thickness_m < width <= min_width
            and approved(f"Measured grasp width is {width*1000:.0f} mm. Are both pads seated on the carton?")):
        min_width = .4 * box_thickness_m

    def secure(p):
        status = p.get("gripper_status") or {}
        return (p["gripper_closed_cmd"] and not status.get("busy", True) and status.get("result") == "held"
                and min_width < p["gripper_width_m"] < box_thickness_m + .008
                and abs(p["gripper_width_m"] - width) < .009)

    if not secure(grasp):
        return stopped("Grasp did not settle around the carton")
    flange = np.asarray(grasp["flange_pose_odom"])
    R = flange[:3, :3]
    measured_grip = flange[:3, 3] + K.PADS * R[:, 2]
    delta = lip - measured_grip
    start = pour_pose(R, delta, forward, target, height, 0.)
    root = np.linalg.inv(K.planar(*grasp["base_pose_odom"]))
    initial = root @ grasp["flange_pose_odom"]
    if np.max(abs(M.fk(grasp["arm_q"]) - initial)) > .025:
        return stopped("Measured grasp and joint pose disagree")
    try:
        clearance = CartonClearance(grasp, grip, lip, forward, height, box_thickness_m, rim, pot, obs)
    except ValueError as exc:
        return stopped(str(exc))
    surface_z = clearance.support
    lift = plan_lift(grasp["arm_q"], initial[2, 3] + .04)
    pickup_clear = lambda qs: clearance.path_clear(qs, pickup=True)
    if lift is None or not pickup_clear(lift):
        return stopped("No clear vertical test lift; carton remains supported")
    raised_z = max(M.fk(lift[-1])[2, 3], start[2, 3] + .035)
    raise_path = plan_lift(lift[-1], raised_z)
    if raise_path is None or not clearance.path_clear(raise_path):
        return stopped("No clear raise path; carton remains supported")
    # Plan from the endpoint of the raise before the carton leaves its support.
    raised = dict(grasp, arm_q=raise_path[-1], flange_pose_odom=clearance.base @ M.fk(raise_path[-1]))
    choice = plan_pour(raised, R, delta, forward, target, height, box_thickness_m, tilt_deg,
                       surface_z, clearance.path_clear)
    if choice is None:
        return stopped("No clear joint path for carry, full tilt and upright return; carton remains supported")
    diagonal, (carry, arc, margin) = choice
    robot.save_checkpoint("carton_joint_plan", lift=lift, raise_carton=raise_path, carry=carry, tilt=arc, upright=arc[::-1])
    if not M.stream(robot, lift, secure, surface_z=surface_z, path_clear=pickup_clear):
        return stopped("Test lift tracking, clearance or grasp changed")
    if not approved("Confirm carton lifted securely, upright with its mouth clear."):
        return {"ok": False, "reason": "lift unconfirmed; grasp maintained"}
    if not M.stream(robot, raise_path, secure, surface_z=surface_z, path_clear=clearance.path_clear):
        return stopped("Raise tracking, clearance or grasp changed")
    robot.log("planned carton pour", "diagonal_deg", diagonal, "joint_margin_deg", np.rad2deg(margin))
    if not M.stream(robot, carry, secure, surface_z=surface_z, path_clear=clearance.path_clear):
        return stopped("Carton carry tracking or grasp changed")
    if not approved("Verify the selected dispensing edge or corner is over the mesh and the full tilt path is clear."):
        return {"ok": False, "reason": "pour alignment unconfirmed; carton held"}
    corner = delta + np.sign(diagonal) * box_thickness_m / 2 * np.cross(UP, forward)
    local_corner = R.T @ corner + [0., 0., K.PADS]

    def over_mesh(state):
        pose = np.asarray(state["flange_pose_odom"])
        mouth = pose[:3, 3] + pose[:3, :3] @ local_corner
        return secure(state) and np.linalg.norm(mouth[:2] - target["center"][:2]) <= .02

    if not over_mesh(robot.proprio()):
        return stopped("Measured dispensing lip missed the selected mesh point before tilt")
    if not M.stream(robot, arc, over_mesh, surface_z=surface_z, path_clear=clearance.path_clear):
        return stopped("Carton tracking or grasp changed during tilt")
    p = K.hold(robot, hold_s, 1)
    if not over_mesh(p):
        return stopped("Grasp or dispensing lip changed at full tilt")
    upright_axis = np.asarray(p["flange_pose_odom"])[:3, :3] @ R.T @ UP
    measured = float(np.rad2deg(np.arccos(np.clip(UP @ upright_axis, -1., 1.))))
    robot.log("measured carton wrist tilt (deg)", measured)
    if not M.stream(robot, arc[::-1], secure, surface_z=surface_z, path_clear=clearance.path_clear):
        return stopped("Carton upright return interrupted")
    if abs(measured - tilt_deg) > 4.:
        return stopped(f"Carton returned upright; measured wrist tilt was {measured:.1f} degrees")
    emptied = approved("Is the pasta in the sieve and the carton sufficiently empty?")
    return {"ok": emptied, "reason": "pour verified" if emptied else "pour unconfirmed", "carton_held_upright": True,
            "measured_tilt_deg": measured, "diagonal_deg": diagonal}
