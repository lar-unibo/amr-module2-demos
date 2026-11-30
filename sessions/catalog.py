"""
The course and its demos, in lecture order.
===========================================

One part of the site per lecture. A demo names its lecture, its position in
the lecture, the slides it belongs to, and its session class
("module:Class" inside `sessions`); its page files are
`web/lessons/<id>.html` and `web/js/demos/<id>.js`.

`tools/build_site.py` writes this structure to `catalog.json`, so the menu
renders without waiting for Python.
"""
from __future__ import annotations

COURSE = {
    "title": "Autonomous and Mobile Robotics M · Module 2",
    "subtitle": "Interactive demos for the lectures",
    "author": "Alessio Caporali",
    "affiliation": "DEI - LAR, University of Bologna",
    "programme": "Second cycle degree in Automation Engineering, 2026/2027",
    "url": "https://www.unibo.it/en/study/course-units-transferable-skills-moocs/course-unit-catalogue/course-unit/2026/529948",
}

LECTURES = [
    {"id": "sensors", "number": 1, "title": "Sensors overview",
     "summary": "camera model, lens distortion, and stereo"},
    {"id": "visual-servoing", "number": 2, "title": "Visual servoing",
     "summary": "interaction matrix, PBVS and IBVS, depth, stability"},
    {"id": "grasping", "number": 3, "title": "Grasping",
     "summary": "form and force closure, point-cloud registration and ICP, grasp selection"},
    {"id": "task-priority", "number": 4, "title": "Redundant robots and task priority",
     "summary": "self-motions, null-space projection, successive and augmented projections, stability, task activation"},
    {"id": "motion-planning", "number": 5, "title": "Motion planning",
     "summary": "configuration space, collision detection, RRT and PRM, trajectory optimization with TrajOpt"},
]

_ENTRIES = [
    # ---- lecture 1: sensors overview (vision part)
    {"id": "projection", "lecture": "sensors", "number": 1,
     "title": "Image formation: central projection",
     "summary": "Project a scene through a pinhole camera, move the camera, and see why the depth is "
                "lost; the thin-lens equation.",
     "concepts": ["$x=fX/Z$", "${}^C\\vT_0$", "depth lost"],
     "slides": "13-18",
     "session": "projection:ProjectionSession"},
    {"id": "pixels", "lecture": "sensors", "number": 2,
     "title": "Pixels, camera matrix and homography",
     "summary": "From the image plane to pixels with the intrinsic matrix K; the 3x4 camera matrix "
                "and the homography of a plane.",
     "concepts": ["$\\vK$", "$\\vC=\\vK[\\vI|\\mathbf 0]\\,{}^C\\vT_0$", "$\\vH$"],
     "slides": "19-23",
     "session": "pixels:PixelsSession"},
    {"id": "distortion", "lecture": "sensors", "number": 3,
     "title": "Lens distortion",
     "summary": "Radial (barrel, pincushion) and tangential distortion of a grid, and its correction.",
     "concepts": ["$k_1,k_2,k_3$", "$p_1,p_2$", "barrel / pincushion"],
     "slides": "27-29",
     "session": "distortion:DistortionSession"},
    {"id": "stereo", "lecture": "sensors", "number": 4,
     "title": "Stereo: depth from two cameras",
     "summary": "Two cameras see a point along two rays: the shift between the images (disparity) "
                "gives its depth, in steps that grow with distance. Then from pixels to 3-D points.",
     "concepts": ["$\\vP_C=Z\\vK^{-1}\\tilde{\\vp}$", "$Z=bf'/d$", "$\\Delta Z\\propto Z^2$"],
     "slides": "41-44",
     "session": "stereo:StereoSession"},
    # ---- lecture 2: visual servoing
    {"id": "pbvs", "lecture": "visual-servoing", "number": 1,
     "title": "PBVS: position-based visual servoing",
     "summary": "Drive the camera to the desired pose using its estimated 3-D pose: a straight line "
                "in 3-D, while the image paths are not controlled.",
     "concepts": ["${}^d\\vT_c\\to\\vI$", "$\\theta\\vm$", "straight line"],
     "slides": "11-19",
     "session": "pbvs:PBVSSession"},
    {"id": "interaction", "lecture": "visual-servoing", "number": 2,
     "title": "Interaction matrix of a point",
     "summary": "Move the camera and compare the image motion of a point with its "
                "first-order prediction from the interaction matrix.",
     "concepts": ["$\\dot{\\vs}=\\vL_p\\vv_c$", "depth $Z$", "null space"],
     "slides": "25-29",
     "session": "interaction:InteractionSession"},
    {"id": "four-points", "lecture": "visual-servoing", "number": 3,
     "title": "Why 4 points?",
     "summary": "With three points, up to four camera poses see the same image: IBVS can stop at a "
                "wrong pose with e = 0. A fourth point removes the ambiguity.",
     "concepts": ["P3P", "4 solutions", "$\\ve=\\mathbf 0$ at a wrong pose"],
     "slides": "30",
     "session": "four_points:FourPointsSession"},
    {"id": "ibvs", "lecture": "visual-servoing", "number": 4,
     "title": "IBVS: control law and its issues",
     "summary": "Servo four image points to their desired positions; compare the choices of the "
                "interaction matrix on rotations about the optical axis (camera retreat).",
     "concepts": ["$\\vv_c=-\\lambda\\Lhp\\ve$", "camera retreat", "$\\vL(\\vs)$, $\\vL(\\vs^{*})$, mean"],
     "slides": "31-32, 36",
     "session": "ibvs:IBVSSession"},
    {"id": "depth", "lecture": "visual-servoing", "number": 5,
     "title": "Depth: guess or estimate",
     "summary": "The interaction matrix needs the depth Z. Use a constant guess or estimate it online "
                "from the camera and image motion; compare with the true depths.",
     "concepts": ["$\\hat Z$", "$\\hat Z/Z$ scaling", "online least squares"],
     "slides": "33-34",
     "session": "depth:DepthSession"},
    {"id": "comparison", "lecture": "visual-servoing", "number": 6,
     "title": "PBVS vs IBVS",
     "summary": "Same start, same camera: PBVS gives a straight 3-D path, IBVS straight image paths. "
                "With a wrong calibration, only IBVS still reaches the goal.",
     "concepts": ["image paths", "calibration errors", "final pose error"],
     "slides": "35",
     "session": "comparison:ComparisonSession"},
    {"id": "stability", "lecture": "visual-servoing", "number": 7,
     "title": "Stability of IBVS",
     "summary": "Follow the 6-D error the controller acts on, check the conditions of the slides, and "
                "make the camera stop with an error it cannot see.",
     "concepts": ["$\\ve'=\\Lhp\\ve$", "$\\Lhp\\vL>0$", "$\\Null(\\Lhp)$"],
     "slides": "38-39",
     "session": "stability:StabilitySession"},
    # ---- lecture 3: grasping
    {"id": "closure", "lecture": "grasping", "number": 1,
     "title": "Form and force closure",
     "summary": "Place fingers on a planar object and test whether the grasp prevents any motion: "
                "without friction (form closure) or with friction cones (force closure). "
                "Add the weight to see how hard the fingers must squeeze.",
     "concepts": ["$G$", "$w+G\\lambda=0$", "$G^T\\nu_B\\geq 0\\Rightarrow\\nu_B=0$", "friction cone"],
     "slides": "8, 23-30",
     "session": "closure:ClosureSession"},
    {"id": "registration", "lecture": "grasping", "number": 2,
     "title": "Registration with known correspondences",
     "summary": "Align model points with noisy scene points in closed form: centroids, "
                "cross-covariance, SVD, and the correction that keeps R a rotation.",
     "concepts": ["$M=\\sum_i\\tilde s_i\\tilde m_i^T$", "$R^*=UDV^T$", "$\\det R=+1$"],
     "slides": "39-44",
     "session": "registration:RegistrationSession"},
    {"id": "icp", "lecture": "grasping", "number": 3,
     "title": "ICP: registration without correspondences",
     "summary": "Estimate the pose of a known object from a partial, noisy depth view: closest "
                "points and closed-form alignment, iterated. Local minima, rejection, point-to-plane.",
     "concepts": ["closest point", "local minimum", "point-to-plane"],
     "slides": "45-50",
     "session": "icp:ICPSession"},
    {"id": "grasp-selection", "lecture": "grasping", "number": 4,
     "title": "Grasp selection from point clouds",
     "summary": "Estimate normals and curvature by local PCA, look for antipodal pairs inside the "
                "friction cones, score the candidates, and place the pregrasp pose.",
     "concepts": ["local PCA", "$\\sigma_i=\\lambda_0/\\sum\\lambda$", "antipodal"],
     "slides": "51-57, 60",
     "session": "grasp_selection:GraspSelectionSession"},
    # ---- lecture 4: redundant robots and task priority
    {"id": "self-motions", "lecture": "task-priority", "number": 1,
     "title": "Redundancy: self-motions and the null space",
     "summary": "A 3-link arm reaching a point has one joint more than the task needs. The pseudoinverse "
                "gives the minimum-norm joint velocity; the null projector turns any joint motion into a "
                "self-motion that leaves the end-effector position where it is.",
     "concepts": ["$J^\\#=J^T(JJ^T)^{-1}$", "$N=I_n-J^\\#J$", "$JN=0$"],
     "slides": "3, 9, 23, 25",
     "session": "self_motions:SelfMotionSession"},
    {"id": "task-control", "lecture": "task-priority", "number": 2,
     "title": "Task control and a secondary task",
     "summary": "Closed-loop inverse kinematics on a point and on a circle: feedback and feedforward. A "
                "secondary objective added through the null projector changes the posture, not the task.",
     "concepts": ["$\\dot{\\tilde x}+K\\tilde x=0$", "$N\\dot q_0$", "invariance"],
     "slides": "16, 24-25",
     "session": "task_control:TaskControlSession"},
    {"id": "projections", "lecture": "task-priority", "number": 3,
     "title": "Successive and augmented projections",
     "summary": "Three scalar tasks with constant Jacobians, so the matrix M is exact: classify the tasks, "
                "compare the successive and the augmented projector, and see which one keeps the lower tasks "
                "converging.",
     "concepts": ["$N_aN_b$ vs $N_{ab}$", "$\\dot V=-\\tilde x^TM\\tilde x$", "orthogonal, independent, dependent"],
     "slides": "26-38",
     "session": "projections:ProjectionsSession"},
    {"id": "planar-chain", "lecture": "task-priority", "number": 4,
     "title": "Example: n-link planar manipulator",
     "summary": "End-effector position, then orientation, then an intermediate point: check the "
                "independency of the third task, and move its target to see which method protects the second.",
     "concepts": ["$\\rho(J_c^T)+\\rho([J_a^T\\,J_b^T])$", "rank test", "invariance"],
     "slides": "39-43",
     "session": "planar_chain:PlanarChainSession"},
    {"id": "joint-limits", "lecture": "task-priority", "number": 5,
     "title": "Inequality task: a joint limit",
     "summary": "A joint limit with the highest priority, active only near the limit. Switching it on "
                "and off chatters; a smooth activation with regularization does not, and the redundancy "
                "keeps the end effector on target.",
     "concepts": ["$q_2\\le q_M$", "buffer $\\beta$", "hierarchy"],
     "slides": "19, 21, 45-46",
     "session": "joint_limits:JointLimitSession"},
    # ---- lecture 5: motion planning
    {"id": "cspace", "lecture": "motion-planning", "number": 1,
     "title": "Configuration space of a 2R arm",
     "summary": "Each configuration of a 2R arm is a point of a torus. The obstacles become C-obstacles that split "
                "the free space into components; joint limits are obstacles too. A path exists only inside one component.",
     "concepts": ["$\\mathcal C=\\mathcal C_\\text{free}\\cup\\mathcal C_\\text{obs}$", "torus", "connected components"],
     "slides": "5, 13-14",
     "session": "cspace:CSpaceSession"},
    {"id": "collision-spheres", "lecture": "motion-planning", "number": 2,
     "title": "Collision detection: sphere approximation",
     "summary": "Cover the arm and the obstacles with spheres: the distance becomes a minimum over pairs of centres. "
                "It never overestimates the true distance, so the model is conservative; more spheres, better and slower.",
     "concepts": ["$\\min_{ij}\\|r_i-b_j\\|-R_i-B_j$", "conservative", "false alarms"],
     "slides": "15-16",
     "session": "collision_spheres:SpheresSession"},
    {"id": "rrt", "lecture": "motion-planning", "number": 3,
     "title": "RRT: rapidly-exploring random trees",
     "summary": "Grow a tree one sample at a time: a random sample, the nearest node, a short step toward the sample, "
                "a collision check. Uniform samples pull the tree into free space; a goal bias, the step, and a second "
                "tree from the goal.",
     "concepts": ["$x_\\text{samp},x_\\text{nearest},x_\\text{new}$", "goal bias", "bidirectional"],
     "slides": "22-28",
     "session": "rrt:RRTSession"},
    {"id": "prm", "lecture": "motion-planning", "number": 4,
     "title": "PRM: probabilistic roadmaps",
     "summary": "Sample N free configurations, connect each to its k closest neighbours, and answer every query on "
                "the same roadmap with A*. Where to sample: uniform, near obstacles, deterministic.",
     "concepts": ["multiple-query", "$k$ closest neighbours", "narrow passages"],
     "slides": "31-35",
     "session": "prm:PRMSession"},
    {"id": "trajopt", "lecture": "motion-planning", "number": 5,
     "title": "TrajOpt: sequential convex optimization",
     "summary": "Optimize the waypoints of the arm: short motion, signed-distance constraints linearized and turned "
                "into penalties, a convex subproblem in a trust region at each step. A local method: the initialization "
                "decides the result.",
     "concepts": ["$\\sum\\|\\bq_{k+1}-\\bq_k\\|^2$", "$\\text{sd}(\\bq_0)-\\hat n^TJ_{p_A}\\Delta\\bq$", "trust region"],
     "slides": "40-50",
     "session": "trajopt:TrajOptSession"},
]

DEMOS = {entry["id"]: entry for entry in _ENTRIES}


def catalog() -> dict:
    """The structure of catalog.json: course, lectures, and their demos in order."""
    lectures = []
    for lecture in LECTURES:
        demos = sorted((d for d in _ENTRIES if d["lecture"] == lecture["id"]), key=lambda d: d["number"])
        lectures.append({**lecture, "demos": [{k: v for k, v in d.items() if k != "session"} for d in demos]})
    return {"course": COURSE, "lectures": lectures}
