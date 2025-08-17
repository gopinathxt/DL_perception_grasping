import sim
from random import seed
import os
import camera
import pybullet as p
import numpy as np
import image
import torch
import train_seg_model
from PIL import Image
import torchvision
import icp
import transforms
from scipy.spatial.transform import Rotation
import transforms3d
import random
import main
from train_seg_model import RGBDataset


if __name__ == "__main__":
    random.seed(1)
    color_palette = train_seg_model.get_tableau_palette()
    object_shapes = [
        "assets/objects/cube.urdf",
        "assets/objects/rod.urdf",
        "assets/objects/custom.urdf",
    ]
    object_meshes = [
        "assets/objects/cube.obj",
        "assets/objects/rod.obj",
        "assets/objects/custom.obj",
    ]
    env = sim.PyBulletSim(object_shapes=object_shapes)
    env.load_gripper()

    object_grasp_positions = [
        np.array([[0, 0, 0, 1]]).transpose(),
        np.array([[0, 0, 0, 1]]).transpose(),
        np.array([[-1.96, 5, 0, 100]]).transpose() / 100
    ]
    object_grasp_angles = [0, 0, 0]

    my_camera = camera.Camera(
        image_size=(480, 640),
        near=0.01,
        far=10.0,
        fov_w=50
    )
    camera_target_position = (env._workspace1_bounds[:, 0] + env._workspace1_bounds[:, 1]) / 2
    camera_target_position[2] = 0
    camera_distance = np.sqrt(((np.array([0.5, -0.5, 0.8]) - camera_target_position)**2).sum())
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=camera_target_position,
        distance=camera_distance,
        yaw=90,
        pitch=-60,
        roll=0,
        upAxisIndex=2,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_channels = 3  # RGB
    n_classes = len(object_shapes) + 1  # objects + background
    model = train_seg_model.miniUNet(n_channels, n_classes)
    model.to(device)
    model, _, _ = train_seg_model.load_chkpt(model, 'checkpoint.pth.tar', device)
    model.eval()

    obj_ids = env._objects_body_ids
    is_grasped = np.zeros(3).astype(bool)

    while not np.all(is_grasped):  # repeat until tote is empty
        rgb_obs, depth_obs, _ = camera.make_obs(my_camera, view_matrix)

        # segmentation prediction
        dataset = RGBDataset("")
        rgb_img = dataset.transform(rgb_obs)
        rgb_img = rgb_img.reshape([1, 3, 480, 640])
        output = model(rgb_img)
        _, pred = torch.max(output, dim=1)
        pred = np.squeeze(pred)
        pred_mask = pred.cpu().numpy()

        markers = []
        num_sample_pts = 500

        obj_id = np.random.choice(np.where(~is_grasped)[0], 1)[0] + 1  # IDs 1–3
        obj_index = obj_id - 1

        obj_depth = icp.gen_obj_depth(obj_id, depth_obs, pred_mask)
        cam_pts = np.array(transforms.depth_to_point_cloud(my_camera.intrinsic_matrix, obj_depth))
        if cam_pts.shape == (0,):
            print("No points in segmented point cloud. Continuing ...")
            continue

        camera_pose = camera.cam_view2pose(view_matrix)
        world_pts = transforms.transform_point3s(camera_pose, cam_pts)
        world_pts_sample = world_pts[np.random.choice(range(world_pts.shape[0]), num_sample_pts), :]

        mesh_path = object_meshes[obj_index]
        gt_pts_sample = icp.mesh2pts(mesh_path, N=len(world_pts_sample))

        transform, transformed = icp.align_pts(gt_pts_sample, world_pts_sample, max_iterations=200, threshold=1e-7)

        position = transform @ (object_grasp_positions[obj_index].flatten())
        position = position[:3]
        grasp_angle = object_grasp_angles[obj_index] + np.arctan(transform[1, 0] / transform[0, 0])

        markers.append(sim.SphereMarker(position, radius=0.02))
        grasp_success = env.execute_grasp(position, grasp_angle)
        print(f"Grasp success: {grasp_success}")

        if grasp_success:
            is_grasped[obj_index] = True
            path_conf = main.rrt(env.robot_home_joint_config,
                                 env.robot_goal_joint_config, main.MAX_ITERS,
                                 main.delta_q, 0.5, env, distance=0.2)
            if path_conf is None:
                print("No collision-free path found. Continuing ...")
            else:
                env.set_joint_positions(env.robot_home_joint_config)
                for joint_state in path_conf:
                    env.move_joints(joint_state, speed=0.05)
                    link_state = p.getLinkState(env.robot_body_id, env.robot_end_effector_link_index)
                    markers.append(sim.SphereMarker(link_state[0], radius=0.02))

                print("Path executed. Dropping the object")
                env.open_gripper()
                env.step_simulation(num_steps=5)
                env.close_gripper()

                for joint_state in reversed(path_conf):
                    env.move_joints(joint_state, speed=0.1)

            p.removeAllUserDebugItems()

        markers = None
        env.robot_go_home()

