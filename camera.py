import pybullet as p
import numpy as np
import math
import image


class Camera(object):
    def __init__(self, image_size, near, far, fov_w):
        super().__init__()
        self.image_size = image_size
        self.near = near
        self.far = far
        self.fov_width = fov_w
        self.focal_length = (float(self.image_size[1]) / 2) / np.tan((np.pi * self.fov_width / 180) / 2)
        self.fov_height = (math.atan((float(self.image_size[0]) / 2) / self.focal_length) * 2 / np.pi) * 180
        self.intrinsic_matrix, self.projection_matrix = self.compute_camera_matrix()

    def compute_camera_matrix(self):
        intrinsic_matrix = np.array(
            [[self.focal_length, 0, float(self.image_size[1]) / 2],
             [0, self.focal_length, float(self.image_size[0]) / 2],
             [0, 0, 1]]
        )
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=self.fov_height,
            aspect=float(self.image_size[1]) / float(self.image_size[0]),
            nearVal=self.near,
            farVal=self.far
        )
        return intrinsic_matrix, projection_matrix


def cam_view2pose(cam_view_matrix):
    cam_pose_matrix = np.linalg.inv(np.array(cam_view_matrix).reshape(4, 4).T)
    cam_pose_matrix[:, 1:3] = -cam_pose_matrix[:, 1:3]
    return cam_pose_matrix


def make_obs(camera, view_matrix):
    obs = p.getCameraImage(
        width=camera.image_size[1],
        height=camera.image_size[0],
        viewMatrix=view_matrix,
        projectionMatrix=camera.projection_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
    )

    need_convert = False
    if type(obs[2]) is tuple:
        need_convert = True

    if need_convert:
        rgb_pixels = np.asarray(obs[2]).reshape(camera.image_size[0], camera.image_size[1], 4)
        rgb_obs = rgb_pixels[:, :, :3]
        z_buffer = np.asarray(obs[3]).reshape(camera.image_size[0], camera.image_size[1])
        depth_obs = camera.far * camera.near / (camera.far - (camera.far - camera.near) * z_buffer)
        mask_obs = np.asarray(obs[4]).reshape(camera.image_size[0], camera.image_size[1])
    else:
        rgb_obs = obs[2][:, :, :3]
        depth_obs = camera.far * camera.near / (camera.far - (camera.far - camera.near) * obs[3])
        mask_obs = obs[4]

    mask_obs[mask_obs == -1] = 0  # label empty space as 0
    return rgb_obs.astype(np.uint8), depth_obs, mask_obs


def save_obs(dataset_dir, camera, num_obs, sceneID):
    for i in range(num_obs):
        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=(0.0, 0.0, 0.0),
            distance=0.6 - sceneID * 0.005,
            yaw=i * (360 / num_obs),  # move round a circle orbit
            pitch=-20 - sceneID * 0.5,
            roll=0,
            upAxisIndex=2,
        )
        rgb_obs, depth_obs, mask_obs = make_obs(camera, view_matrix)
        rgb_name = dataset_dir + "rgb/" + str(i+sceneID*num_obs) + "_rgb.png"
        depth_name = dataset_dir + "depth/" + str(i+sceneID*num_obs) + "_depth.png"
        mask_name = dataset_dir + "gt/" + str(i+sceneID*num_obs) + "_gt.png"
        image.write_rgb(rgb_obs.astype(np.uint8), rgb_name)
        image.write_depth(depth_obs, depth_name)
        image.write_mask(mask_obs, mask_name)

