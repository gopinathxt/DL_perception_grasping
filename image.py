import cv2
import numpy as np


def write_rgb(image, file_path):
    cv2.imwrite(file_path, cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2BGR))


def read_rgb(file_path):
    return cv2.cvtColor(cv2.imread(file_path), cv2.COLOR_BGR2RGB)


def write_depth(depth_image, file_path):
    depth_image = depth_image * 1000.  # meters → mm
    depth_image = depth_image.astype(np.uint16)
    cv2.imwrite(file_path, depth_image)


def read_depth(file_path):
    depth_image = cv2.imread(file_path, -1).astype(float)  # 16-bit
    depth_image /= 1000.  # mm → meters
    return depth_image


def write_mask(mask, file_path):
    cv2.imwrite(file_path, mask.astype(np.uint8))


def read_mask(file_path):
    return cv2.imread(file_path, -1)

