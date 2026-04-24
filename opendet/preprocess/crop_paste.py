# copyright (c) 2021 PaddlePaddle Authors. All Rights Reserve.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import cv2
import random
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .iaa_augment import IaaAugment
from .crop_resize import is_poly_outside_rect
from tools.infer.utility import get_rotate_crop_image, get_poly_crop_image


class CopyPaste(object):

    def __init__(self, objects_paste_ratio=0.2, limit_paste=True, **kwargs):
        self.ext_data_num = 1
        self.objects_paste_ratio = objects_paste_ratio
        self.limit_paste = limit_paste
        augmenter_args = [{'type': 'Resize', 'args': {'size': [0.5, 3]}}]
        self.aug = IaaAugment(augmenter_args)

    def __call__(self, data):
        point_num = data['polys'].shape[1]
        src_img = data['image']
        src_polys = data['polys'].tolist()
        src_texts = data['texts']
        src_ignores = data['ignore_tags'].tolist()
        ext_data = data['ext_data'][0]
        ext_image = ext_data['image']
        ext_polys = ext_data['polys']
        ext_texts = ext_data['texts']
        ext_ignores = ext_data['ignore_tags']

        indexes = [i for i in range(len(ext_ignores)) if not ext_ignores[i]]
        select_num = max(
            1, min(int(self.objects_paste_ratio * len(ext_polys)), 30))

        random.shuffle(indexes)
        select_idxs = indexes[:select_num]
        select_polys = ext_polys[select_idxs]
        select_ignores = ext_ignores[select_idxs]

        src_img = cv2.cvtColor(src_img, cv2.COLOR_BGR2RGB)
        ext_image = cv2.cvtColor(ext_image, cv2.COLOR_BGR2RGB)
        src_img = Image.fromarray(src_img).convert('RGBA')
        for idx, poly, tag in zip(select_idxs, select_polys, select_ignores):
            if len(poly) == 4:
                box_img = get_rotate_crop_image(ext_image, poly)
                alpha_mask = None
                poly_in_crop = None
            else:
                box_img, alpha_mask, poly_in_crop = get_poly_crop_image(
                    ext_image, poly, return_alpha_mask=True)

            src_img, box = self.paste_img(src_img, box_img, src_polys,
                                          alpha_mask=alpha_mask,
                                          poly_in_crop=poly_in_crop)
            if box is not None:
                box = box.tolist()
                for _ in range(len(box), point_num):
                    box.append(box[-1])
                src_polys.append(box)
                src_texts.append(ext_texts[idx])
                src_ignores.append(tag)
        src_img = cv2.cvtColor(np.array(src_img), cv2.COLOR_RGB2BGR)
        h, w = src_img.shape[:2]
        # Pasted N-point polygons may have more points than the original quads.
        # Re-expand all entries to a uniform length by repeating the last point.
        max_pts = max(len(p) for p in src_polys)
        src_polys = [p + [p[-1]] * (max_pts - len(p)) for p in src_polys]
        src_polys = np.array(src_polys)
        src_polys[:, :, 0] = np.clip(src_polys[:, :, 0], 0, w)
        src_polys[:, :, 1] = np.clip(src_polys[:, :, 1], 0, h)
        data['image'] = cv2.GaussianBlur(src_img, (5, 5), 1) # 做高斯模糊处理
        data['polys'] = src_polys
        data['texts'] = src_texts
        data['ignore_tags'] = np.array(src_ignores)
        return data

    def paste_img(self, src_img, box_img, src_polys, alpha_mask=None,
                  poly_in_crop=None):
        box_img_pil = Image.fromarray(box_img).convert('RGBA')

        if alpha_mask is not None:
            # Apply polygon mask as alpha so background fill is transparent.
            # After rotation PIL rotates the whole RGBA (including alpha)
            # so only the real polygon area gets pasted.
            alpha_pil = Image.fromarray(alpha_mask.astype(np.uint8), mode='L')
            box_img_pil.putalpha(alpha_pil)

        src_w, src_h = src_img.size
        box_w, box_h = box_img_pil.size

        angle = np.random.randint(0, 360)
        # bounding-rect box is always needed for select_coord overlap check
        rect_box = np.array([[[0, 0], [box_w, 0], [box_w, box_h], [0, box_h]]])
        rect_box = rotate_bbox(box_img, rect_box, angle)[0]
        box_img_pil = box_img_pil.rotate(angle, expand=1)
        rot_w, rot_h = box_img_pil.width, box_img_pil.height
        if src_w - rot_w < 0 or src_h - rot_h < 0:
            return src_img, None

        paste_x, paste_y = self.select_coord(src_polys, rect_box,
                                             src_w - rot_w, src_h - rot_h)
        if paste_x is None:
            return src_img, None

        _, _, _, A = box_img_pil.split()
        src_img.paste(box_img_pil, (paste_x, paste_y), mask=A)

        if poly_in_crop is not None:
            # Transform the N-point polygon through the same rotation + translation.
            # PIL rotate(angle, expand=1) is CCW; matches cv2.getRotationMatrix2D.
            rangle = np.deg2rad(angle)
            orig_h, orig_w = box_img.shape[:2]
            nw = abs(np.sin(rangle) * orig_h) + abs(np.cos(rangle) * orig_w)
            nh = abs(np.cos(rangle) * orig_h) + abs(np.sin(rangle) * orig_w)
            rot_mat = cv2.getRotationMatrix2D((nw * 0.5, nh * 0.5), angle, 1.0)
            rot_move = np.dot(rot_mat,
                              np.array([(nw - orig_w) * 0.5,
                                        (nh - orig_h) * 0.5, 0]))
            rot_mat[0, 2] += rot_move[0]
            rot_mat[1, 2] += rot_move[1]
            pts_h = np.concatenate(
                [poly_in_crop.astype(np.float32),
                 np.ones((len(poly_in_crop), 1), dtype=np.float32)], axis=1)
            rotated_poly = (rot_mat @ pts_h.T).T.astype(np.float32)
            rotated_poly[:, 0] += paste_x
            rotated_poly[:, 1] += paste_y
            return src_img, rotated_poly          # N-point polygon annotation

        # 4-point case: shift the bounding-rect annotation
        rect_box[:, 0] += paste_x
        rect_box[:, 1] += paste_y
        return src_img, rect_box

    def select_coord(self, src_polys, box, endx, endy):
        if self.limit_paste:
            xmin, ymin, xmax, ymax = (
                box[:, 0].min(),
                box[:, 1].min(),
                box[:, 0].max(),
                box[:, 1].max(),
            )
            for _ in range(50):
                paste_x = random.randint(0, endx)
                paste_y = random.randint(0, endy)
                xmin1 = xmin + paste_x
                xmax1 = xmax + paste_x
                ymin1 = ymin + paste_y
                ymax1 = ymax + paste_y

                num_poly_in_rect = 0
                for poly in src_polys:
                    if not is_poly_outside_rect(poly, xmin1, ymin1,
                                                xmax1 - xmin1, ymax1 - ymin1):
                        num_poly_in_rect += 1
                        break
                if num_poly_in_rect == 0:
                    return paste_x, paste_y
            return None, None
        else:
            paste_x = random.randint(0, endx)
            paste_y = random.randint(0, endy)
            return paste_x, paste_y


def get_union(pD, pG):
    return Polygon(pD).union(Polygon(pG)).area


def get_intersection_over_union(pD, pG):
    return get_intersection(pD, pG) / get_union(pD, pG)


def get_intersection(pD, pG):
    return Polygon(pD).intersection(Polygon(pG)).area


def rotate_bbox(img, text_polys, angle, scale=1):
    """
    from https://github.com/WenmuZhou/DBNet.pytorch/blob/master/data_loader/modules/augment.py
    Args:
        img: np.ndarray
        text_polys: np.ndarray N*4*2
        angle: int
        scale: int

    Returns:

    """
    w = img.shape[1]
    h = img.shape[0]

    rangle = np.deg2rad(angle)
    nw = abs(np.sin(rangle) * h) + abs(np.cos(rangle) * w)
    nh = abs(np.cos(rangle) * h) + abs(np.sin(rangle) * w)
    rot_mat = cv2.getRotationMatrix2D((nw * 0.5, nh * 0.5), angle, scale)
    rot_move = np.dot(rot_mat, np.array([(nw - w) * 0.5, (nh - h) * 0.5, 0]))
    rot_mat[0, 2] += rot_move[0]
    rot_mat[1, 2] += rot_move[1]

    # ---------------------- rotate box ----------------------
    rot_text_polys = list()
    for bbox in text_polys:
        point1 = np.dot(rot_mat, np.array([bbox[0, 0], bbox[0, 1], 1]))
        point2 = np.dot(rot_mat, np.array([bbox[1, 0], bbox[1, 1], 1]))
        point3 = np.dot(rot_mat, np.array([bbox[2, 0], bbox[2, 1], 1]))
        point4 = np.dot(rot_mat, np.array([bbox[3, 0], bbox[3, 1], 1]))
        rot_text_polys.append([point1, point2, point3, point4])
    return np.array(rot_text_polys, dtype=np.float32)
