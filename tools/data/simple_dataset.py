import copy
import json
import math
import os
import random
import traceback

import cv2
import numpy as np
from torch.utils.data import ConcatDataset, Dataset

from openrec.preprocess import transform


class SimpleDataSet(Dataset):

    def __init__(self, config, mode, logger, seed=None, epoch=0, task='rec'):
        super(SimpleDataSet, self).__init__()
        self.logger = logger
        self.mode = mode.lower()
        verbose_init_log = not (self.mode == 'train' and epoch > 1)

        global_config = config['Global']
        dataset_config = config[mode]['dataset']
        loader_config = config[mode]['loader']

        self.delimiter = dataset_config.get('delimiter', '\t')
        label_file_list = dataset_config.pop('label_file_list')
        data_source_num = len(label_file_list)
        ratio_list = dataset_config.get('ratio_list', 1.0)
        if isinstance(ratio_list, (float, int)):
            ratio_list = [float(ratio_list)] * int(data_source_num)

        assert len(
            ratio_list
        ) == data_source_num, 'The length of ratio_list should be the same as the file_list.'
        self.data_dir = dataset_config['data_dir']
        self.do_shuffle = loader_config['shuffle']
        self.seed = seed
        if verbose_init_log:
            logger.info(f'Initialize indexs of datasets: {label_file_list}')
        self.data_lines = self.get_image_info_list(label_file_list, ratio_list)
        self.data_idx_order_list = list(range(len(self.data_lines)))
        if self.mode == 'train' and self.do_shuffle:
            self.shuffle_data_random()

        self.set_epoch_as_seed(self.seed, dataset_config)
        if task == 'rec':
            from openrec.preprocess import create_operators
        elif task == 'det':
            from opendet.preprocess import create_operators
        self.ops = create_operators(dataset_config['transforms'],
                                    global_config)
        self.ext_op_transform_idx = dataset_config.get('ext_op_transform_idx',
                                                       2)
        self.need_reset = True in [x < 1 for x in ratio_list]

    def set_epoch_as_seed(self, seed, dataset_config):
        if self.mode == 'train':
            try:
                border_map_id = [
                    index for index, dictionary in enumerate(
                        dataset_config['transforms'])
                    if 'MakeBorderMap' in dictionary
                ][0]
                shrink_map_id = [
                    index for index, dictionary in enumerate(
                        dataset_config['transforms'])
                    if 'MakeShrinkMap' in dictionary
                ][0]
                dataset_config['transforms'][border_map_id]['MakeBorderMap'][
                    'epoch'] = seed if seed is not None else 0
                dataset_config['transforms'][shrink_map_id]['MakeShrinkMap'][
                    'epoch'] = seed if seed is not None else 0
            except Exception:
                return

    def get_image_info_list(self, file_list, ratio_list):
        if isinstance(file_list, str):
            file_list = [file_list]
        data_lines = []
        for idx, file in enumerate(file_list):
            with open(file, 'rb') as f:
                lines = f.readlines()
                if self.mode == 'train' or ratio_list[idx] < 1.0:
                    random.seed(self.seed)
                    lines = random.sample(lines,
                                          round(len(lines) * ratio_list[idx]))
                data_lines.extend(lines)
        return data_lines

    def shuffle_data_random(self):
        random.seed(self.seed)
        random.shuffle(self.data_lines)
        return

    def _try_parse_filename_list(self, file_name):
        # multiple images -> one gt label
        if len(file_name) > 0 and file_name[0] == '[':
            try:
                info = json.loads(file_name)
                file_name = random.choice(info)
            except:
                pass
        return file_name

    def get_ext_data(self): # 获取扩展数据? 根据transforms中的ext_data_num获取扩展数据数量
        ext_data_num = 0
        for op in self.ops:
            if hasattr(op, 'ext_data_num'):
                ext_data_num = getattr(op, 'ext_data_num')
                break
        load_data_ops = self.ops[:self.ext_op_transform_idx]
        ext_data = []

        while len(ext_data) < ext_data_num:
            file_idx = self.data_idx_order_list[np.random.randint(
                self.__len__())]
            data_line = self.data_lines[file_idx]
            data_line = data_line.decode('utf-8')
            substr = data_line.strip('\n').split(self.delimiter)
            file_name = substr[0]
            file_name = self._try_parse_filename_list(file_name)
            label = substr[1]
            img_path = os.path.join(self.data_dir, file_name)
            data = {'img_path': img_path, 'label': label}
            if not os.path.exists(img_path):
                continue
            with open(data['img_path'], 'rb') as f:
                img = f.read()
                data['image'] = img
            data = transform(data, load_data_ops)

            if data is None:
                continue
            # N-point polygons (curved text) are also valid ext data now.
            ext_data.append(data)
        return ext_data

    def __getitem__(self, idx):
        file_idx = self.data_idx_order_list[idx]
        data_line = self.data_lines[file_idx]
        try:
            data_line = data_line.decode('utf-8')
            substr = data_line.strip('\n').split(self.delimiter)
            file_name = substr[0]
            file_name = self._try_parse_filename_list(file_name)
            label = substr[1]
            img_path = os.path.join(self.data_dir, file_name)
            data = {'img_path': img_path, 'label': label}

            if not os.path.exists(img_path):
                raise Exception('{} does not exist!'.format(img_path))
            with open(data['img_path'], 'rb') as f:
                img = f.read()
                data['image'] = img
            data['ext_data'] = self.get_ext_data()
            outs = transform(data, self.ops)
        except:
            self.logger.error(
                'When parsing line {}, error happened with msg: {}'.format(
                    data_line, traceback.format_exc()))
            outs = None
        if outs is None:
            # during evaluation, we should fix the idx to get same results for many times of evaluation.
            rnd_idx = np.random.randint(self.__len__(
            )) if self.mode == 'train' else (idx + 1) % self.__len__()
            return self.__getitem__(rnd_idx)
        return outs

    def __len__(self):
        return len(self.data_idx_order_list)


class ConcatDataSet(ConcatDataset):
    """Concatenate multiple SimpleDataSet instances with per-dataset sample rates.

    Inherits directly from ``torch.utils.data.ConcatDataset``; no extra
    ``__len__`` / ``__getitem__`` needed.

    Config example::

        Train:
          dataset:
            name: ConcatDataSet
            datasets:
              - data_dir: ./raw_data/icdar2015/text_localization/
                label_file_list:
                  - ./raw_data/icdar2015/text_localization/train_label.txt
                ratio: 1.0          # use 100 % of this dataset
              - data_dir: ./raw_data/my_extra/
                label_file_list:
                  - ./raw_data/my_extra/train_label.txt
                ratio: 0.5          # use 50 % of this dataset
            transforms:             # shared transforms for all sub-datasets
              - DecodeImage: ...
              ...
    """

    def __init__(self, config, mode, logger, seed=None, epoch=0, task='rec'):
        dataset_config = config[mode]['dataset']
        sub_cfgs = dataset_config.get('datasets', [])
        shared_transforms = dataset_config.get('transforms', [])

        sub_datasets = []
        for sub in sub_cfgs:
            ratio = sub.get('ratio', 1.0)
            sub_config = copy.deepcopy(config)
            sub_config[mode]['dataset'] = {
                'name': 'SimpleDataSet',
                'data_dir': sub['data_dir'],
                'label_file_list': sub['label_file_list'],
                'ratio_list': [ratio],
                'transforms': sub.get('transforms', copy.deepcopy(shared_transforms)),
            }
            ds = SimpleDataSet(sub_config, mode, logger, seed, epoch=epoch, task=task)
            sub_datasets.append(ds)
            logger.info(
                f'ConcatDataSet: added {sub["data_dir"]} '
                f'({len(ds)} samples, ratio={ratio})'
            )

        super().__init__(sub_datasets)   # torch.utils.data.ConcatDataset.__init__
        self.need_reset = any(getattr(ds, 'need_reset', False) for ds in sub_datasets)


class InterleaveDataSet(Dataset):
    """Interleave multiple datasets with exact per-epoch sampling ratios.

    Each epoch contains exactly ``total_length`` samples split across
    sub-datasets according to the specified ``ratio`` values.  The ratios are
    normalised automatically so you only need them to be proportional
    (e.g. 0.6 / 0.3 / 0.1 or equivalently 6 / 3 / 1).

    Default ``total_length``:  ``max(len(ds_i) / rate_i)`` — whichever
    sub-dataset would require the most samples to be fully seen in one epoch
    sets the epoch length; smaller datasets are over-sampled as needed.

    Config example::

        Train:
          dataset:
            name: InterleaveDataSet
            # rate1 + rate2 = 1  (will be normalised if they don't)
            total_length: 5000     # optional
            datasets:
              - data_dir: ./raw_data/icdar2015/text_localization/
                label_file_list:
                  - ./raw_data/icdar2015/text_localization/train_label.txt
                ratio: 0.7         # 70 % of every epoch
              - data_dir: ./raw_data/my_extra/
                label_file_list:
                  - ./raw_data/my_extra/train_label.txt
                ratio: 0.3         # 30 % of every epoch
            transforms:
              - DecodeImage: ...
              ...
    """

    def __init__(self, config, mode, logger, seed=None, epoch=0, task='rec'):
        super().__init__()
        mode_lower = mode.lower()
        verbose_init_log = not (mode_lower == 'train' and epoch > 1)
        dataset_config = config[mode]['dataset']
        sub_cfgs = dataset_config.get('datasets', [])
        shared_transforms = dataset_config.get('transforms', [])
        ignore_ratio = bool(dataset_config.get('ignore_ratio', False))
        
        sub_datasets, raw_ratios = [], []
        for sub in sub_cfgs:
            sub_config = copy.deepcopy(config)
            sub_config[mode]['dataset'] = {
                'name': 'SimpleDataSet',
                'data_dir': sub['data_dir'],
                'label_file_list': sub['label_file_list'],
                'ratio_list': [1.0],
                'transforms': sub.get('transforms', copy.deepcopy(shared_transforms)),
            }
            ds = SimpleDataSet(sub_config, mode, logger, seed, epoch=epoch, task=task)
            sub_datasets.append(ds)
            raw_ratios.append(float(sub.get('ratio', 1.0)))
            if verbose_init_log:
                logger.info(
                    f'InterleaveDataSet: {sub["data_dir"]}: {len(ds)} samples, '
                    f'ratio={raw_ratios[-1]:.3f}'
                )

        if ignore_ratio:
            index_map = []
            for ds_idx, ds in enumerate(sub_datasets):
                ds_len = len(ds)
                index_map.extend((ds_idx, i) for i in range(ds_len))
                if verbose_init_log:
                    logger.info(
                        f'InterleaveDataSet [{ds_idx}] {sub_cfgs[ds_idx]["data_dir"]}: '
                        f'{ds_len} raw samples, ignore_ratio=True, epoch slots={ds_len} (concat)'
                    )
            self._index_map = index_map
            self._datasets = sub_datasets
            # Rebuild each epoch so the merged index map is reshuffled with a fresh seed.
            self.need_reset = False
            if verbose_init_log:
                logger.info(
                    f'InterleaveDataSet: ignore_ratio=True, concatenated '
                    f'{len(index_map)} samples/epoch from {len(sub_datasets)} sources'
                )
            else:
                logger.info(
                    f'InterleaveDataSet: rebuilt epoch {epoch} with '
                    f'{len(index_map)} concatenated samples from {len(sub_datasets)} sources'
                )
            return

        # Normalise so that sum(rates) == 1
        total_w = sum(raw_ratios)
        rates = [r / total_w for r in raw_ratios]

        # Default epoch length: enough for the "most-demanding" dataset to be
        # fully covered at least once given its rate.
        user_total = dataset_config.get('total_length', None)
        if user_total is not None:
            total_length = int(user_total)
        else:
            total_length = max(
                round(len(ds) / r) for ds, r in zip(sub_datasets, rates)
            )

        # Build index map: each dataset_i contributes round(total_length * rate_i) slots.
        rng = random.Random(seed if seed is not None else 0)
        index_map = []
        for ds_idx, (ds, r) in enumerate(zip(sub_datasets, rates)):
            n = max(1, round(total_length * r))
            ds_len = len(ds)
            if n <= ds_len:
                indices = rng.sample(range(ds_len), n)
            else:
                indices = [rng.randrange(ds_len) for _ in range(n)]
            index_map.extend((ds_idx, i) for i in indices)
            if verbose_init_log:
                logger.info(
                    f'InterleaveDataSet [{ds_idx}] {sub_cfgs[ds_idx]["data_dir"]}: '
                    f'{len(ds)} raw samples, rate={r:.3f}, '
                    f'epoch slots={n} '
                    f'({"over-sampled" if n > ds_len else "under-sampled" if n < ds_len else "exact"})'
                )

        rng.shuffle(index_map)
        self._index_map = index_map
        self._datasets = sub_datasets
        # Rebuild each epoch so the index map is reshuffled with a fresh seed.
        self.need_reset = True
        if verbose_init_log:
            logger.info(
                f'InterleaveDataSet: {len(index_map)} samples/epoch '
                f'from {len(sub_datasets)} sources  '
                f'(rates: {[f"{r:.3f}" for r in rates]})'
            )
        else:
            logger.info(
                f'InterleaveDataSet: rebuilt epoch {epoch} with '
                f'{len(index_map)} samples/epoch from {len(sub_datasets)} sources'
            )

    def __len__(self):
        return len(self._index_map)

    def __getitem__(self, idx):
        ds_idx, sample_idx = self._index_map[idx]
        return self._datasets[ds_idx][sample_idx]


class MultiScaleDataSet(SimpleDataSet):

    def __init__(self, config, mode, logger, seed=None):
        super(MultiScaleDataSet, self).__init__(config, mode, logger, seed)
        self.ds_width = config[mode]['dataset'].get('ds_width', False)
        if self.ds_width:
            self.wh_aware()

    def wh_aware(self):
        data_line_new = []
        wh_ratio = []
        for lins in self.data_lines:
            data_line_new.append(lins)
            lins = lins.decode('utf-8')
            name, label, w, h = lins.strip('\n').split(self.delimiter)
            wh_ratio.append(float(w) / float(h))

        self.data_lines = data_line_new
        self.wh_ratio = np.array(wh_ratio)
        self.wh_ratio_sort = np.argsort(self.wh_ratio)
        self.data_idx_order_list = list(range(len(self.data_lines)))

    def resize_norm_img(self, data, imgW, imgH, padding=True):
        img = data['image']
        h = img.shape[0]
        w = img.shape[1]
        if not padding:
            resized_image = cv2.resize(img, (imgW, imgH),
                                       interpolation=cv2.INTER_LINEAR)
            resized_w = imgW
        else:
            ratio = w / float(h)
            if math.ceil(imgH * ratio) > imgW:
                resized_w = imgW
            else:
                resized_w = int(math.ceil(imgH * ratio))
            resized_image = cv2.resize(img, (resized_w, imgH))
        resized_image = resized_image.astype('float32')

        resized_image = resized_image.transpose((2, 0, 1)) / 255
        resized_image -= 0.5
        resized_image /= 0.5
        padding_im = np.zeros((3, imgH, imgW), dtype=np.float32)
        padding_im[:, :, :resized_w] = resized_image
        valid_ratio = min(1.0, float(resized_w / imgW))
        data['image'] = padding_im
        data['valid_ratio'] = valid_ratio
        return data

    def __getitem__(self, properties):
        # properites is a tuple, contains (width, height, index)
        img_height = properties[1]
        idx = properties[2]
        if self.ds_width and properties[3] is not None:
            wh_ratio = properties[3]
            img_width = img_height * (1 if int(round(wh_ratio)) == 0 else int(
                round(wh_ratio)))
            file_idx = self.wh_ratio_sort[idx]
        else:
            file_idx = self.data_idx_order_list[idx]
            img_width = properties[0]
            wh_ratio = None

        data_line = self.data_lines[file_idx]
        try:
            data_line = data_line.decode('utf-8')
            substr = data_line.strip('\n').split(self.delimiter)
            file_name = substr[0]
            file_name = self._try_parse_filename_list(file_name)
            label = substr[1]
            img_path = os.path.join(self.data_dir, file_name)
            data = {'img_path': img_path, 'label': label}
            if not os.path.exists(img_path):
                raise Exception('{} does not exist!'.format(img_path))
            with open(data['img_path'], 'rb') as f:
                img = f.read()
                data['image'] = img
            data['ext_data'] = self.get_ext_data()
            outs = transform(data, self.ops[:-1])
            if outs is not None:
                outs = self.resize_norm_img(outs, img_width, img_height)
                outs = transform(outs, self.ops[-1:])
        except:
            self.logger.error(
                'When parsing line {}, error happened with msg: {}'.format(
                    data_line, traceback.format_exc()))
            outs = None
        if outs is None:
            # during evaluation, we should fix the idx to get same results for many times of evaluation.
            rnd_idx = np.random.randint(self.__len__(
            )) if self.mode == 'train' else (idx + 1) % self.__len__()
            return self.__getitem__([img_width, img_height, rnd_idx, wh_ratio])
        return outs
