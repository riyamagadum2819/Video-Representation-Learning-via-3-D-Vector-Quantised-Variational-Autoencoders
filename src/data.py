"""BAIR Robot Pushing (softmotion30_44k) TFRecord loader -> tensors (3, 30, 64, 64) in [0, 1].

Frames are stored per timestep under the key '{t}/image_main/encoded' as 12,288 raw bytes (64*64*3 uint8).
The train/val split used in the paper is in results/split_info.json (seed 42); the 256-clip test set is
softmotion30_44k/test/traj_0_to_255.tfrecords.
"""
import glob, json, os
import numpy as np
import torch
from torch.utils.data import IterableDataset


def split_files(data_root, split, split_info="results/split_info.json"):
    """Return TFRecord paths for 'train' | 'val' | 'test', remapping the original absolute paths."""
    if split == "test":
        return sorted(glob.glob(os.path.join(data_root, "test", "*.tfrecords")))
    names = [os.path.basename(p) for p in json.load(open(split_info))[split]]
    return [os.path.join(data_root, "train", n) for n in names]


class BAIRTFRecords(IterableDataset):
    def __init__(self, files, frames=30, size=64):
        import tensorflow as tf  # only needed to read TFRecords
        self.tf, self.files, self.frames, self.size = tf, files, frames, size

    def __iter__(self):
        tf = self.tf
        for f in self.files:
            for rec in tf.data.TFRecordDataset(f).as_numpy_iterator():
                feats = tf.train.Example.FromString(rec).features.feature
                clip = np.stack([
                    np.frombuffer(feats[f"{t}/image_main/encoded"].bytes_list.value[0], np.uint8)
                    .reshape(self.size, self.size, 3) for t in range(self.frames)])
                yield torch.from_numpy(clip).permute(3, 0, 1, 2).float() / 255.0
