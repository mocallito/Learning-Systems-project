import os
import torch
import random
import numpy as np
import cv2
from torch.utils.data import Dataset, DataLoader

class VideoDataset(Dataset):
    """Dataset for reading video sequences using OpenCV.
    Args:
        file_root: (str)
            Path to directory with video sequences.
        sequence_length: (int)
            Frames to load per sequence.
        crop_size: (int)
            Size of the square crop. Applied to each frame.
        random_shuffle: (bool, optional, default=True)
            Whether to randomly shuffle data.
        temp_stride: (int, optional, default=-1)
            Frame interval between each sequence.
            (if `temp_stride` < 0, `temp_stride` is set to `sequence_length`).
    """
    def __init__(self, file_root, sequence_length, crop_size, random_shuffle=True, temp_stride=-1):
        super(VideoDataset, self).__init__()
        print("\tOpen sequence in folder: ", file_root)
        self.file_root = file_root
        self.sequence_length = sequence_length
        self.crop_size = crop_size
        self.random_shuffle = random_shuffle
        self.temp_stride = temp_stride if temp_stride > 0 else sequence_length

        # Collect video file paths
        self.video_files = [os.path.join(file_root, f) for f in os.listdir(file_root)]
        if random_shuffle:
            random.shuffle(self.video_files)

    def __len__(self):
        return len(self.video_files)

    def _read_video(self, file_path):
        """Reads a video file and returns frames as a list of numpy arrays."""
        cap = cv2.VideoCapture(file_path)
        frames = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()
        return frames

    def _crop_frames(self, frames):
        """Crops a sequence of frames to the specified crop size."""
        h, w, _ = frames[0].shape
        crop_x = random.randint(0, w - self.crop_size)
        crop_y = random.randint(0, h - self.crop_size)
        return [frame[crop_y:crop_y + self.crop_size, crop_x:crop_x + self.crop_size] for frame in frames]

    def __getitem__(self, idx):
        video_file = self.video_files[idx]
        frames = self._read_video(video_file)

        # Ensure enough frames are available
        if len(frames) < self.sequence_length * self.temp_stride:
            raise ValueError(f"Video {video_file} has fewer frames than required for sequence.")

        # Sample sequence with temporal stride
        start_frame = random.randint(0, len(frames) - self.sequence_length * self.temp_stride)
        sampled_frames = [frames[start_frame + i * self.temp_stride] for i in range(self.sequence_length)]

        # Crop frames
        #cropped_frames = self._crop_frames(sampled_frames)
        cropped_frames = sampled_frames

        # Convert frames to tensor
        tensor_frames = torch.stack([torch.tensor(frame).permute(2, 0, 1) for frame in cropped_frames])
        return tensor_frames

class TrainDataLoader():
    """Sequence data loader.
    Args:
        batch_size: (int)
            Size of the batches.
        file_root: (str)
            Path to directory with video sequences.
        sequence_length: (int)
            Frames to load per sequence.
        crop_size: (int)
            Size of the crops. The crops are in the same location in all frames in the sequence.
        random_shuffle: (bool, optional, default=True)
            Whether to randomly shuffle data.
        temp_stride: (int, optional, default=-1)
            Frame interval between each sequence.
            (if `temp_stride` < 0, `temp_stride` is set to `sequence_length`).
    """
    def __init__(self, batch_size, file_root, sequence_length, crop_size, random_shuffle=True, temp_stride=-1):
        self.dataset = VideoDataset(
            file_root=file_root,
            sequence_length=sequence_length,
            crop_size=crop_size,
            random_shuffle=random_shuffle,
            temp_stride=temp_stride
        )
        self.loader = DataLoader(self.dataset, batch_size=batch_size, shuffle=random_shuffle, drop_last=True)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        return iter(self.loader)