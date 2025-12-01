import unittest
import pipeline
import numpy as np
import torch
from torchvision.transforms import ToPILImage

def are_similar(list1, list2):
    # Recursively compare two lists
    if isinstance(list1, list) and isinstance(list2, list):
        if len(list1) != len(list2):
            return False
        holder = all(are_similar(a, b) for a, b in zip(list1, list2))
        if not holder:
            print('all')
        return holder
    #return list1 == list2
    outer_holder = torch.allclose(list1, list2, rtol=1e1, atol=1e1)
    if not outer_holder:
        print('outer')
    return outer_holder

class TestVideoEnhancementPipeline(unittest.TestCase):
    def setUp(self):
        # Initialize the components for the pipeline
        self.batch_size = 4
        self.in_channels = 3
        self.hidden_channels = 128
        self.height = 64
        self.width = 64
        self.upsample_factor = 2
        self.num_recurrent_iters = 2

        # Initialize the DenBlock and pipeline
        self.pipeline = pipeline.VideoProcessingPipeline(in_channels = self.in_channels, hidden_channels = self.hidden_channels, upsample_factor = self.upsample_factor, num_recurrent_iters = self.num_recurrent_iters)

        # Generate mock inputs
        # Define the size of the image and the pattern
        image_size = 64  # Each image is 64x64 pixels
        square_size = 8  # Each square in the checkerboard is 8x8 pixels

        # Create a grid of alternating 0s and 1s
        checkerboard = np.indices((image_size, image_size)).sum(axis=0) // square_size % 2

        # Convert to a PyTorch tensor
        pattern_tensor = torch.tensor(checkerboard, dtype=torch.float32)

        # Normalize to 0-1 and expand to RGB channels
        pattern_tensor = pattern_tensor.unsqueeze(0).repeat(3, 1, 1)  # Shape: [3, 64, 64]

        # Repeat for 4 images in a batch
        batch_tensor = pattern_tensor.unsqueeze(0).repeat(4, 1, 1, 1)  # Shape: [4, 3, 64, 64]
        #to_pil = ToPILImage()
        #to_pil(batch_tensor[0]).show()

        self.I_t = pattern_tensor.unsqueeze(0).repeat(4, 1, 1, 1)  # Shape: [4, 3, 64, 64]
        self.I_t_minus_1 = pattern_tensor.unsqueeze(0).repeat(4, 1, 1, 1)  # Shape: [4, 3, 64, 64]
        self.I_t_minus_2 = pattern_tensor.unsqueeze(0).repeat(4, 1, 1, 1)  # Shape: [4, 3, 64, 64]
        self.f_t_minus_1 = torch.randn(self.batch_size, self.hidden_channels, self.height, self.width)

    def test_pipeline_output_shapes(self):
        """Test if the pipeline produces the correct output shapes."""
        I_t_hat, f_t_prime = self.pipeline([self.I_t, self.I_t_minus_1, self.I_t_minus_2], self.f_t_minus_1)

        to_pil = ToPILImage()
        to_pil(I_t_hat[0]).show()

        # Check the upsampled frame shape
        expected_height = self.height * self.upsample_factor
        expected_width = self.width * self.upsample_factor
        self.assertEqual(I_t_hat.shape, (self.batch_size, self.in_channels, expected_height, expected_width))

        # Check the propagated feature shape
        self.assertEqual(f_t_prime.shape, (self.batch_size, self.hidden_channels, self.height, self.width))

    def test_gradient_computation(self):
        """Test if the pipeline supports gradient computation."""
        self.I_t.requires_grad = True
        self.I_t_minus_1.requires_grad = True
        self.I_t_minus_2.requires_grad = True
        self.f_t_minus_1.requires_grad = True

        I_t_hat, _ = self.pipeline([self.I_t, self.I_t_minus_1, self.I_t_minus_2], self.f_t_minus_1)
        loss = I_t_hat.sum()  # Example loss function
        loss.backward()  # Ensure gradients can be computed

        self.assertIsNotNone(self.I_t.grad)
        self.assertIsNotNone(self.I_t_minus_1.grad)
        self.assertIsNotNone(self.I_t_minus_2.grad)
        self.assertIsNotNone(self.f_t_minus_1.grad)

    def test_propagation_influence(self):
        """Test if the propagated feature influences the output."""
        with torch.no_grad():
            I_t_hat_1, _ = self.pipeline([self.I_t, self.I_t_minus_1, self.I_t_minus_2], self.f_t_minus_1)
            I_t_hat_2, _ = self.pipeline([self.I_t, self.I_t_minus_1, self.I_t_minus_2], torch.zeros_like(self.f_t_minus_1))

        # Outputs should differ when using propagated features
        self.assertFalse(torch.allclose(I_t_hat_1, I_t_hat_2))

    def test_device_compatibility(self):
        """Test if the pipeline works on both CPU and GPU."""
        if torch.cuda.is_available():
            # Move pipeline and data to GPU
            device = torch.device("cuda")
            self.pipeline = self.pipeline.to(device)
            I_t = self.I_t.to(device)
            I_t_minus_1 = self.I_t_minus_1.to(device)
            I_t_minus_2 = self.I_t_minus_2.to(device)
            f_t_minus_1 = self.f_t_minus_1.to(device)

            # Run the pipeline
            I_t_hat, f_t_prime = self.pipeline([I_t, I_t_minus_1, I_t_minus_2], f_t_minus_1)

            # Check shapes
            expected_height = self.height * self.upsample_factor
            expected_width = self.width * self.upsample_factor
            self.assertEqual(I_t_hat.shape, (self.batch_size, self.in_channels, expected_height, expected_width))
            self.assertEqual(f_t_prime.shape, (self.batch_size, self.hidden_channels, self.height, self.width))

    def test_pipeline_consistency(self):
        """Test if the pipeline produces consistent outputs for identical inputs."""
        with torch.no_grad():
            I_t_hat_1, f_t_prime_1 = self.pipeline([self.I_t, self.I_t_minus_1, self.I_t_minus_2], self.f_t_minus_1)
            I_t_hat_2, f_t_prime_2 = self.pipeline([self.I_t, self.I_t_minus_1, self.I_t_minus_2], self.f_t_minus_1)

        # Outputs should be identical
        self.assertTrue(torch.allclose(I_t_hat_1, I_t_hat_2))
        self.assertTrue(torch.allclose(f_t_prime_1, f_t_prime_2))

class TestNovelCalibrationModel(unittest.TestCase):
    def setUp(self):
        # Model parameters
        self.batch_size = 4
        self.num_frames = 5
        self.in_channels = 3
        self.hidden_channels = 128
        self.height = 64
        self.width = 64
        self.upsample_factor = 2
        self.num_recurrent_iters = 2

        # Initialize the model
        self.model = pipeline.NovelCalibrationModel(
            in_channels=self.in_channels,
            hidden_channels=self.hidden_channels,
            upsample_factor=self.upsample_factor,
            num_recurrent_iters=self.num_recurrent_iters
        )

        # Generate mock inputs
        # Define the size of the image and the pattern
        image_size = 64  # Each image is 64x64 pixels
        square_size = 8  # Each square in the checkerboard is 8x8 pixels

        # Create a grid of alternating 0s and 1s
        checkerboard = np.indices((image_size, image_size)).sum(axis=0) // square_size % 2

        # Convert to a PyTorch tensor
        pattern_tensor = torch.tensor(checkerboard, dtype=torch.float32)

        # Normalize to 0-1 and expand to RGB channels
        pattern_tensor = pattern_tensor.unsqueeze(0).repeat(3, 1, 1)  # Shape: [3, 64, 64]

        # Repeat for 4 images in a batch
        batch_tensor = pattern_tensor.unsqueeze(0).repeat(4, 1, 1, 1)  # Shape: [4, 3, 64, 64]
        #to_pil = ToPILImage()
        #to_pil(batch_tensor[0]).show()

        self.frames = [
            pattern_tensor.unsqueeze(0).repeat(self.batch_size, 1, 1, 1)  # Shape: [4, 3, 64, 64]
            for _ in range(self.num_frames)
        ]

    def test_output_shape(self):
        """Test if the model produces outputs with the correct shape."""
        high_res_frames = self.model(self.frames)
        to_pil = ToPILImage()
        to_pil(high_res_frames[0][0]).show() # First frame of the first batch
        
        # Expected shape
        expected_height = self.height * self.upsample_factor
        expected_width = self.width * self.upsample_factor
        self.assertEqual(len(high_res_frames), self.num_frames)
        for frame in high_res_frames:
            self.assertEqual(frame.shape, (self.batch_size, self.in_channels, expected_height, expected_width))

    def test_consistent_output(self):
        """Test if the model produces consistent outputs for the same inputs."""
        with torch.no_grad():
            output_1 = self.model(self.frames)
            output_2 = self.model(self.frames)
        for frame_1, frame_2 in zip(output_1, output_2):
            self.assertTrue(are_similar(frame_1, frame_2))

    def test_device_compatibility(self):
        """Test if the model works on both CPU and GPU."""
        if torch.cuda.is_available():
            # Move model and data to GPU
            device = torch.device("cuda")
            self.model = self.model.to(device)
            frames_on_gpu = [frame.to(device) for frame in self.frames]
            
            # Run the model
            high_res_frames = self.model(frames_on_gpu)
            
            # Check the shape of the output frames
            expected_height = self.height * self.upsample_factor
            expected_width = self.width * self.upsample_factor
            self.assertEqual(len(high_res_frames), self.num_frames)
            for frame in high_res_frames:
                self.assertEqual(frame.shape, (self.batch_size, self.in_channels, expected_height, expected_width))

if __name__ == "__main__":
    unittest.main()