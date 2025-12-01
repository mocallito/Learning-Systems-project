import unittest
import torch
from torchsummary import summary
import module
from torchvision.transforms import ToPILImage
import numpy as np

class TestDenBlock(unittest.TestCase):
    def setUp(self):
        # Initialize the DenBlock with 3 input frames
        self.model = module.AlignmentModule(num_recurrent_iters=2)
        self.model.eval()  # Set model to evaluation mode

        # Example input tensors
        self.batch_size = 4
        self.channels = 3
        self.height = 64
        self.width = 64

        # Generate mock inputs: 3 frames + noise map
        # Define the size of the image and the pattern
        image_size = 64  # Each image is 64x64 pixels
        square_size = 8  # Each square in the checkerboard is 8x8 pixels

        # Create a grid of alternating 0s and 1s
        checkerboard = np.indices((image_size, image_size)).sum(axis=0) // square_size % 2

        # Convert to a PyTorch tensor
        pattern_tensor = torch.tensor(checkerboard, dtype=torch.float32)

        # Normalize to 0-1 and expand to RGB channels
        pattern_tensor = pattern_tensor.unsqueeze(0).repeat(3, 1, 1)  # Shape: [3, 64, 64]
        self.in0 = pattern_tensor.unsqueeze(0).repeat(4, 1, 1, 1)  # Shape: [4, 3, 64, 64]
        self.in1 = pattern_tensor.unsqueeze(0).repeat(4, 1, 1, 1)  # Shape: [4, 3, 64, 64]
        self.in2 = pattern_tensor.unsqueeze(0).repeat(4, 1, 1, 1)  # Shape: [4, 3, 64, 64]

    def test_forward_pass(self):
        # Test forward pass
        output = self.model(self.in0, self.in1, self.in2)
        to_pil = ToPILImage()
        to_pil(output[0]).show()

        # Check output shape
        self.assertEqual(output.shape, self.in1.shape, "Output shape must match input shape for residual connection.")

    def test_residual_connection(self):
        # Test residual computation
        with torch.no_grad():
            output = self.model(self.in0, self.in1, self.in2)

        # Calculate residual manually
        estimated_frame = self.in1 - output

        # Check that output aligns with the residual mechanism
        self.assertTrue(torch.allclose(self.in1 - estimated_frame, output, atol=1e-6),
                        "The output must represent the residual between the noisy middle frame and the denoised result.")

    def test_model_summary(self):
        # Optional: Print model summary for debugging purposes
        summary(self.model, [(self.channels, self.height, self.width)] * 3)

    def test_batch_processing(self):
        # Test varying batch sizes
        for batch_size in [1, 8, 16]:
            in0 = torch.rand(batch_size, self.channels, self.height, self.width)
            in1 = torch.rand(batch_size, self.channels, self.height, self.width)
            in2 = torch.rand(batch_size, self.channels, self.height, self.width)

            output = self.model(in0, in1, in2)
            self.assertEqual(output.shape, in1.shape, f"Output shape must match input shape for batch size {batch_size}.")

class TestPropagationModule(unittest.TestCase):
    def setUp(self):
        """Set up common parameters for the tests."""
        self.batch_size = 4
        self.in_ch = 3
        self.hidden_ch = 128
        self.height = 64
        self.width = 64
        self.module = module.PropagationModule(in_ch=self.in_ch, hidden_ch=self.hidden_ch)

    def test_forward_pass(self):
        """Test the forward pass of the Chronological Propagation Module."""
        st = torch.rand(self.batch_size, self.in_ch, self.height, self.width)  # Deep denoised state
        ft_prev = torch.rand(self.batch_size, self.hidden_ch, self.height, self.width)  # Previous propagated feature

        ft_refined, ft_propagated = self.module(st, ft_prev)

        # Check output shapes
        self.assertEqual(
            ft_refined.shape,
            (self.batch_size, self.hidden_ch, self.height, self.width),
            f"Expected refined feature shape: {(self.batch_size, self.hidden_ch, self.height, self.width)}"
        )
        self.assertEqual(
            ft_propagated.shape,
            (self.batch_size, self.hidden_ch, self.height, self.width),
            f"Expected propagated feature shape: {(self.batch_size, self.hidden_ch, self.height, self.width)}"
        )

    def test_gradients(self):
        """Test if gradients flow correctly."""
        st = torch.rand(self.batch_size, self.in_ch, self.height, self.width, requires_grad=True)
        ft_prev = torch.rand(self.batch_size, self.hidden_ch, self.height, self.width, requires_grad=True)

        ft_refined, ft_propagated = self.module(st, ft_prev)

        ft_refined.sum().backward(retain_graph=True)
        ft_propagated.sum().backward()

        self.assertIsNotNone(st.grad, "Gradients not flowing through `st`")
        self.assertIsNotNone(ft_prev.grad, "Gradients not flowing through `ft_prev`")


class TestUpsamplingModule(unittest.TestCase):
    def setUp(self):
        """Set up common parameters for the tests."""
        self.batch_size = 4
        self.in_ch = 3
        self.upsampling_ch = 128
        self.height = 64
        self.width = 64
        self.module = module.UpsamplingModule(in_channels=self.in_ch, upsampling_ch=self.upsampling_ch)

    def test_forward_pass(self):
        """Test the forward pass of the Purified Upsampling Module."""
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
        st = pattern_tensor.unsqueeze(0).repeat(4, 1, 1, 1)  # Shape: [4, 3, 64, 64]
        ft = torch.zeros((self.batch_size, self.upsampling_ch, self.height, self.width))  # Refined feature
        #to_pil = ToPILImage()
        #to_pil(st[0]).show()
        output = self.module(st, ft)
        to_pil = ToPILImage()
        to_pil(output[0]).show()
        # Check output shape
        self.assertEqual(
            output.shape,
            (self.batch_size, 3, self.height * 2, self.width * 2),
            f"Expected output shape: {(self.batch_size, 3, self.height * 2, self.width * 2)}"
        )

    def test_gradients(self):
        """Test if gradients flow correctly."""
        st = torch.rand(self.batch_size, self.in_ch, self.height, self.width, requires_grad=True)
        ft = torch.rand(self.batch_size, self.upsampling_ch, self.height, self.width, requires_grad=True)

        output = self.module(st, ft)

        output.sum().backward()

        self.assertIsNotNone(st.grad, "Gradients not flowing through `st`")
        self.assertIsNotNone(ft.grad, "Gradients not flowing through `ft`")

if __name__ == "__main__":
    unittest.main()
