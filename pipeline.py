from module import *

class VideoProcessingPipeline(nn.Module):
    def __init__(self, in_channels, hidden_channels, upsample_factor, num_recurrent_iters):
        super(VideoProcessingPipeline, self).__init__()
        self.alignment = AlignmentModule(num_recurrent_iters)
        self.propagation = PropagationModule(in_channels, hidden_channels)
        self.upsampling = UpsamplingModule(in_channels, hidden_channels, upsample_factor)
        self.hidden_channels = hidden_channels

    def forward(self, frames, f_prev):
        # Noise-eliminated alignment
        St = self.alignment(frames[0], frames[1], frames[2])

        # Chronological propagation
        ft, f_next = self.propagation(St, f_prev)

        # Purified upsampling
        high_res_frame = self.upsampling(St, ft)
        return high_res_frame, f_next

class NovelCalibrationModel(nn.Module):
    def __init__(self, in_channels = 3, hidden_channels = 128, upsample_factor = 2, num_recurrent_iters = 2):
        super(NovelCalibrationModel, self).__init__()
        self.pipeline = VideoProcessingPipeline(in_channels, hidden_channels, upsample_factor, num_recurrent_iters)
    
    def forward(self, frames):
        # Initializing
        result = []
        shape = list(frames[0].shape) # Shape of frame but has the hidden neurons
        shape[1] = self.pipeline.hidden_channels
        ft = torch.randn(shape)
        
        for _ in range(len(frames)):
            st, ft = self.pipeline(frames, ft)
            result.append(st)
        return result