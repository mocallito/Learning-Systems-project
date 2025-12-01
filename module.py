import torch
import torch.nn as nn
import vdn_module

class ModdedInputCvBlock(nn.Module):
	'''(Conv with num_in_frames groups => BN => ReLU) + (Conv => BN => ReLU)'''
	def __init__(self, num_in_frames, out_ch):
		super(ModdedInputCvBlock, self).__init__()
		self.interm_ch = 30
		self.convblock = nn.Sequential(
			nn.Conv2d(num_in_frames*(3), num_in_frames*self.interm_ch, \
					  kernel_size=3, padding=1, groups=num_in_frames, bias=False),
			nn.BatchNorm2d(num_in_frames*self.interm_ch),
			nn.ReLU(inplace=True),
			nn.Conv2d(num_in_frames*self.interm_ch, out_ch, kernel_size=3, padding=1, bias=False),
			nn.BatchNorm2d(out_ch),
			nn.ReLU(inplace=True)
		)

	def forward(self, x):
		return self.convblock(x)

class ModdedDownBlock(nn.Module):
	'''Downscale + (Conv2d => BN => ReLU)*2'''
	def __init__(self, in_ch, out_ch):
		super(ModdedDownBlock, self).__init__()
		self.convblock = nn.Sequential(
			nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
			nn.BatchNorm2d(out_ch),
			nn.ReLU(inplace=True),
			vdn_module.CvBlock(out_ch, out_ch)
		)

	def forward(self, x):
		return self.convblock(x)

class ModdedUpBlock(nn.Module):
	'''(Conv2d => BN => ReLU)*2 + Upscale'''
	def __init__(self, in_ch, out_ch):
		super(ModdedUpBlock, self).__init__()
		self.convblock = nn.Sequential(
			vdn_module.CvBlock(in_ch, in_ch),
			nn.Conv2d(in_ch, out_ch*4, kernel_size=3, padding=1, stride=2, bias=False),
			nn.PixelShuffle(2)
		)

	def forward(self, x):
		return self.convblock(x)

class AlignmentModule(vdn_module.DenBlock):
    def __init__(self, num_recurrent_iters=1):
        super(AlignmentModule, self).__init__()
        self.num_recurrent_iters = num_recurrent_iters
        self.inc = ModdedInputCvBlock(num_in_frames=3, out_ch=self.chs_lyr0)
        
        self.downc0 = ModdedDownBlock(in_ch=self.chs_lyr0, out_ch=self.chs_lyr1)
        self.downc1 = ModdedDownBlock(in_ch=self.chs_lyr1, out_ch=self.chs_lyr2)
        self.upc2 = ModdedUpBlock(in_ch=self.chs_lyr2, out_ch=self.chs_lyr1)
        self.upc1 = ModdedUpBlock(in_ch=self.chs_lyr1, out_ch=self.chs_lyr0)
        

    def forward(self, in0, in1, in2):
        '''Args:
            inX: Tensor, [N, C, H, W] in the [0., 1.] range
            noise_map: Tensor [N, 1, H, W] in the [0., 1.] range
        '''
        # Initialize
        residual = torch.zeros_like(in1)  # Matches the input shape
        
        # Input convolution block
        x0 = self.inc(torch.cat((in0, in1, in2), dim=1))
        hidden1 = torch.zeros_like(x0)  # Matches the input shape
        hidden2 = torch.zeros_like(x0)  # Matches the input shape

        for _ in range(self.num_recurrent_iters):
            # Downsampling
            if _ != 0:
                x0 = x0 + hidden1
            x1 = self.downc0(x0)

            if _ != 0:
                x1 = x1 + hidden2
            x2 = self.downc1(x1)
            # Upsampling
            x2 = self.upc2(x2)
            hidden2 = x2

            # Upsampling
            x1 = self.upc1(x1 + x2)
            hidden1 = x1

            # Estimation
            residual = self.outc(x0 + x1)

        # Final residual estimation
        output = in0 - residual
        return output

class PropagationModule(nn.Module):
    def __init__(self, in_ch, hidden_ch):
        super(PropagationModule, self).__init__()
        self.conv_bn = nn.Sequential(
            nn.Conv2d(in_ch + hidden_ch, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
        )
        self.residual_blocks = nn.Sequential(
            *[nn.Sequential(
                nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1)
            ) for _ in range(5)]
        )
        self.conv = nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1, bias=False)
        self.out_conv = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
        )

    def forward(self, St, f_prev):
        # Concatenate aligned features and previous temporal features
        x = torch.cat([St, f_prev], dim=1)
        x = self.conv_bn(x)
        for _ in range(5):
            x_next = self.conv(x)
            x = x + x_next
        #final = self.residual_blocks(x)
        ft = self.conv(x)
        f_next = self.out_conv(x)
        return ft, f_next

class UpsamplingModule(nn.Module):
    def __init__(self, in_channels, upsampling_ch, upscale_factor=2):
        super(UpsamplingModule, self).__init__()
        self.bicubic_upsample = nn.Upsample(scale_factor=upscale_factor, mode='bicubic', align_corners=False)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)
        self.output_conv = nn.Conv2d(upsampling_ch // (upscale_factor ** 2), 3, kernel_size=3, padding=1)
        self.conv = nn.Conv2d(upsampling_ch // (upscale_factor ** 2)+in_channels, 3, kernel_size=3, padding=1)

    def forward(self, St, ft):
        # Bicubic upsampling
        St_upsampled = self.bicubic_upsample(St)

        # Pixel shuffle
        x = self.pixel_shuffle(ft)
        
        # TODO: double check, this is not what meant in the drawing
        #x = x + St_upsampled
        #x = torch.cat([x], dim=1)  # Concatenate along channel dimension

        x = torch.cat([St_upsampled, x], dim=1)  # Concatenate along channel dimension
        return self.conv(x)