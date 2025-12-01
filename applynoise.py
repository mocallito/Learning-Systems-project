import sys
sys.path.remove('/opt/ros/kinetic/lib/python2.7/dist-packages') # in order to import cv2 under python3
import cv2
import numpy as np
import os
import random
import time

def add_awgn_noise(frame, mean=0, sigma=20):
    """
    Add Additive White Gaussian Noise to an image (frame).
    :param frame: Input frame (image).
    :param mean: Mean of the Gaussian noise.
    :param sigma: Standard deviation of the Gaussian noise.
    :return: Noisy frame.
    """
    noise = np.random.normal(mean, sigma, frame.shape).astype(np.float32)
    noisy_frame = frame.astype(np.float32) + noise
    noisy_frame = np.clip(noisy_frame, 0, 255).astype(np.uint8)
    return noisy_frame

def apply_noise_vid():
    # Path to input video
    input_video_path = 'vecteezy_grey-background-with-fire-effect_16926137.mp4'
    output_video_path = 'noise_vecteezy_grey-background-with-fire-effect_16926137.mp4'

    # Read the input video
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print("Error: Cannot open video.")
        exit()

    #print(cv2.getBuildInformation())

    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec

    # Define the VideoWriter
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Add AWGN to the frame
        noisy_frame = add_awgn_noise(frame)

        # Write the noisy frame to the output video
        out.write(noisy_frame)

    # Release resources
    cap.release()
    out.release()
    print("Output video saved at:", output_video_path)

def add_awgn_noise(frame, std_dev):
    """
    Adds Additive White Gaussian Noise (AWGN) to the input frame.
    """
    noise = np.random.normal(0, std_dev, frame.shape).astype(np.float32)
    noisy_frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy_frame

def downscale_frame(frame, img_size=96):
    return cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_CUBIC)

def process_davis_dataset(input_txt_path, output_folder, group_size=5, max_std_dev=50, min_std_dev=10):
    """
    Processes images from a nested directory structure defined in a text file and groups them.
    """
    os.makedirs(output_folder, exist_ok=True)
    
    # Read all image paths from the text file
    with open(input_txt_path, 'r') as file:
        lines = [line.split()[0] for line in file.readlines()]
    
    # Shuffle the list to ensure randomness in grouping
    #random.shuffle(lines)
    
    for i in range(0, len(lines), group_size):
        group = lines[i:i + group_size]  # Get a subset of images
        
        # Skip incomplete groups if the remaining count is less than the group size
        #if len(group) < group_size:
        #    break
        
        group_images = []
        cropping = random.randrange(0,1) > 0
        for j, img_path in enumerate(group):
            frame = cv2.imread('DAVIS'+img_path)
            if frame is None:
                print(f"Failed to load image: {img_path}")
                continue
            
            # Generate a random standard deviation for noise
            std_dev = random.uniform(min_std_dev, max_std_dev)
            
            # Add AWGN to the frame
            noisy_frame = add_awgn_noise(frame, std_dev=std_dev)

            # Randomly crop frame
            cropped_frame = downscale_frame(noisy_frame) if cropping else noisy_frame

            dirname = os.path.join(output_folder, os.path.dirname(lines[i+j])[1:])
            os.makedirs(dirname, exist_ok=True)
            base_name = os.path.splitext(lines[i+j])[0]
            output_path = output_folder+ f"{base_name}.png"

            # Save with specified PNG compression and strategy
            compression_level = 9  # Example: Moderate compression
            compression_strategy = cv2.IMWRITE_PNG_STRATEGY_DEFAULT

            saved = False
            try:
                saved = cv2.imwrite(output_path, cropped_frame, [
                    cv2.IMWRITE_PNG_COMPRESSION, compression_level,
                    cv2.IMWRITE_PNG_STRATEGY, compression_strategy
                ])
            except Exception as e:
                print('Failed', e)
            if saved:
                #print(f"Saved: {output_path}")
                pass
            else:
                print(f"Failed to save: {output_path}")

            time.sleep(0.2)
            #group_images.append(cropped_frame)
        
        '''
        if len(group_images) == group_size:
            # Save the group as individual images or as a combined patch
            for j, img in enumerate(group_images):
                dirname = os.path.join(output_folder, os.path.dirname(lines[i+j])[1:])
                os.makedirs(dirname, exist_ok=True)
                base_name = os.path.splitext(lines[i+j])[0]
                output_path = output_folder+ f"{base_name}.png"
                saved = False
                try:
                    if img is not None and img.size > 0:
                        saved = cv2.imwrite(output_path, img)
                except Exception as e:
                    print('Failed', e)
                if saved:
                    print(f"Saved: {output_path}")
                else:
                    print(f"Failed to save: {output_path}")
        '''

'''
# Example usage
input_txt_path = '/mnt/data/train.txt'  # Path to your train.txt file
output_folder = 'path/to/output_patches'
process_davis_dataset(input_folder, output_folder, patch_size=96, num_patches=5)
'''

if __name__ == "__main__":
    input_txt_path = r'DAVIS/ImageSets/1080p/train.txt'
    output_folder = r'noise_DAVIS'
    #apply_noise_vid()
    process_davis_dataset(input_txt_path, output_folder, group_size=5)