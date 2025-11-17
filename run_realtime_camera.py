import argparse
import cv2
import numpy as np
import torch
import matplotlib
from depth_anything_v2.dpt import DepthAnythingV2

# Set up argument parser
parser = argparse.ArgumentParser(description='Real-time depth estimation from camera')
parser.add_argument('--encoder', default='vitb', type=str, 
                   choices=['vits', 'vitb', 'vitl', 'vitg'],
                   help='Model encoder type')
parser.add_argument('--camera-id', default=0, type=int,
                   help='Camera device ID (usually 0 for default camera)')
parser.add_argument('--input-size', default=518, type=int,
                   help='Input size for model inference')
parser.add_argument('--grayscale', action='store_true',
                   help='Display grayscale depth map instead of colored')
parser.add_argument('--fps-limit', default=30, type=int,
                   help='Limit FPS for processing (to reduce CPU load)')

args = parser.parse_args()

# Device setup
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

# Model configurations
model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
}

# Load model
print(f"Loading {args.encoder} model...")
depth_anything = DepthAnythingV2(**model_configs[args.encoder])
depth_anything.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_{args.encoder}.pth', map_location='cpu'))
depth_anything = depth_anything.to(DEVICE).eval()
print("Model loaded successfully!")

# Set up camera
cap = cv2.VideoCapture(args.camera_id)
if not cap.isOpened():
    print(f"Error: Cannot open camera with ID {args.camera_id}")
    exit(1)

# Get camera properties
original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Camera resolution: {original_width}x{original_height}")

# Set up colormap for depth visualization
if not args.grayscale:
    cmap = matplotlib.colormaps.get_cmap('Spectral_r')

# FPS control
import time
frame_time = 1.0 / args.fps_limit

print("Real-time depth estimation started!")
print("Press 'q' to quit, 's' to save current frame, 'g' to toggle grayscale")

# Control variables
show_grayscale = args.grayscale
frame_count = 0
last_time = time.time()

try:
    while True:
        start_time = time.time()
        
        # Capture frame
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read frame from camera")
            break
        
        # Convert BGR to RGB for the model
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Predict depth
        with torch.no_grad():
            depth = depth_anything.infer_image(rgb_frame, args.input_size)
        
        # Normalize depth for visualization
        depth_normalized = (depth - depth.min()) / (depth.max() - depth.min())
        
        if show_grayscale:
            # Grayscale depth map
            depth_vis = (depth_normalized * 255).astype(np.uint8)
            depth_colored = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)
        else:
            # Colored depth map
            depth_colored = (cmap(depth_normalized)[:, :, :3] * 255).astype(np.uint8)
            depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_RGB2BGR)
        
        # Resize depth map to match original frame size
        depth_colored = cv2.resize(depth_colored, (original_width, original_height))
        
        # Create side-by-side display
        combined_frame = np.hstack([frame, depth_colored])
        
        # Add text overlays
        cv2.putText(combined_frame, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(combined_frame, "Depth Map", (original_width + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Calculate and display FPS
        current_time = time.time()
        fps = 1.0 / (current_time - last_time) if (current_time - last_time) > 0 else 0
        last_time = current_time
        cv2.putText(combined_frame, f"FPS: {fps:.1f}", (10, combined_frame.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display the result
        cv2.imshow('Real-time Depth Estimation - Press q to quit', combined_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frame
            filename = f"realtime_depth_{frame_count:04d}.jpg"
            cv2.imwrite(filename, combined_frame)
            print(f"Saved frame: {filename}")
        elif key == ord('g'):
            # Toggle grayscale
            show_grayscale = not show_grayscale
            print(f"Grayscale mode: {'ON' if show_grayscale else 'OFF'}")
        
        frame_count += 1
        
        # FPS limiting
        elapsed = time.time() - start_time
        if elapsed < frame_time:
            time.sleep(frame_time - elapsed)

except KeyboardInterrupt:
    print("\nInterrupted by user")

finally:
    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("Camera released and windows closed")
