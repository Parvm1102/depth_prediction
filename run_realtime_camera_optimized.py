import argparse
import cv2
import numpy as np
import torch
import matplotlib
import threading
import queue
import time
from depth_anything_v2.dpt import DepthAnythingV2

# Set up argument parser
parser = argparse.ArgumentParser(description='Optimized real-time depth estimation from camera')
parser.add_argument('--encoder', default='vits', type=str, 
                   choices=['vits', 'vitb', 'vitl', 'vitg'],
                   help='Model encoder type (vits is fastest)')
parser.add_argument('--camera-id', default=0, type=int,
                   help='Camera device ID (usually 0 for default camera)')
parser.add_argument('--input-size', default=392, type=int,
                   help='Input size for model inference (smaller = faster)')
parser.add_argument('--grayscale', action='store_true',
                   help='Display grayscale depth map instead of colored')
parser.add_argument('--skip-frames', default=1, type=int,
                   help='Process every Nth frame (1=all frames, 2=every other frame)')
parser.add_argument('--camera-fps', default=30, type=int,
                   help='Camera FPS setting')
parser.add_argument('--camera-width', default=640, type=int,
                   help='Camera width (smaller = faster)')
parser.add_argument('--camera-height', default=480, type=int,
                   help='Camera height (smaller = faster)')
parser.add_argument('--queue-size', default=2, type=int,
                   help='Frame queue size for threading')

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

# Enable optimizations
if DEVICE == 'cuda':
    depth_anything = torch.compile(depth_anything, mode='reduce-overhead')
    print("CUDA optimizations enabled")

print("Model loaded successfully!")

# Set up camera with optimized settings
cap = cv2.VideoCapture(args.camera_id)
if not cap.isOpened():
    print(f"Error: Cannot open camera with ID {args.camera_id}")
    exit(1)

# Set camera properties for better performance
cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
cap.set(cv2.CAP_PROP_FPS, args.camera_fps)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer to get latest frames

# Get actual camera properties
actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = int(cap.get(cv2.CAP_PROP_FPS))
print(f"Camera resolution: {actual_width}x{actual_height} @ {actual_fps} FPS")

# Set up colormap for depth visualization (pre-compute for efficiency)
if not args.grayscale:
    cmap = matplotlib.colormaps.get_cmap('Spectral_r')

# Threading setup for frame capture
frame_queue = queue.Queue(maxsize=args.queue_size)
result_queue = queue.Queue(maxsize=args.queue_size)

def capture_frames():
    """Separate thread for frame capture"""
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Keep only the latest frame
        if not frame_queue.full():
            frame_queue.put(frame)
        else:
            try:
                frame_queue.get_nowait()  # Remove old frame
                frame_queue.put(frame)    # Add new frame
            except queue.Empty:
                frame_queue.put(frame)

def process_depth():
    """Separate thread for depth processing"""
    frame_count = 0
    
    while True:
        try:
            frame = frame_queue.get(timeout=1.0)
        except queue.Empty:
            continue
            
        frame_count += 1
        
        # Skip frames if requested
        if frame_count % args.skip_frames != 0:
            continue
        
        # Convert BGR to RGB for the model
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Predict depth
        with torch.no_grad():
            depth = depth_anything.infer_image(rgb_frame, args.input_size)
        
        # Normalize depth for visualization
        depth_normalized = (depth - depth.min()) / (depth.max() - depth.min())
        
        if args.grayscale:
            # Grayscale depth map
            depth_vis = (depth_normalized * 255).astype(np.uint8)
            depth_colored = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)
        else:
            # Colored depth map
            depth_colored = (cmap(depth_normalized)[:, :, :3] * 255).astype(np.uint8)
            depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_RGB2BGR)
        
        # Resize depth map to match original frame size
        depth_colored = cv2.resize(depth_colored, (actual_width, actual_height))
        
        # Store result
        if not result_queue.full():
            result_queue.put((frame, depth_colored))
        else:
            try:
                result_queue.get_nowait()  # Remove old result
                result_queue.put((frame, depth_colored))
            except queue.Empty:
                result_queue.put((frame, depth_colored))

# Start threads
capture_thread = threading.Thread(target=capture_frames, daemon=True)
process_thread = threading.Thread(target=process_depth, daemon=True)
capture_thread.start()
process_thread.start()

print("Optimized real-time depth estimation started!")
print(f"Using model: {args.encoder}, input size: {args.input_size}")
print(f"Processing every {args.skip_frames} frame(s)")
print("Press 'q' to quit, 's' to save current frame, 'g' to toggle grayscale")
print("Press '+' to decrease skip frames (faster), '-' to increase skip frames (slower)")

# Control variables
show_grayscale = args.grayscale
skip_frames = args.skip_frames
last_time = time.time()
fps_history = []
save_count = 0

# Main display loop
try:
    while True:
        try:
            frame, depth_colored = result_queue.get(timeout=0.1)
        except queue.Empty:
            # No new result, continue
            cv2.waitKey(1)
            continue
        
        # Create side-by-side display
        combined_frame = np.hstack([frame, depth_colored])
        
        # Add text overlays
        cv2.putText(combined_frame, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(combined_frame, "Depth Map", (actual_width + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Calculate and display FPS
        current_time = time.time()
        if current_time - last_time > 0:
            fps = 1.0 / (current_time - last_time)
            fps_history.append(fps)
            if len(fps_history) > 10:
                fps_history.pop(0)
            avg_fps = sum(fps_history) / len(fps_history)
        else:
            avg_fps = 0
        last_time = current_time
        
        cv2.putText(combined_frame, f"FPS: {avg_fps:.1f}", (10, combined_frame.shape[0] - 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(combined_frame, f"Skip: {skip_frames}", (10, combined_frame.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display the result
        cv2.imshow('Optimized Real-time Depth Estimation', combined_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frame
            filename = f"realtime_depth_optimized_{save_count:04d}.jpg"
            cv2.imwrite(filename, combined_frame)
            print(f"Saved frame: {filename}")
            save_count += 1
        elif key == ord('g'):
            # Toggle grayscale
            show_grayscale = not show_grayscale
            args.grayscale = show_grayscale
            print(f"Grayscale mode: {'ON' if show_grayscale else 'OFF'}")
        elif key == ord('+') or key == ord('='):
            # Decrease skip frames (process more frames = faster updates)
            skip_frames = max(1, skip_frames - 1)
            args.skip_frames = skip_frames
            print(f"Skip frames: {skip_frames}")
        elif key == ord('-'):
            # Increase skip frames (process fewer frames = slower updates but less CPU)
            skip_frames += 1
            args.skip_frames = skip_frames
            print(f"Skip frames: {skip_frames}")

except KeyboardInterrupt:
    print("\nInterrupted by user")

finally:
    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("Camera released and windows closed")
