"""
SAM Video Subject Segmentation & Tracking for Inpainting
Segments and tracks subjects across video frames for AI inpainting (Wan 2.1, etc.)
"""

import cv2
import numpy as np
import torch
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from pathlib import Path
import json
from collections import defaultdict
from typing import List, Dict, Tuple
import colorsys

class VideoSubjectSegmenter:
    def __init__(self, sam_checkpoint: str, model_type: str = "vit_h", device: str = "cuda"):
        """
        Initialize SAM model for video segmentation.
        
        Args:
            sam_checkpoint: Path to SAM checkpoint (download from Meta)
            model_type: SAM model type ('vit_h', 'vit_l', or 'vit_b')
            device: 'cuda' or 'cpu'
        """
        print(f"Loading SAM model ({model_type})...")
        self.device = device
        sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        sam.to(device=device)
        
        # Conservative settings for better segmentation
        self.mask_generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=32,
            pred_iou_thresh=0.88,
            stability_score_thresh=0.92,
            crop_n_layers=1,
            crop_n_points_downscale_factor=2,
            min_mask_region_area=100,
        )
        
        self.subject_colors = {}
        self.next_subject_id = 0
        self.subject_history = defaultdict(list)
        
    def generate_distinct_color(self, subject_id: int) -> Tuple[int, int, int]:
        """Generate visually distinct colors for each subject."""
        hue = (subject_id * 0.618033988749895) % 1.0  # Golden ratio
        saturation = 0.8 + (subject_id % 3) * 0.1
        value = 0.9
        rgb = colorsys.hsv_to_rgb(hue, saturation, value)
        return tuple(int(c * 255) for c in rgb)
    
    def calculate_mask_features(self, mask: np.ndarray, bbox: List[int]) -> Dict:
        """Calculate features for mask tracking."""
        x, y, w, h = bbox
        center = (x + w // 2, y + h // 2)
        area = np.sum(mask)
        
        return {
            'center': center,
            'area': area,
            'bbox': bbox,
            'aspect_ratio': w / h if h > 0 else 0
        }
    
    def match_mask_to_subject(self, mask_features: Dict, frame_idx: int, 
                             threshold: float = 100.0) -> int:
        """
        Match a mask to existing subjects or create new subject.
        Uses conservative distance threshold.
        """
        if not self.subject_history:
            return self.create_new_subject(mask_features, frame_idx)
        
        best_match = None
        best_distance = float('inf')
        
        for subject_id, history in self.subject_history.items():
            if not history:
                continue
            
            # Get most recent feature
            last_feature = history[-1]['features']
            
            # Calculate distance based on center and area
            center_dist = np.sqrt(
                (mask_features['center'][0] - last_feature['center'][0]) ** 2 +
                (mask_features['center'][1] - last_feature['center'][1]) ** 2
            )
            
            area_ratio = abs(mask_features['area'] - last_feature['area']) / last_feature['area']
            
            # Combined distance metric
            distance = center_dist + area_ratio * 50
            
            if distance < best_distance:
                best_distance = distance
                best_match = subject_id
        
        # Conservative: create new subject if distance too large
        if best_distance > threshold:
            return self.create_new_subject(mask_features, frame_idx)
        
        return best_match
    
    def create_new_subject(self, mask_features: Dict, frame_idx: int) -> int:
        """Create a new subject ID."""
        subject_id = self.next_subject_id
        self.next_subject_id += 1
        self.subject_colors[subject_id] = self.generate_distinct_color(subject_id)
        self.subject_history[subject_id].append({
            'frame': frame_idx,
            'features': mask_features
        })
        return subject_id
    
    def process_frame(self, frame: np.ndarray, frame_idx: int) -> Tuple[List[Dict], np.ndarray]:
        """
        Process a single frame and return masks with subject IDs.
        
        Returns:
            masks_info: List of dicts with subject_id, mask, bbox, etc.
            visualization: Color-coded visualization image
        """
        print(f"  Generating masks for frame {frame_idx}...")
        masks = self.mask_generator.generate(frame)
        
        # Sort by area (largest first)
        masks = sorted(masks, key=lambda x: x['area'], reverse=True)
        
        masks_info = []
        visualization = np.zeros_like(frame)
        subject_mask_full = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
        
        for mask_data in masks:
            mask = mask_data['segmentation']
            bbox = mask_data['bbox']
            
            features = self.calculate_mask_features(mask, bbox)
            subject_id = self.match_mask_to_subject(features, frame_idx)
            
            # Update history
            if subject_id not in [h['frame'] for h in self.subject_history[subject_id]]:
                self.subject_history[subject_id].append({
                    'frame': frame_idx,
                    'features': features
                })
            
            color = self.subject_colors[subject_id]
            
            # Create visualization
            colored_mask = np.zeros_like(frame)
            colored_mask[mask] = color
            visualization = cv2.addWeighted(visualization, 1.0, colored_mask, 0.6, 0)
            
            # Create individual subject mask
            subject_mask_full[mask] = subject_id + 1  # +1 to avoid 0
            
            masks_info.append({
                'subject_id': subject_id,
                'mask': mask.astype(np.uint8) * 255,
                'bbox': bbox,
                'area': features['area'],
                'color': color
            })
        
        # Blend with original frame
        visualization = cv2.addWeighted(frame, 0.4, visualization, 0.6, 0)
        
        return masks_info, visualization, subject_mask_full
    
    def process_video(self, video_path: str, output_dir: str, 
                     max_frames: int = None, sample_rate: int = 1):
        """
        Process entire video and save masks for each subject.
        Generates masks in format compatible with Wan2.1 VACE (src_mask videos).
        
        Args:
            video_path: Path to input video
            output_dir: Directory to save outputs
            max_frames: Maximum frames to process (None for all)
            sample_rate: Process every Nth frame
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (output_path / "frames").mkdir(exist_ok=True)
        (output_path / "visualizations").mkdir(exist_ok=True)
        (output_path / "masks_by_subject").mkdir(exist_ok=True)
        (output_path / "combined_masks").mkdir(exist_ok=True)
        (output_path / "vace_masks").mkdir(exist_ok=True)  # For VACE-compatible masks
        
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Processing video: {video_path}")
        print(f"Total frames: {total_frames}, FPS: {fps}")
        print(f"Sample rate: every {sample_rate} frame(s)")
        
        frame_idx = 0
        processed_count = 0
        all_frame_data = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % sample_rate != 0:
                frame_idx += 1
                continue
            
            if max_frames and processed_count >= max_frames:
                break
            
            print(f"\nProcessing frame {frame_idx}/{total_frames}...")
            
            # Process frame
            masks_info, visualization, subject_mask_full = self.process_frame(frame, frame_idx)
            
            # Save original frame
            cv2.imwrite(str(output_path / "frames" / f"frame_{frame_idx:06d}.png"), frame)
            
            # Save visualization
            cv2.imwrite(str(output_path / "visualizations" / f"vis_{frame_idx:06d}.png"), visualization)
            
            # Save combined mask (all subjects with different IDs)
            cv2.imwrite(str(output_path / "combined_masks" / f"mask_{frame_idx:06d}.png"), subject_mask_full)
            
            # Save individual subject masks
            for mask_info in masks_info:
                subject_id = mask_info['subject_id']
                subject_dir = output_path / "masks_by_subject" / f"subject_{subject_id:03d}"
                subject_dir.mkdir(exist_ok=True)
                
                cv2.imwrite(str(subject_dir / f"mask_{frame_idx:06d}.png"), mask_info['mask'])
            
            # Create VACE-compatible mask (white=255 on black=0)
            # For each subject, create a separate mask video
            for mask_info in masks_info:
                subject_id = mask_info['subject_id']
                vace_dir = output_path / "vace_masks" / f"subject_{subject_id:03d}"
                vace_dir.mkdir(exist_ok=True, parents=True)
                
                # VACE expects white (255) for masked area, black (0) for unmasked
                vace_mask = mask_info['mask'].copy()
                cv2.imwrite(str(vace_dir / f"mask_{frame_idx:06d}.png"), vace_mask)
            
            # Store frame data
            frame_data = {
                'frame_idx': frame_idx,
                'subjects': [
                    {
                        'subject_id': m['subject_id'],
                        'bbox': m['bbox'],
                        'area': float(m['area']),
                        'color': m['color']
                    }
                    for m in masks_info
                ]
            }
            all_frame_data.append(frame_data)
            
            processed_count += 1
            frame_idx += 1
        
        cap.release()
        
        # Save metadata
        metadata = {
            'video_path': video_path,
            'total_frames_processed': processed_count,
            'sample_rate': sample_rate,
            'fps': fps,
            'subjects': {
                str(sid): {
                    'color': color,
                    'frames_appeared': len(self.subject_history[sid])
                }
                for sid, color in self.subject_colors.items()
            },
            'frames': all_frame_data
        }
        
        with open(output_path / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Create color legend
        self.create_color_legend(output_path / "subject_legend.png")
        
        # Create mask videos for VACE (one per subject)
        self.create_vace_mask_videos(output_path, fps, frame.shape[:2])
        
        print(f"\n✓ Processing complete!")
        print(f"✓ Processed {processed_count} frames")
        print(f"✓ Identified {len(self.subject_colors)} subjects")
        print(f"✓ Output saved to: {output_path}")
        print(f"✓ VACE mask videos created in: {output_path / 'vace_masks'}")
        
    def create_color_legend(self, output_path: Path):
        """Create a visual legend showing subject IDs and colors."""
        legend_height = max(300, len(self.subject_colors) * 40)
        legend = np.ones((legend_height, 400, 3), dtype=np.uint8) * 255
        
        for idx, (subject_id, color) in enumerate(sorted(self.subject_colors.items())):
            y = 30 + idx * 35
            cv2.rectangle(legend, (20, y), (70, y + 25), color, -1)
            cv2.rectangle(legend, (20, y), (70, y + 25), (0, 0, 0), 2)
            
            text = f"Subject {subject_id}"
            frames = len(self.subject_history[subject_id])
            text += f" ({frames} frames)"
            
            cv2.putText(legend, text, (85, y + 18), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        cv2.imwrite(str(output_path), legend)
    
    def create_vace_mask_videos(self, output_path: Path, fps: float, frame_size: Tuple[int, int]):
        """
        Create mask videos for Wan2.1 VACE from individual mask frames.
        VACE expects: white (255) = area to inpaint, black (0) = preserve.
        
        Args:
            output_path: Base output directory
            fps: Frames per second for output videos
            frame_size: (height, width) of video frames
        """
        print("\nCreating VACE mask videos...")
        vace_masks_dir = output_path / "vace_masks"
        
        for subject_id in sorted(self.subject_colors.keys()):
            subject_dir = vace_masks_dir / f"subject_{subject_id:03d}"
            if not subject_dir.exists():
                continue
            
            mask_files = sorted(subject_dir.glob("mask_*.png"))
            if not mask_files:
                continue
            
            # Create video writer
            output_video = output_path / "vace_masks" / f"subject_{subject_id:03d}_mask.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            height, width = frame_size
            out = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height), isColor=False)
            
            for mask_file in mask_files:
                mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                if mask.shape[:2] != (height, width):
                    mask = cv2.resize(mask, (width, height))
                out.write(mask)
            
            out.release()
            print(f"  ✓ Created {output_video.name}")
        
        print("✓ VACE mask videos complete!")
    
    def merge_subjects(self, subject_ids: List[int], output_dir: str):
        """
        Merge multiple subject IDs into one and regenerate masks.
        Call this after initial processing if subjects were over-segmented.
        
        Args:
            subject_ids: List of subject IDs to merge (will use first ID as primary)
            output_dir: Original output directory
        """
        output_path = Path(output_dir)
        primary_id = subject_ids[0]
        
        print(f"Merging subjects {subject_ids} into subject {primary_id}...")
        
        # Update metadata
        with open(output_path / "metadata.json", 'r') as f:
            metadata = json.load(f)
        
        # Merge subject histories
        for sid in subject_ids[1:]:
            self.subject_history[primary_id].extend(self.subject_history[sid])
            del self.subject_history[sid]
            del self.subject_colors[sid]
        
        # Update metadata
        metadata['subjects'] = {
            str(sid): {
                'color': color,
                'frames_appeared': len(self.subject_history[sid])
            }
            for sid, color in self.subject_colors.items()
        }
        
        # Update frame data
        for frame_data in metadata['frames']:
            for subject_info in frame_data['subjects']:
                if subject_info['subject_id'] in subject_ids[1:]:
                    subject_info['subject_id'] = primary_id
                    subject_info['color'] = self.subject_colors[primary_id]
        
        with open(output_path / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Regenerate merged masks
        for sid in subject_ids[1:]:
            old_dir = output_path / "masks_by_subject" / f"subject_{sid:03d}"
            primary_dir = output_path / "masks_by_subject" / f"subject_{primary_id:03d}"
            
            if old_dir.exists():
                for mask_file in old_dir.glob("*.png"):
                    # Read old mask
                    old_mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                    
                    # Read or create primary mask
                    primary_file = primary_dir / mask_file.name
                    if primary_file.exists():
                        primary_mask = cv2.imread(str(primary_file), cv2.IMREAD_GRAYSCALE)
                        # Combine masks (OR operation)
                        combined = cv2.bitwise_or(primary_mask, old_mask)
                    else:
                        combined = old_mask
                    
                    cv2.imwrite(str(primary_file), combined)
        
        # Recreate legend
        self.create_color_legend(output_path / "subject_legend.png")
        
        print(f"✓ Subjects merged successfully!")


def main():
    """
    Example usage:
    
    1. Download SAM checkpoint from:
       https://github.com/facebookresearch/segment-anything#model-checkpoints
    
    2. Install requirements:
       pip install torch torchvision opencv-python segment-anything
    
    3. Run this script
    """
    
    # Configuration
    SAM_CHECKPOINT = "sam_vit_h_4b8939.pth"  # Update with your path
    VIDEO_PATH = "input_video.mp4"  # Your input video
    OUTPUT_DIR = "output_segmentation"
    
    # Initialize segmenter
    segmenter = VideoSubjectSegmenter(
        sam_checkpoint=SAM_CHECKPOINT,
        model_type="vit_h",  # or "vit_l", "vit_b" for faster processing
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    # Process video
    segmenter.process_video(
        video_path=VIDEO_PATH,
        output_dir=OUTPUT_DIR,
        max_frames=None,  # Process all frames
        sample_rate=1  # Process every frame (increase for faster processing)
    )
    
    # Optional: Merge subjects if needed
    # After reviewing subject_legend.png, if subjects 2 and 5 are the same:
    # segmenter.merge_subjects([2, 5], OUTPUT_DIR)
    
    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("="*60)
    print("1. Review 'subject_legend.png' to see color-coded subjects")
    print("2. Check 'visualizations/' folder to verify segmentation")
    print("3. If any subjects are over-segmented (same object, different colors):")
    print("   - Note their subject IDs")
    print("   - Call: segmenter.merge_subjects([id1, id2, ...], OUTPUT_DIR)")
    print("4. Use mask videos in 'vace_masks/' for Wan 2.1 VACE inpainting:")
    print("   - subject_XXX_mask.mp4 = mask video (white=inpaint area)")
    print("   - Use with original video and text prompt in VACE")
    print("\nVACE Usage Example:")
    print("python vace_pipeline.py --base wan --task inpainting \\")
    print("  --video input_video.mp4 \\")
    print("  --mask_video output_segmentation/vace_masks/subject_000_mask.mp4 \\")
    print("  --prompt 'your inpainting prompt here'")
    print("="*60)


if __name__ == "__main__":
    main()
