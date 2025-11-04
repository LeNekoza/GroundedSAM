from transformers import AutoProcessor, GroundingDinoForObjectDetection
from PIL import Image, ImageDraw, ImageFont
import requests
import torch
import matplotlib.pyplot as plt
import warnings

#url = "http://images.cocodataset.org/val2017/000000039769.jpg"
#image = Image.open(requests.get(url, stream=True).raw)
image = Image.open("./img.png").convert("RGB")

# Multiple text prompts - each phrase separated by " . " (space-dot-space)
# IMPORTANT: Keep spaces around the dots!
# Good: "cat . dog . bird"
# Bad: "cat. dog. bird" or "cat.dog.bird"

# Include all the variants you want to detect
# These will be mapped to canonical names via LABEL_ALIASES below
text = "rooftop . roof edge . window . door . tree . porch . shrub . flower pot . small plant . garden . "

# If detection fails with multiple terms, try:
# 1. Simpler terms: "rooftop . roof . roofline"
# 2. Single term: "rooftop ."
# 3. Lower box_threshold: 0.25 or 0.30
# 4. Lower text_threshold: 0.20

processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
model = GroundingDinoForObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base")

inputs = processor(images=image, text=text, return_tensors="pt")
outputs = model(**inputs)

# convert outputs (bounding boxes and class logits) to COCO API
target_sizes = torch.tensor([image.size[::-1]])
results = processor.post_process_grounded_object_detection(
    outputs, 
    inputs.input_ids, 
    threshold=0.25,  # Lowered from 0.35 for more detections
    text_threshold=0.20,  # Lowered from 0.25 for more detections
    target_sizes=target_sizes
)[0]

# Create a drawing context
draw = ImageDraw.Draw(image)

# Try to use a better font, fall back to default if not available
try:
    font = ImageFont.truetype("arial.ttf", 16)
except:
    font = ImageFont.load_default()

print(f"Results keys: {results.keys()}")
# Use text_labels if available (new API), otherwise fall back to labels
label_key = "text_labels" if "text_labels" in results else "labels"
print(f"Number of detections (before alias mapping): {len(results[label_key])}")

# Define label aliases - map multiple detection names to a single canonical name
LABEL_ALIASES = {
    "rooftop": ["rooftop", "roof top", "roof" , "roofing", "roof area", "roof surface"],
    "roof edge": ["roof edge", "roofline", "roof eaves", "roof outline", "roof trim", "roof fascia", "roof overhang", "pent roof", "roof shed"],
    "window": ["window", "windows"],
    "door": ["door", "doors", "entrance"],
    "tree": ["tree", "trees", "bush", "bushes"],
    "porch": ["porch"],
    "shrub": ["shrub", "shrubs"],
    "flower pot": ["flower pot", "flowerpots", "plant pot", "plantpots"],
    "small plant": ["small plant", "small plants"],
    "garden": ["garden"],
    "fence": ["fence", "fencing"]

    # Add more aliases as needed
}

# Create reverse mapping for quick lookup with partial matching
def map_label_to_alias(label):
    """Map a detection label to its canonical alias, handling partial matches."""
    label_lower = label.lower().strip()
    
    # First try exact match
    for canonical_name, variants in LABEL_ALIASES.items():
        for variant in variants:
            if label_lower == variant.lower():
                return canonical_name
    
    # If no exact match, try partial matching for compound labels
    # e.g., "rooftop window roof" should map to the best matching alias
    best_match = None
    max_overlap = 0
    
    label_words = set(label_lower.split())
    for canonical_name, variants in LABEL_ALIASES.items():
        for variant in variants:
            variant_words = set(variant.lower().split())
            overlap = len(label_words.intersection(variant_words))
            if overlap > max_overlap:
                max_overlap = overlap
                best_match = canonical_name
    
    # Return best match if we found significant overlap, otherwise keep original
    if best_match and max_overlap > 0:
        return best_match
    return label  # Keep original if no match

# Apply alias mapping to labels
original_labels = list(results[label_key])
mapped_labels = []
print("\nLabel mapping:")
for label in original_labels:
    mapped_label = map_label_to_alias(label)
    if label.lower() != mapped_label.lower():
        print(f"  '{label}' → '{mapped_label}'")
    mapped_labels.append(mapped_label)

# Update results with mapped labels
results[label_key] = mapped_labels
print(f"Number of detections (after alias mapping): {len(results[label_key])}")
print()

for score, label_text, box in zip(results["scores"], results[label_key], results["boxes"]):
    box = [round(i, 2) for i in box.tolist()]
    confidence = round(score.item(), 3)
    
    print(f"Detected '{label_text}' with confidence {confidence} at location {box}")
    
    # Draw bounding box
    draw.rectangle(box, outline="red", width=3)
    
    # Draw label with confidence
    label_str = f"{label_text}: {confidence}"
    
    # Draw text background
    text_bbox = draw.textbbox((box[0], box[1] - 20), label_str, font=font)
    draw.rectangle(text_bbox, fill="red")
    
    # Draw text
    draw.text((box[0], box[1] - 20), label_str, fill="white", font=font)

# Save the output image
output_path = "./output_gdb.jpg"
image.save(output_path)
print(f"\nOutput image saved to: {output_path}")



#____________
#SAM-HQ for segmentation masks (using Transformers)
print("\n" + "="*50)
print("Running SAM-HQ for segmentation...")
print("="*50 + "\n")

from transformers import SamModel, SamProcessor
import numpy as np

# Load SAM model (using base SAM from Transformers - more reliable than SAM-HQ)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

print("Loading SAM model from Transformers... (this may take a moment)")
sam_model = SamModel.from_pretrained("facebook/sam-vit-huge").to(device)
sam_processor = SamProcessor.from_pretrained("facebook/sam-vit-huge")
print("✓ SAM model loaded successfully")

# Reload the original image for SAM-HQ
print("\nPreparing image and bounding boxes...")
image_for_sam = Image.open("./img.png").convert("RGB")

# Prepare ALL detections as SAM prompts
det_scores = [float(s.item()) if hasattr(s, 'item') else float(s) for s in results["scores"]]
det_boxes = [b.tolist() if hasattr(b, 'tolist') else list(b) for b in results["boxes"]]
det_labels = list(results[label_key])

# Use ALL detections (no filtering)
filtered_boxes = det_boxes
filtered_scores = det_scores
filtered_labels = det_labels

# Prepare bounding boxes for SAM
print(f"✓ Prepared {len(filtered_boxes)} bounding boxes for segmentation")

# Check if there are any detections
if len(filtered_boxes) == 0:
    print("\n⚠ No detections found. Skipping segmentation.")
    print("Try adjusting:")
    print("  - Box threshold (currently 0.35)")
    print("  - Text threshold (currently 0.25)")
    print("  - Text prompt")
    exit(0)

# Process all boxes at once with SAM
print("\nProcessing all boxes with SAM...")

# Create point prompts at the center of each box for better guidance
print("Creating point prompts at box centers...")
input_points = []
for box in filtered_boxes:
    x_center = (box[0] + box[2]) / 2
    y_center = (box[1] + box[3]) / 2
    input_points.append([[x_center, y_center]])

# Wrap boxes and points in format SAM expects: list of lists
input_boxes = [filtered_boxes]  # Shape: (1, N, 4) after processor
input_points = [input_points]   # Shape: (1, N, 1, 2) - match batch structure

# Process image with BOTH boxes and points for better mask quality
with warnings.catch_warnings():
    warnings.filterwarnings("ignore")
    inputs = sam_processor(
        image_for_sam, 
        input_boxes=input_boxes,
        input_points=input_points,  # Add point prompts
        return_tensors="pt"
    ).to(device)

print("✓ Image, boxes, and points processed")

# Generate masks
print("Generating segmentation masks with SAM...")
with torch.no_grad():
    outputs = sam_model(**inputs)

masks = outputs.pred_masks.squeeze(1)  # Remove batch dimension
iou_predictions = outputs.iou_scores.squeeze(1)

print(f"✓ Generated masks")
print(f"  Masks shape: {masks.shape}")  # (1, N, 3, 256, 256)
print(f"  IoU predictions shape: {iou_predictions.shape}")  # (1, N, 3)

# Post-process masks to original image size
print("Post-processing masks to original image size...")
size = image_for_sam.size
original_sizes = torch.tensor([[size[1], size[0]]])  # H, W - just one entry for the batch
reshaped_input_sizes = inputs["reshaped_input_sizes"].cpu()

post_processed = sam_processor.image_processor.post_process_masks(
    outputs.pred_masks.cpu(),
    original_sizes,
    reshaped_input_sizes
)
masks = post_processed[0]  # Get first (and only) batch: shape (N, 3, H, W)

print(f"  Post-processed masks shape: {masks.shape}")

# Select best mask from 3 proposals and clean them
print("Selecting and cleaning best masks...")
from scipy.ndimage import binary_closing, binary_opening

final_masks = []
scores = []
for i in range(len(filtered_boxes)):
    # Get the 3 proposals for this detection
    mask_proposals = masks[i]  # Shape: (3, H, W)
    iou_proposals = iou_predictions[0, i]  # Shape: (3,) - get from batch
    
    # Select best based on IoU
    best_idx = iou_proposals.argmax().item()
    best_mask = mask_proposals[best_idx]
    
    # Convert to numpy for morphological operations
    best_mask_np = best_mask.cpu().numpy()
    
    # Convert to binary
    if best_mask_np.dtype == bool:
        mask_binary = best_mask_np
    else:
        mask_binary = best_mask_np > 0.5
    
    # Apply morphological operations to reduce noise and fill gaps
    # Close gaps (fill small holes)
    mask_closed = binary_closing(mask_binary, structure=np.ones((7, 7)))
    
    # Remove small noise
    mask_clean = binary_opening(mask_closed, structure=np.ones((3, 3)))
    
    # Convert back to tensor
    final_masks.append(torch.from_numpy(mask_clean))
    scores.append(iou_proposals[best_idx].item())
    
    if i == 0:
        print(f"  Mask 1 cleaning: {mask_binary.sum()} -> {mask_clean.sum()} pixels")

masks = torch.stack(final_masks)
print(f"✓ Selected and cleaned {len(final_masks)} masks: {masks.shape}")
print(f"  IoU scores: {[f'{s:.3f}' for s in scores]}")

# Prepare masks for visualization
print("\nPreparing masks for visualization...")
print(f"✓ {len(masks)} masks ready for visualization")

# Create visualization with masks using PIL
print("\nCreating visualizations with PIL...")
print(f"Processing {len(masks)} masks for visualization...")

# Create a copy of the original image as numpy array
output_image_np = np.array(image_for_sam).copy()

# Overlay all masks with different colors
for i, (mask, score_val, label_text) in enumerate(zip(masks, scores, filtered_labels)):
    print(f"  Processing mask {i+1}/{len(masks)}: {label_text} (IoU: {score_val:.3f})")
    
    # mask shape: (H, W) - already 2D
    mask_np = mask.cpu().numpy()
    
    # Debug first mask
    if i == 0:
        print(f"    Mask shape: {mask_np.shape}, dtype: {mask_np.dtype}")
        print(f"    Mask min/max: {mask_np.min():.3f}/{mask_np.max():.3f}")
        print(f"    Mask unique values: {np.unique(mask_np)[:10]}")
    
    # Generate random color for this mask
    color = np.random.randint(0, 255, size=3)
    
    # Apply colored mask with transparency
    # mask_np is boolean or float in [0,1]
    if mask_np.dtype == bool:
        mask_bool = mask_np
    else:
        mask_bool = mask_np > 0.5
    
    # Count how many pixels are True
    true_pixels = mask_bool.sum()
    if i == 0:
        print(f"    True pixels in mask: {true_pixels} / {mask_bool.size}")
    
    for c in range(3):
        output_image_np[:, :, c] = np.where(
            mask_bool,
            output_image_np[:, :, c] * 0.5 + color[c] * 0.5,
            output_image_np[:, :, c]
        )

print("\n✓ All masks overlayed on image")
print("\nMask details:")
for i, (score_val, label_text) in enumerate(zip(scores, filtered_labels)):
    print(f"  Mask {i+1}: {label_text} - IoU: {score_val:.3f}")

# Convert back to PIL Image
output_with_masks = Image.fromarray(output_image_np.astype('uint8'))

# Save the segmented output
output_mask_path = "./output_with_masks.jpg"
print(f"\nSaving mask visualization to {output_mask_path}...")
output_with_masks.save(output_mask_path)
print(f"✓ Segmented output saved")

# Create another visualization with both boxes and masks
print("\nCreating combined visualization with boxes and masks...")
combined_image = output_with_masks.copy()
draw_combined = ImageDraw.Draw(combined_image)

# Draw bounding boxes and labels
print(f"Drawing {len(filtered_boxes)} bounding boxes...")
for box, label_text, score in zip(filtered_boxes, filtered_labels, filtered_scores):
    box = [round(i, 2) for i in box]
    
    # Draw box
    draw_combined.rectangle(box, outline="lime", width=3)
    
    # Draw label with confidence
    label_str = f"{label_text}: {score:.2f}"
    
    # Draw text background
    text_bbox = draw_combined.textbbox((box[0], box[1] - 20), label_str, font=font)
    draw_combined.rectangle(text_bbox, fill="black")
    
    # Draw text
    draw_combined.text((box[0], box[1] - 20), label_str, fill="lime", font=font)

print("✓ Bounding boxes drawn")

# Save combined output
output_combined_path = "./output_masks_and_boxes.jpg"
print(f"Saving combined visualization to {output_combined_path}...")
combined_image.save(output_combined_path)
print(f"✓ Combined output (masks + boxes) saved")
print("\n" + "="*50)
print("Segmentation complete!")
print("="*50)
